#include <arc/project/runtime_render_control.h>
#include <arc/render/renderer.h>
#include <arc/scene/components.h>

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

namespace arc::project
{
namespace
{
project_status failure(std::string message)
{
    return project_status::failure({.field = "runtime.material", .message = std::move(message)});
}

bool numeric_finite(const render::material_parameter_value& value)
{
    return std::visit(
        [](const auto& item)
        {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_integral_v<T>)
                return true;
            else if constexpr (std::is_same_v<T, float>)
                return std::isfinite(item);
            else if constexpr (std::is_same_v<T, math::vector2f> || std::is_same_v<T, math::vector3f> ||
                               std::is_same_v<T, math::vector4f>)
            {
                constexpr std::size_t size = std::is_same_v<T, math::vector2f>   ? 2
                                             : std::is_same_v<T, math::vector3f> ? 3
                                                                                 : 4;
                for (std::size_t index = 0; index < size; ++index)
                    if (!std::isfinite(item[index])) return false;
                return true;
            }
            else
                return false; // Resource rebinding and matrices need a separate lifetime/validation contract.
        },
        value);
}

bool valid_numeric_layout(const render::material_runtime_program& program,
                          std::span<const render::material_parameter_override> overrides)
{
    for (const auto& value : overrides)
    {
        const auto parameter =
            std::ranges::find(program.parameters, value.id, &render::shader_parameter_descriptor::id);
        if (parameter == program.parameters.end()) return false;
        std::uint32_t bytes{};
        switch (parameter->type)
        {
            case render::shader_parameter_type::boolean:
            case render::shader_parameter_type::int32:
            case render::shader_parameter_type::uint32:
            case render::shader_parameter_type::float32:
                bytes = 4;
                break;
            case render::shader_parameter_type::float2:
                bytes = 8;
                break;
            case render::shader_parameter_type::float3:
                bytes = 12;
                break;
            case render::shader_parameter_type::float4:
                bytes = 16;
                break;
            default:
                return false;
        }
        if (parameter->offset > program.parameter_block_size || parameter->size < bytes ||
            parameter->size > program.parameter_block_size - parameter->offset)
            return false;
    }
    return true;
}
} // namespace

struct runtime_render_control::implementation
{
    struct instance
    {
        ecs::entity entity{};
        render::material_handle original{}, material{};
    };
    struct attachment
    {
        framework::runtime_world* world{};
        render::renderer* renderer{};
        std::vector<instance> instances;
    };
    std::vector<attachment> worlds;

    attachment* find(framework::runtime_world_id id)
    {
        const auto found = std::ranges::find_if(worlds, [id](const auto& value) { return value.world->id() == id; });
        return found == worlds.end() ? nullptr : &*found;
    }
    static void release(attachment& owner, const instance& value) noexcept
    {
        auto& entities = owner.world->entities();
        const auto* mesh = std::as_const(entities).try_get<scene::mesh_renderer_component>(value.entity);
        if (mesh && mesh->material == value.material)
            entities.get<scene::mesh_renderer_component>(value.entity).material = value.original;
        static_cast<void>(owner.renderer->destroy_material(value.material));
    }
    static void collect(attachment& owner)
    {
        std::erase_if(
            owner.instances,
            [&](const auto& value)
            {
                const auto* mesh =
                    std::as_const(owner.world->entities()).try_get<scene::mesh_renderer_component>(value.entity);
                if (mesh && mesh->material == value.material) return false;
                release(owner, value);
                return true;
            });
    }
};

runtime_render_control::runtime_render_control() : impl_(std::make_unique<implementation>()) {}
runtime_render_control::~runtime_render_control()
{
    while (!impl_->worlds.empty())
        detach(impl_->worlds.back().world->id());
}

bool runtime_render_control::attach(framework::runtime_world& world, render::renderer& renderer)
{
    if (impl_->find(world.id())) return false;
    impl_->worlds.push_back({&world, &renderer, {}});
    return true;
}

void runtime_render_control::detach(framework::runtime_world_id world) noexcept
{
    std::erase_if(impl_->worlds,
                  [&](auto& owner)
                  {
                      if (owner.world->id() != world) return false;
                      for (const auto& value : owner.instances)
                          implementation::release(owner, value);
                      return true;
                  });
}

bool runtime_render_control::available(framework::runtime_world_id world) const noexcept
{
    return impl_->find(world) != nullptr;
}

void runtime_render_control::collect(framework::runtime_world_id world)
{
    if (auto* owner = impl_->find(world)) implementation::collect(*owner);
}

project_status
runtime_render_control::set_material_parameters(framework::runtime_entity entity,
                                                std::span<const render::material_parameter_override> parameters)
{
    auto* owner = impl_->find(entity.world);
    if (!owner) return failure("World has no attached renderer");
    implementation::collect(*owner);
    const auto* mesh = std::as_const(owner->world->entities()).try_get<scene::mesh_renderer_component>(entity.entity);
    if (!mesh) return failure("Entity is stale or has no mesh renderer");
    if (parameters.empty()) return reset_material_parameters(entity);
    for (const auto& value : parameters)
        if (!numeric_finite(value.value)) return failure("Material override must be a finite scalar or vector");
    const auto* parent = owner->renderer->material_data_for(mesh->material);
    if (!parent || !parent->runtime_program) return failure("Entity material has no reflected runtime program");
    if (!valid_numeric_layout(*parent->runtime_program, parameters))
        return failure("Material parameter layout is missing or exceeds its reflected block");
    render::material_definition_descriptor definition{.material = *parent,
                                                      .parameter_layout = parent->runtime_program->parameters};
    render::material_instance_descriptor instance{.parent = mesh->material,
                                                  .overrides = {parameters.begin(), parameters.end()}};
    auto resolved = render::resolve_material_instance(definition, instance);
    if (!resolved) return failure(resolved.error().message);
    if (!resolved.value().runtime_program || !valid_numeric_layout(*resolved.value().runtime_program, parameters))
        return failure("Resolved material parameter layout exceeds its reflected block");
    const auto found = std::ranges::find(owner->instances, entity.entity, &implementation::instance::entity);
    if (found != owner->instances.end())
    {
        if (!owner->renderer->update_material(found->material, std::move(resolved).value()))
            return failure("Runtime material instance is stale");
    }
    else
    {
        const auto material = owner->renderer->create_material(std::move(resolved).value());
        owner->instances.push_back({entity.entity, mesh->material, material});
        owner->world->entities().get<scene::mesh_renderer_component>(entity.entity).material = material;
    }
    return project_status::success();
}

project_status runtime_render_control::reset_material_parameters(framework::runtime_entity entity)
{
    auto* owner = impl_->find(entity.world);
    if (!owner) return failure("World has no attached renderer");
    implementation::collect(*owner);
    if (!owner->world->entities().has<scene::mesh_renderer_component>(entity.entity))
        return failure("Entity is stale or has no mesh renderer");
    std::erase_if(owner->instances,
                  [&](const auto& value)
                  {
                      if (value.entity != entity.entity) return false;
                      implementation::release(*owner, value);
                      return true;
                  });
    return project_status::success();
}

std::size_t runtime_render_control::instance_count() const noexcept
{
    std::size_t count{};
    for (const auto& owner : impl_->worlds)
        count += owner.instances.size();
    return count;
}

void runtime_render_control::on_shutdown(framework::runtime_service_context&) noexcept
{
    while (!impl_->worlds.empty())
        detach(impl_->worlds.back().world->id());
}
} // namespace arc::project
