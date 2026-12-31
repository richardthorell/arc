#include <arc/project/runtime_physics_service.h>

#include <arc/physics/backend.h>
#include <arc/project/runtime_catalog.h>
#include <arc/scene/hierarchy.h>
#include <arc/scene/transforms.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace arc::project
{
namespace
{
using scene::transform_component;

bool world_matrix(const ecs::world& entities, ecs::entity entity, const transform_component& local,
                  math::matrix4f& result)
{
    result = scene::local_matrix(local);
    for (std::size_t depth = 0; depth <= entities.live_count(); ++depth)
    {
        const auto* hierarchy = entities.try_get<scene::hierarchy_component>(entity);
        if (!hierarchy || !hierarchy->parent.valid()) return true;
        entity = hierarchy->parent;
        const auto* parent = entities.try_get<transform_component>(entity);
        if (!parent) return false;
        result = math::matmul(scene::local_matrix(*parent), result);
    }
    return false;
}
bool unit_scale(const math::vector3f& scale)
{
    for (unsigned i = 0; i < 3; ++i)
        if (!std::isfinite(scale[i]) || std::abs(scale[i] - 1.0f) > 1.0e-4f) return false;
    return true;
}
bool world_pose(const ecs::world& entities, ecs::entity entity, const transform_component& local,
                transform_component& pose)
{
    math::matrix4f matrix;
    if (!world_matrix(entities, entity, local, matrix) || !scene::decompose_trs(matrix, pose)) return false;
    const auto reconstructed = scene::local_matrix(pose);
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned column = 0; column < 4; ++column)
            if (!std::isfinite(matrix(row, column)) ||
                std::abs(matrix(row, column) - reconstructed(row, column)) > 1.0e-3f)
                return false;
    return true;
}
bool local_position(const ecs::world& entities, ecs::entity entity, const math::vector3f& world, math::vector3f& result)
{
    const auto* hierarchy = entities.try_get<scene::hierarchy_component>(entity);
    if (!hierarchy || !hierarchy->parent.valid())
    {
        result = world;
        return true;
    }
    const auto* parent = entities.try_get<transform_component>(hierarchy->parent);
    math::matrix4f matrix, inverse;
    if (!parent || !world_matrix(entities, hierarchy->parent, *parent, matrix) ||
        !scene::inverse_affine(matrix, inverse))
        return false;
    result = math::transform_point(inverse, world);
    return true;
}
bool scale_geometry(physics::collision_asset& asset, const math::vector3f& scale)
{
    return std::visit(
        [&](auto& geometry)
        {
            using T = std::decay_t<decltype(geometry)>;
            for (unsigned i = 0; i < 3; ++i)
                if (!std::isfinite(scale[i]) || std::abs(scale[i]) < 1.0e-6f) return false;
            if constexpr (std::is_same_v<T, physics::triangle_collision_mesh>)
            {
                for (auto& vertex : geometry.vertices)
                    for (unsigned i = 0; i < 3; ++i)
                        vertex[i] *= scale[i];
                if (scale[0] * scale[1] * scale[2] < 0)
                    for (std::size_t i = 0; i < geometry.indices.size(); i += 3)
                        std::swap(geometry.indices[i + 1], geometry.indices[i + 2]);
            }
            else if constexpr (std::is_same_v<T, physics::box_shape>)
                for (unsigned i = 0; i < 3; ++i)
                    geometry.half_extents[i] *= std::abs(scale[i]);
            else
            {
                const auto factor = std::abs(scale[0]);
                if (std::abs(std::abs(scale[1]) - factor) > 1.0e-4f || std::abs(std::abs(scale[2]) - factor) > 1.0e-4f)
                    return false;
                geometry.radius *= factor;
                if constexpr (std::is_same_v<T, physics::capsule_shape>) geometry.half_height *= factor;
            }
            return true;
        },
        asset.geometry);
}
} // namespace

struct runtime_physics_service::implementation
{
    struct binding
    {
        ecs::entity entity;
        physics::body_handle body;
        physics::character_handle character;
        bool held{};
        bool suspended{};
    };
    struct attachment
    {
        framework::runtime_world* runtime{};
        physics::world_ptr solver;
        std::vector<binding> bindings;
        std::uint64_t input_epoch{1};
        void clear_inputs() noexcept
        {
            solver->clear_inputs();
            ++input_epoch;
        }
        binding* find(ecs::entity entity)
        {
            if (!runtime || !runtime->entities().alive(entity)) return nullptr;
            const auto found = std::ranges::find(bindings, entity, &binding::entity);
            return found == bindings.end() ? nullptr : &*found;
        }
        void close() noexcept
        {
            runtime = nullptr;
            bindings.clear();
            solver.reset();
        }
        bool publish(binding& value, const math::vector3f& position)
        {
            auto& entities = runtime->entities();
            auto* transform = entities.try_get<transform_component>(value.entity);
            math::vector3f local;
            if (!transform || !local_position(entities, value.entity, position, local)) return false;
            transform->set_position(local);
            scene::mark_transform_subtree_dirty(entities, value.entity);
            return true;
        }
        physics::world_result<physics::advance_result> update(double seconds)
        {
            using result = physics::world_result<physics::advance_result>;
            if (!runtime || !solver) return result::failure("Physics world has stopped");
            auto& entities = runtime->entities();
            std::erase_if(bindings,
                          [&](const auto& value)
                          {
                              const auto* collider =
                                  std::as_const(entities).try_get<scene::static_collider_component>(value.entity);
                              const auto* controller =
                                  std::as_const(entities).try_get<scene::character_controller_component>(value.entity);
                              const bool retained = entities.alive(value.entity) &&
                                                    entities.has<transform_component>(value.entity) &&
                                                    (value.body.valid() ? collider && collider->enabled
                                                                        : controller && controller->enabled);
                              if (!retained)
                              {
                                  if (value.body.valid()) solver->destroy_body(value.body);
                                  if (value.character.valid()) solver->destroy_character(value.character);
                              }
                              return !retained;
                          });
            if (runtime->state() == framework::runtime_world_state::paused)
            {
                clear_inputs();
                return result::success({});
            }
            auto stepped = solver->advance(seconds);
            if (!stepped) return stepped;
            for (auto& value : bindings)
                if (value.character.valid() && !value.held && !value.suspended)
                    if (!publish(value, solver->character(value.character)->position))
                        return result::failure("Character hierarchy became invalid");
            return stepped;
        }
    };
    struct hold final : scene::physics_transform_hold
    {
        std::weak_ptr<attachment> world;
        ecs::entity entity;
        physics::character_handle handle;
        hold(const std::shared_ptr<attachment>& owner, ecs::entity value, physics::character_handle character)
            : world(owner), entity(value), handle(character)
        {
        }
        ~hold() override
        {
            if (const auto owner = world.lock())
                if (auto* value = owner->find(entity); value && value->held && value->character == handle)
                {
                    value->held = false;
                    owner->solver->suspend_character(handle, value->suspended);
                }
        }
        bool valid() const noexcept override
        {
            const auto owner = world.lock();
            const auto* value = owner ? owner->find(entity) : nullptr;
            return value && value->held && value->character == handle;
        }
        bool set_pose(const transform_component& local) noexcept override
        {
            try
            {
                const auto owner = world.lock();
                const auto* value = owner ? owner->find(entity) : nullptr;
                transform_component pose;
                return value && value->held && value->character == handle &&
                       world_pose(owner->runtime->entities(), entity, local, pose) && unit_scale(pose.scale) &&
                       owner->solver->teleport_character(handle, pose.position);
            }
            catch (...)
            {
                return false;
            }
        }
    };
    physics::backend_ptr backend;
    std::map<std::uint64_t, std::shared_ptr<attachment>> worlds;
    std::shared_ptr<attachment> find(framework::runtime_world_id id) const
    {
        const auto found = worlds.find(id.value);
        return found == worlds.end() ? nullptr : found->second;
    }
    void detach(framework::runtime_world_id id) noexcept
    {
        if (const auto value = find(id)) value->close();
        worlds.erase(id.value);
    }
};

runtime_physics_service::runtime_physics_service() : impl_(std::make_shared<implementation>()) {}
runtime_physics_service::~runtime_physics_service()
{
    while (!impl_->worlds.empty())
        impl_->detach({impl_->worlds.begin()->first});
}
physics::world_result<bool> runtime_physics_service::attach(framework::runtime_world& runtime, collision_loader loader)
{
    using result = physics::world_result<bool>;
    if (impl_->find(runtime.id()) || runtime.systems().frozen())
        return result::failure("Physics must attach once, before world start");
    if (!impl_->backend) impl_->backend = physics::create_jolt_backend();
    if (!impl_->backend) return result::failure("Cannot initialize the physics backend");
    auto created = impl_->backend->create_world({});
    if (!created) return result::failure(created.error());
    auto owner = std::make_shared<implementation::attachment>();
    owner->runtime = &runtime;
    owner->solver = std::move(created).value();
    auto& entities = runtime.entities();
    std::map<assets::asset_guid, physics::collision_asset> assets;
    for (auto entity : entities.view<scene::static_collider_component>().entities())
    {
        const auto& collider = std::as_const(entities).get<scene::static_collider_component>(entity);
        if (!collider.enabled) continue;
        const auto* transform = std::as_const(entities).try_get<transform_component>(entity);
        transform_component pose;
        if (!transform || !world_pose(entities, entity, *transform, pose))
            return result::failure("Static collider has a missing, singular or sheared transform");
        if (!collider.shape.resolved() || !loader)
            return result::failure("Static collider has no resolved collision asset");
        auto found = assets.find(collider.shape.guid);
        if (found == assets.end())
        {
            auto loaded = loader(collider.shape.guid);
            if (!loaded) return result::failure(loaded.error());
            found = assets.emplace(collider.shape.guid, std::move(loaded).value()).first;
        }
        auto geometry = found->second;
        if (!scale_geometry(geometry, pose.scale))
            return result::failure("Collision shape does not support this scale");
        auto shape = physics::create_collision_shape(*owner->solver, geometry);
        if (!shape) return result::failure(shape.error());
        auto body = owner->solver->create_static_body(shape.value(), {pose.position, pose.rotation});
        owner->solver->destroy_shape(shape.value());
        if (!body) return result::failure(body.error());
        owner->bindings.push_back({.entity = entity, .body = body.value()});
    }
    for (auto entity : entities.view<scene::character_controller_component>().entities())
    {
        const auto& controller = std::as_const(entities).get<scene::character_controller_component>(entity);
        if (!controller.enabled) continue;
        const auto* transform = std::as_const(entities).try_get<transform_component>(entity);
        transform_component pose;
        if (owner->find(entity)) return result::failure("An entity cannot own both a static collider and a character");
        if (!transform || !world_pose(entities, entity, *transform, pose) || !unit_scale(pose.scale))
            return result::failure("Characters require a nonsingular world transform with unit scale");
        auto character = owner->solver->create_character({controller.height, controller.radius,
                                                          controller.max_slope_degrees, controller.step_height,
                                                          controller.ground_snap_distance, controller.jump_speed},
                                                         pose.position);
        if (!character) return result::failure(character.error());
        owner->bindings.push_back({.entity = entity, .character = character.value()});
    }
    const std::weak_ptr<implementation::attachment> weak = owner;
    if (!runtime.systems().add(
            {.name = "arc.physics.step",
             .phase = ecs::system_phase::physics,
             .affinity = jobs::job_affinity::main_thread,
             .components = {ecs::writes<transform_component>(), ecs::reads<scene::static_collider_component>(),
                            ecs::reads<scene::character_controller_component>()},
             .exclusive_world_access = true,
             .execute = [weak](ecs::system_context& context)
             {
                 if (const auto world = weak.lock())
                 {
                     const auto stepped = world->update(context.fixed_delta_seconds());
                     if (!stepped) throw std::runtime_error(stepped.error());
                 }
             }}))
        return result::failure("Cannot register the physics fixed-step system");
    impl_->worlds.emplace(runtime.id().value, owner);
    runtime.on_pause(
        [weak]
        {
            if (const auto world = weak.lock(); world && world->solver) world->clear_inputs();
        });
    runtime.on_stop(
        [weak_impl = std::weak_ptr<implementation>(impl_), id = runtime.id()]
        {
            if (const auto implementation = weak_impl.lock()) implementation->detach(id);
        });
    return result::success(true);
}
physics::world_result<bool> runtime_physics_service::attach(framework::runtime_world& world,
                                                            runtime_catalog_session& catalog)
{
    return attach(world,
                  [&catalog](assets::asset_guid guid)
                  {
                      auto bytes = catalog.read_active_artifact(guid, assets::asset_types::collision,
                                                                assets::artifact_schemas::collision);
                      if (!bytes)
                          return physics::world_result<physics::collision_asset>::failure(bytes.error().message);
                      return physics::decode_collision_asset(bytes.value());
                  });
}
void runtime_physics_service::detach(framework::runtime_world_id world) noexcept
{
    impl_->detach(world);
}
physics::world_result<physics::advance_result> runtime_physics_service::update(framework::runtime_world_id world,
                                                                               double seconds)
{
    const auto owner = impl_->find(world);
    return owner ? owner->update(seconds)
                 : physics::world_result<physics::advance_result>::failure("Physics world is not attached");
}
bool runtime_physics_service::input(framework::runtime_entity entity, const physics::character_input& input)
{
    const auto owner = impl_->find(entity.world);
    const auto* value = owner ? owner->find(entity.entity) : nullptr;
    return value && !value->held && !value->suspended &&
           owner->runtime->state() != framework::runtime_world_state::paused &&
           owner->solver->set_character_input(value->character, input);
}
std::optional<physics::character_state> runtime_physics_service::character(framework::runtime_entity entity) const
{
    const auto owner = impl_->find(entity.world);
    const auto* value = owner ? owner->find(entity.entity) : nullptr;
    return value ? owner->solver->character(value->character) : std::nullopt;
}
bool runtime_physics_service::teleport(framework::runtime_entity entity, const math::vector3f& position)
{
    const auto owner = impl_->find(entity.world);
    auto* value = owner ? owner->find(entity.entity) : nullptr;
    math::vector3f local;
    return value && !value->held && local_position(owner->runtime->entities(), entity.entity, position, local) &&
           owner->solver->teleport_character(value->character, position) && owner->publish(*value, position);
}
bool runtime_physics_service::suspend(framework::runtime_entity entity, bool suspended)
{
    const auto owner = impl_->find(entity.world);
    auto* value = owner ? owner->find(entity.entity) : nullptr;
    if (!value || value->held || !owner->solver->suspend_character(value->character, suspended)) return false;
    value->suspended = suspended;
    return true;
}
void runtime_physics_service::clear_inputs() noexcept
{
    for (const auto& [_, world] : impl_->worlds)
        world->clear_inputs();
}
std::uint64_t runtime_physics_service::input_epoch(framework::runtime_world_id world) const noexcept
{
    const auto attachment = impl_->find(world);
    return attachment ? attachment->input_epoch : 0;
}
std::size_t runtime_physics_service::world_count() const noexcept
{
    return impl_->worlds.size();
}
scene::physics_transform_owner runtime_physics_service::owner(framework::runtime_world_id world,
                                                              ecs::entity entity) const noexcept
{
    const auto owner = impl_->find(world);
    const auto* value = owner ? owner->find(entity) : nullptr;
    return !value                ? scene::physics_transform_owner::unbound
           : value->body.valid() ? scene::physics_transform_owner::static_body
                                 : scene::physics_transform_owner::simulated;
}
std::unique_ptr<scene::physics_transform_hold>
runtime_physics_service::acquire(framework::runtime_world_id world, ecs::entity entity,
                                 const transform_component& local) noexcept
{
    try
    {
        const auto owner = impl_->find(world);
        auto* value = owner ? owner->find(entity) : nullptr;
        transform_component pose;
        if (!value || !value->character.valid() || value->held ||
            !world_pose(owner->runtime->entities(), entity, local, pose) || !unit_scale(pose.scale))
            return {};
        auto hold = std::make_unique<implementation::hold>(owner, entity, value->character);
        if (!owner->solver->teleport_character(value->character, pose.position)) return {};
        owner->solver->suspend_character(value->character, true);
        value->held = true;
        return hold;
    }
    catch (...)
    {
        return {};
    }
}
void runtime_physics_service::on_shutdown(framework::runtime_service_context&) noexcept
{
    while (!impl_->worlds.empty())
        impl_->detach({impl_->worlds.begin()->first});
    impl_->backend.reset();
}
} // namespace arc::project
