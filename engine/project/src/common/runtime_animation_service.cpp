#include <arc/project/runtime_animation_service.h>
#include <arc/render/renderer.h>
#include <arc/scene/components.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace arc::project
{
struct runtime_animation_service::implementation
{
    struct resource
    {
        runtime_animation_asset_id id;
        animation::skeleton_id skeleton;
        std::vector<animation::animation_clip_id> clips;
        render::mesh_handle mesh;
        render::material_handle material;
    };
    struct instance
    {
        ecs::entity entity;
        runtime_animation_asset_id asset;
        animation::animation_instance_id animation;
        render::buffer_handle palette;
        scene::skinned_mesh_renderer_component original;
    };
    struct attachment
    {
        framework::runtime_world* world{};
        render::renderer* renderer{};
        animation::animation_runtime animation;
        std::vector<resource> resources;
        std::vector<instance> instances;
    };
    std::vector<std::unique_ptr<attachment>> worlds;
    std::uint64_t next_resource{1};

    attachment* find(framework::runtime_world_id id) const
    {
        const auto found = std::ranges::find_if(worlds, [id](const auto& value) { return value->world->id() == id; });
        return found == worlds.end() ? nullptr : found->get();
    }
    static instance* find_instance(attachment& owner, ecs::entity entity)
    {
        const auto found = std::ranges::find(owner.instances, entity, &instance::entity);
        return found == owner.instances.end() ? nullptr : &*found;
    }
    static void release(attachment& owner, const instance& value) noexcept
    {
        auto& entities = owner.world->entities();
        const auto* component = std::as_const(entities).try_get<scene::skinned_mesh_renderer_component>(value.entity);
        if (component && component->skin_matrices == value.palette)
            entities.get<scene::skinned_mesh_renderer_component>(value.entity) = value.original;
        static_cast<void>(owner.renderer->destroy_skin_palette(value.palette));
        static_cast<void>(owner.animation.destroy_instance(value.animation));
    }
    static bool upload(attachment& owner, instance& value)
    {
        const auto pose = owner.animation.skinning_pose(value.animation);
        render::skin_palette_data palette{.name = "Runtime animation", .content_revision = pose.generation};
        palette.current.resize(pose.model_transforms.size());
        if (!animation::build_skinning_matrices(pose, palette.current)) return false;
        if (const auto* previous = owner.renderer->skin_palette_data_for(value.palette))
            palette.previous = previous->current;
        return owner.renderer->update_skin_palette(value.palette, std::move(palette));
    }
};

runtime_animation_service::runtime_animation_service() : impl_(std::make_unique<implementation>()) {}
runtime_animation_service::~runtime_animation_service()
{
    while (!impl_->worlds.empty())
        detach(impl_->worlds.back()->world->id());
}
bool runtime_animation_service::attach(framework::runtime_world& world, render::renderer& renderer)
{
    if (impl_->find(world.id())) return false;
    auto value = std::make_unique<implementation::attachment>();
    value->world = &world;
    value->renderer = &renderer;
    impl_->worlds.push_back(std::move(value));
    return true;
}
void runtime_animation_service::detach(framework::runtime_world_id world) noexcept
{
    auto* owner = impl_->find(world);
    if (!owner) return;
    for (const auto& value : owner->instances)
        implementation::release(*owner, value);
    owner->instances.clear();
    while (!owner->resources.empty())
        static_cast<void>(release_asset(owner->resources.back().id));
    std::erase_if(impl_->worlds, [world](const auto& value) { return value->world->id() == world; });
}
bool runtime_animation_service::available(framework::runtime_world_id world) const noexcept
{
    return impl_->find(world) != nullptr;
}

runtime_animation_asset_id runtime_animation_service::register_asset(framework::runtime_world_id world,
                                                                     render::animated_mesh_asset asset,
                                                                     render::material_descriptor material)
{
    auto* owner = impl_->find(world);
    if (!owner) return {};
    // The same validator is used at cook, decode and runtime ownership boundaries.
    if (!render::encode_animation_asset(asset)) return {};
    implementation::resource resource;
    resource.id = {impl_->next_resource++};
    resource.skeleton = owner->animation.add_skeleton(std::move(asset.skeleton));
    for (auto& clip : asset.clips)
        resource.clips.push_back(owner->animation.add_clip(resource.skeleton, std::move(clip)));
    resource.mesh = owner->renderer->create_mesh(std::move(asset.mesh));
    resource.material = owner->renderer->create_material(std::move(material));
    owner->resources.push_back(std::move(resource));
    return owner->resources.back().id;
}
bool runtime_animation_service::release_asset(runtime_animation_asset_id asset) noexcept
{
    for (auto& owner : impl_->worlds)
    {
        const auto resource = std::ranges::find_if(owner->resources, [asset](const auto& value)
                                                   { return value.id.value == asset.value; });
        if (resource == owner->resources.end()) continue;
        if (std::ranges::any_of(owner->instances,
                                [asset](const auto& value) { return value.asset.value == asset.value; }))
            return false;
        for (auto clip : resource->clips)
            static_cast<void>(owner->animation.remove_clip(clip));
        static_cast<void>(owner->animation.remove_skeleton(resource->skeleton));
        static_cast<void>(owner->renderer->destroy_mesh(resource->mesh));
        static_cast<void>(owner->renderer->destroy_material(resource->material));
        owner->resources.erase(resource);
        return true;
    }
    return false;
}
bool runtime_animation_service::bind(framework::runtime_entity entity, runtime_animation_asset_id asset,
                                     std::string_view clip)
{
    auto* owner = impl_->find(entity.world);
    if (!owner || implementation::find_instance(*owner, entity.entity)) return false;
    const auto* component =
        std::as_const(owner->world->entities()).try_get<scene::skinned_mesh_renderer_component>(entity.entity);
    if (!component) return false;
    const auto resource =
        std::ranges::find_if(owner->resources, [asset](const auto& value) { return value.id.value == asset.value; });
    if (resource == owner->resources.end()) return false;
    const auto selected = std::ranges::find_if(resource->clips, [&](auto id)
                                               { return owner->animation.clip_resource(id)->name == clip; });
    if (selected == resource->clips.end()) return false;
    const auto instance_id = owner->animation.create_instance(resource->skeleton, *selected);
    render::skin_palette_data palette{.name = "Runtime animation"};
    palette.current.resize(owner->animation.skinning_pose(instance_id).model_transforms.size());
    if (!animation::build_skinning_matrices(owner->animation.skinning_pose(instance_id), palette.current))
    {
        static_cast<void>(owner->animation.destroy_instance(instance_id));
        return false;
    }
    const auto handle = owner->renderer->create_skin_palette(std::move(palette));
    if (!handle.valid())
    {
        static_cast<void>(owner->animation.destroy_instance(instance_id));
        return false;
    }
    owner->instances.push_back({entity.entity, asset, instance_id, handle, *component});
    auto& target = owner->world->entities().get<scene::skinned_mesh_renderer_component>(entity.entity);
    target.mesh = resource->mesh;
    target.material = resource->material;
    target.skin_matrices = handle;
    target.joint_count =
        static_cast<std::uint32_t>(owner->animation.skeleton_resource(resource->skeleton)->joints.size());
    return true;
}
bool runtime_animation_service::unbind(framework::runtime_entity entity) noexcept
{
    auto* owner = impl_->find(entity.world);
    if (!owner) return false;
    const auto found = std::ranges::find(owner->instances, entity.entity, &implementation::instance::entity);
    if (found == owner->instances.end()) return false;
    implementation::release(*owner, *found);
    owner->instances.erase(found);
    return true;
}
bool runtime_animation_service::transition(framework::runtime_entity entity, std::string_view clip,
                                           float duration_seconds)
{
    auto* owner = impl_->find(entity.world);
    auto* instance = owner ? implementation::find_instance(*owner, entity.entity) : nullptr;
    if (!instance || !owner->world->entities().alive(entity.entity)) return false;
    const auto resource = std::ranges::find_if(owner->resources, [instance](const auto& value)
                                               { return value.id.value == instance->asset.value; });
    const auto target = std::ranges::find_if(resource->clips,
                                             [&](auto id) { return owner->animation.clip_resource(id)->name == clip; });
    return target != resource->clips.end() &&
           owner->animation.transition_to(instance->animation, *target, duration_seconds);
}
bool runtime_animation_service::seek(framework::runtime_entity entity, float time_seconds)
{
    auto* owner = impl_->find(entity.world);
    auto* instance = owner ? implementation::find_instance(*owner, entity.entity) : nullptr;
    return instance && owner->world->entities().alive(entity.entity) &&
           owner->animation.evaluate_instance(instance->animation, time_seconds) &&
           implementation::upload(*owner, *instance);
}
bool runtime_animation_service::update(framework::runtime_world_id world, float delta_seconds)
{
    auto* owner = impl_->find(world);
    if (!owner || !std::isfinite(delta_seconds) || delta_seconds < 0.0F) return false;
    std::erase_if(
        owner->instances,
        [&](const auto& value)
        {
            const auto* component =
                std::as_const(owner->world->entities()).try_get<scene::skinned_mesh_renderer_component>(value.entity);
            if (component && component->skin_matrices == value.palette) return false;
            implementation::release(*owner, value);
            return true;
        });
    for (auto& value : owner->instances)
        if (!owner->animation.update_instance(value.animation, delta_seconds) || !implementation::upload(*owner, value))
            return false;
    return true;
}
std::optional<math::matrix4f> runtime_animation_service::joint_model_matrix(framework::runtime_entity entity,
                                                                            std::string_view joint) const
{
    auto* owner = impl_->find(entity.world);
    const auto* instance = owner ? implementation::find_instance(*owner, entity.entity) : nullptr;
    if (!instance || !owner->world->entities().alive(entity.entity)) return {};
    const auto* skeleton = owner->animation.skeleton_resource(owner->animation.skeleton(instance->animation));
    const auto found = std::ranges::find(skeleton->joints, joint, &animation::skeleton_joint::name);
    if (found == skeleton->joints.end()) return {};
    return animation::joint_matrix(owner->animation.pose(instance->animation)
                                       ->model_transforms[static_cast<std::size_t>(found - skeleton->joints.begin())]);
}
std::span<const animation::animation_event>
runtime_animation_service::events(framework::runtime_entity entity) const noexcept
{
    auto* owner = impl_->find(entity.world);
    const auto* instance = owner ? implementation::find_instance(*owner, entity.entity) : nullptr;
    return instance && owner->world->entities().alive(entity.entity) ? owner->animation.events(instance->animation)
                                                                     : std::span<const animation::animation_event>{};
}
std::size_t runtime_animation_service::instance_count() const noexcept
{
    std::size_t count{};
    for (const auto& owner : impl_->worlds)
        count += owner->instances.size();
    return count;
}
std::size_t runtime_animation_service::asset_count() const noexcept
{
    std::size_t count{};
    for (const auto& owner : impl_->worlds)
        count += owner->resources.size();
    return count;
}
void runtime_animation_service::on_shutdown(framework::runtime_service_context&) noexcept
{
    while (!impl_->worlds.empty())
        detach(impl_->worlds.back()->world->id());
}
} // namespace arc::project
