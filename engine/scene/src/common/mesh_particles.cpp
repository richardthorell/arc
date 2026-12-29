#include <arc/scene/mesh_particles.h>

#include <cmath>
#include <utility>

namespace arc::scene
{
bool mesh_particle_pool::create(ecs::world& world, ecs::entity prototype, std::uint32_t capacity)
{
    if (owner_ || capacity == 0) return false;
    const auto& read = std::as_const(world);
    const auto* source_mesh = read.try_get<mesh_renderer_component>(prototype);
    const auto* source_bounds = read.try_get<bounds_component>(prototype);
    if (!source_mesh || !source_bounds || !source_mesh->mesh.valid() || !source_mesh->material.valid()) return false;
    return allocate(world, capacity) && bind(world, prototype);
}

bool mesh_particle_pool::allocate(ecs::world& world, std::uint32_t capacity)
{
    if (owner_ || capacity == 0) return false;
    entities_.reserve(capacity);
    owner_ = &world;
    for (std::uint32_t index = 0; index != capacity; ++index)
    {
        const auto entity = world.create();
        entities_.push_back(entity);
        world.emplace<transform_component>(entity);
        world.emplace<bounds_component>(entity);
        world.emplace<mesh_renderer_component>(entity, mesh_renderer_component{.visible = false});
    }
    return true;
}

bool mesh_particle_pool::bind(ecs::world& world, ecs::entity prototype)
{
    if (owner_ != &world || bound_) return false;
    const auto& read = std::as_const(world);
    const auto* source_mesh = read.try_get<mesh_renderer_component>(prototype);
    const auto* source_bounds = read.try_get<bounds_component>(prototype);
    if (!source_mesh || !source_bounds || !source_mesh->mesh.valid() || !source_mesh->material.valid()) return false;
    for (const auto entity : entities_)
        if (!read.has<transform_component>(entity) || !read.has<mesh_renderer_component>(entity) ||
            !read.has<bounds_component>(entity))
            return false;
    auto mesh = *source_mesh;
    const auto bounds = *source_bounds;
    mesh.visible = false;
    mesh.casts_shadows = false;
    mesh.motion_vectors = mesh_motion_vector_mode::disabled;
    mesh.receive_decals = false;
    mesh.affects_indirect_lighting = false;
    mesh.visible_in_hardware_tracing = false;
    for (const auto entity : entities_)
    {
        world.get<bounds_component>(entity) = bounds;
        world.get<mesh_renderer_component>(entity) = mesh;
    }
    bound_ = true;
    return true;
}

bool mesh_particle_pool::synchronize(ecs::world& world, const vfx::cpu_particle_emitter& emitter)
{
    if (owner_ != &world || !bound_ || emitter.particles().size() > entities_.size()) return false;
    const auto& read = std::as_const(world);
    for (const auto entity : entities_)
        if (!read.has<transform_component>(entity) || !read.has<mesh_renderer_component>(entity) ||
            !read.has<bounds_component>(entity))
            return false;
    for (const auto& particle : emitter.particles())
    {
        const auto position = emitter.world_position(particle);
        if (!std::isfinite(position[0]) || !std::isfinite(position[1]) || !std::isfinite(position[2])) return false;
    }
    for (std::size_t index = 0; index != entities_.size(); ++index)
    {
        const auto entity = entities_[index];
        const bool visible = index < emitter.particles().size();
        if (read.get<mesh_renderer_component>(entity).visible != visible)
            world.get<mesh_renderer_component>(entity).visible = visible;
        if (!visible) continue;
        const auto& particle = emitter.particles()[index];
        auto& transform = world.get<transform_component>(entity);
        transform.set_position(emitter.world_position(particle));
        const float size = emitter.definition().size * (1.0F - particle.age / particle.lifetime);
        transform.set_scale(math::vector3f{size, size, size});
    }
    visible_count_ = emitter.particles().size();
    return true;
}

bool mesh_particle_pool::destroy(ecs::world& world)
{
    if (owner_ && owner_ != &world) return false;
    for (const auto entity : entities_)
        (void)world.destroy(entity);
    entities_.clear();
    owner_ = nullptr;
    visible_count_ = 0;
    bound_ = false;
    return true;
}

std::span<const ecs::entity> mesh_particle_pool::entities() const noexcept
{
    return entities_;
}

std::size_t mesh_particle_pool::visible_count() const noexcept
{
    return visible_count_;
}
} // namespace arc::scene
