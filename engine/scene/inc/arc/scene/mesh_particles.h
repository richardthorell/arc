#pragma once

#include <arc/ecs/world.h>
#include <arc/scene/components.h>
#include <arc/vfx/cpu_particles.h>

#include <span>
#include <vector>

namespace arc::scene
{

/**
 * Bounded CPU particle rendering through ordinary scene mesh extraction.
 * The pool borrows immutable prototype mesh/material handles; their owner must
 * retain them until destroy(). No renderer resources are cloned or released.
 * Create/destroy require an exclusive structural world boundary. Synchronize
 * writes transform and mesh components only. Call destroy before reusing the
 * pool with another world; destroying the world itself also destroys its pool.
 */
class mesh_particle_pool
{
public:
    mesh_particle_pool() = default;
    mesh_particle_pool(const mesh_particle_pool&) = delete;
    mesh_particle_pool& operator=(const mesh_particle_pool&) = delete;

    [[nodiscard]] bool create(ecs::world& world, ecs::entity prototype, std::uint32_t capacity);
    /** Allocate hidden entities before scheduling, then bind after renderer hydration. */
    [[nodiscard]] bool allocate(ecs::world& world, std::uint32_t capacity);
    /** Writes existing components only; safe during exclusive scheduled execution. */
    [[nodiscard]] bool bind(ecs::world& world, ecs::entity prototype);
    /** Fails without mutation for the wrong world, excessive count or missing pool components. */
    [[nodiscard]] bool synchronize(ecs::world& world, const vfx::cpu_particle_emitter& emitter);
    [[nodiscard]] bool destroy(ecs::world& world);
    [[nodiscard]] std::span<const ecs::entity> entities() const noexcept;
    [[nodiscard]] std::size_t visible_count() const noexcept;

private:
    ecs::world* owner_{};
    std::vector<ecs::entity> entities_;
    std::size_t visible_count_{};
    bool bound_{};
};

} // namespace arc::scene
