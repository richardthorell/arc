#pragma once

#include <arc/physics/collision_asset.h>
#include <arc/scene/physics_transform_authority.h>

#include <functional>

namespace arc::project
{
class runtime_catalog_session;

/** Owns solver state per runtime world. Attach before starting systems; stop and
 * replacement retire bodies and invalidate outstanding transform leases.
 * Static geometry is immutable after attachment. Reattach to change its shape.
 */
class runtime_physics_service final : public scene::physics_transform_authority_service
{
public:
    using collision_loader = std::function<physics::world_result<physics::collision_asset>(assets::asset_guid)>;
    runtime_physics_service();
    ~runtime_physics_service() override;
    [[nodiscard]] physics::world_result<bool> attach(framework::runtime_world& world, collision_loader loader);
    [[nodiscard]] physics::world_result<bool> attach(framework::runtime_world& world, runtime_catalog_session& catalog);
    void detach(framework::runtime_world_id world) noexcept;
    [[nodiscard]] physics::world_result<physics::advance_result> update(framework::runtime_world_id world,
                                                                        double seconds);
    [[nodiscard]] bool input(framework::runtime_entity entity, const physics::character_input& input);
    [[nodiscard]] std::optional<physics::character_state> character(framework::runtime_entity entity) const;
    [[nodiscard]] bool teleport(framework::runtime_entity entity, const math::vector3f& world_feet_position);
    [[nodiscard]] bool suspend(framework::runtime_entity entity, bool suspended);
    void clear_inputs() noexcept;
    /** Changes when a world is paused or its input is cleared. Gameplay-owned
     * held-state adapters must reset before submitting input for the new epoch. */
    [[nodiscard]] std::uint64_t input_epoch(framework::runtime_world_id world) const noexcept;
    [[nodiscard]] std::size_t world_count() const noexcept;
    [[nodiscard]] scene::physics_transform_owner owner(framework::runtime_world_id world,
                                                       ecs::entity entity) const noexcept override;
    [[nodiscard]] std::unique_ptr<scene::physics_transform_hold>
    acquire(framework::runtime_world_id world, ecs::entity entity,
            const scene::transform_component& local) noexcept override;
    void on_shutdown(framework::runtime_service_context&) noexcept override;

private:
    struct implementation;
    std::shared_ptr<implementation> impl_;
};
} // namespace arc::project
