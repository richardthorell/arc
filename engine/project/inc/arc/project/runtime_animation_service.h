#pragma once

#include <arc/framework/runtime_world.h>
#include <arc/render/animation_asset.h>

namespace arc::render
{
class renderer;
}

namespace arc::project
{
inline constexpr auto runtime_animation_service_id = framework::make_runtime_service_id("arc.project.animation");

struct runtime_animation_asset_id
{
    std::uint64_t value{};
    explicit operator bool() const noexcept
    {
        return value != 0;
    }
};

/** Shared immutable rig/clip/mesh resources with per-entity evaluation and skin palettes.
 * Hosts attach/detach with renderer lifetime. Call on the simulation thread; scheduled callers
 * declare exclusive world access and writes to skinned_mesh_renderer_component. Bind requires
 * that component to exist already. Entity transforms and animation evaluation remain separate. */
class runtime_animation_service final : public framework::runtime_service
{
public:
    runtime_animation_service();
    ~runtime_animation_service() override;
    framework::runtime_service_id id() const noexcept override
    {
        return runtime_animation_service_id;
    }
    std::string_view name() const noexcept override
    {
        return "Runtime Animation";
    }

    bool attach(framework::runtime_world& world, render::renderer& renderer);
    void detach(framework::runtime_world_id world) noexcept;
    [[nodiscard]] bool available(framework::runtime_world_id world) const noexcept;
    [[nodiscard]] runtime_animation_asset_id register_asset(framework::runtime_world_id world,
                                                            render::animated_mesh_asset asset,
                                                            render::material_descriptor material);
    bool release_asset(runtime_animation_asset_id asset) noexcept;
    bool bind(framework::runtime_entity entity, runtime_animation_asset_id asset, std::string_view clip);
    bool unbind(framework::runtime_entity entity) noexcept;
    bool transition(framework::runtime_entity entity, std::string_view clip, float duration_seconds);
    bool seek(framework::runtime_entity entity, float time_seconds);
    /** Advance and upload palettes; destroyed/rebound entities retire their instances first. */
    bool update(framework::runtime_world_id world, float delta_seconds);
    [[nodiscard]] std::optional<math::matrix4f> joint_model_matrix(framework::runtime_entity entity,
                                                                   std::string_view joint) const;
    [[nodiscard]] std::span<const animation::animation_event> events(framework::runtime_entity entity) const noexcept;
    [[nodiscard]] std::size_t instance_count() const noexcept;
    [[nodiscard]] std::size_t asset_count() const noexcept;
    void on_shutdown(framework::runtime_service_context&) noexcept override;

private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};
} // namespace arc::project
