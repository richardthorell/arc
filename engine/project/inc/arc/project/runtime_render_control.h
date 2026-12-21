#pragma once

#include <arc/framework/runtime_world.h>
#include <arc/project/project.h>
#include <arc/render/material.h>

#include <memory>
#include <span>

namespace arc::render
{
class renderer;
}

namespace arc::project
{
inline constexpr auto runtime_render_control_id = framework::make_runtime_service_id("arc.project.render_control");

/** Per-entity numeric material overrides. Shared cooked materials remain immutable.
 * Call from serial runtime callbacks, or a scheduled system declaring exclusive
 * world access and write access to mesh_renderer_component. Renderer commands execute later at
 * presentation. Structural entity changes still use the ECS command buffer.
 *
 * A host attaches after resource hydration and detaches before releasing resources
 * or destroying worlds. An unattached/headless world reports a normal failure.
 * This API is backend-neutral; it does not expose device objects. */
class runtime_render_control final : public framework::runtime_service
{
public:
    runtime_render_control();
    ~runtime_render_control() override;
    [[nodiscard]] framework::runtime_service_id id() const noexcept override
    {
        return runtime_render_control_id;
    }
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "Runtime Render Control";
    }

    bool attach(framework::runtime_world& world, render::renderer& renderer);
    void detach(framework::runtime_world_id world) noexcept;
    /** Retire overrides whose entity was destroyed or whose material was replaced. */
    void collect(framework::runtime_world_id world);
    [[nodiscard]] bool available(framework::runtime_world_id world) const noexcept;
    [[nodiscard]] project_status
    set_material_parameters(framework::runtime_entity entity,
                            std::span<const render::material_parameter_override> parameters);
    [[nodiscard]] project_status reset_material_parameters(framework::runtime_entity entity);
    [[nodiscard]] std::size_t instance_count() const noexcept;
    void on_shutdown(framework::runtime_service_context&) noexcept override;

private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};
} // namespace arc::project
