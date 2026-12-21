#pragma once

#include <arc/project/runtime_session.h>
#include <arc/render/renderer.h>
#include <arc/scene/cooked_material_hydration.h>
#include <arc/scene/cooked_mesh_hydration.h>
#include <arc/scene/cooked_texture_hydration.h>

#include <cstdint>
#include <memory>
#include <string>

namespace arc::platform::windows
{
/** Owns renderer-generation resources for one packaged Win32 client window. */
class windows_vulkan_presenter final : public project::packaged_scene_presenter
{
public:
    windows_vulkan_presenter() = default;
    ~windows_vulkan_presenter() noexcept;

    windows_vulkan_presenter(const windows_vulkan_presenter&) = delete;
    windows_vulkan_presenter& operator=(const windows_vulkan_presenter&) = delete;

    [[nodiscard]] std::string initialize(void* native_window, project::packaged_runtime_session& session);
    [[nodiscard]] std::string present(std::uint32_t width, std::uint32_t height, float delta_seconds);
    void shutdown() noexcept;
    void request_capture(std::uint64_t id)
    {
        if (renderer_)
            renderer_->request_frame_capture({.capture_id = id,
                                              .channels = {render::render_capture_channel::output_color,
                                                           render::render_capture_channel::object_id}});
    }
    [[nodiscard]] render::render_frame_capture_result capture() const
    {
        return renderer_ ? renderer_->last_frame_capture() : render::render_frame_capture_result{};
    }
    [[nodiscard]] render::render_gpu_scene_profile resources() const
    {
        return renderer_ ? renderer_->last_frame_profile().gpu_scene : render::render_gpu_scene_profile{};
    }
    [[nodiscard]] render::render_ui_profile ui_profile() const
    {
        return renderer_ ? renderer_->backend()->last_frame_profile().ui : render::render_ui_profile{};
    }
    [[nodiscard]] double present_milliseconds() const noexcept
    {
        return present_milliseconds_;
    }

    project::project_status prepare(framework::runtime_world_id previous, framework::runtime_world& next,
                                    const project::packaged_scene_payload& scene) override;
    void commit() noexcept override;
    void rollback() noexcept override;
    void release() noexcept override;

private:
    struct scene_residency
    {
        framework::runtime_world_id world{};
        scene::cooked_mesh_residencies meshes;
        scene::cooked_material_residencies materials;
        scene::cooked_texture_residencies textures;
        render::texture_handle primitive_texture{};
        render::material_handle primitive_material{};
    };
    [[nodiscard]] std::string hydrate_scene(framework::runtime_world& world,
                                            const project::packaged_scene_payload& scene, scene_residency& resident);
    void release_scene(scene_residency& resident) noexcept;

    project::packaged_runtime_session* session_{};
    std::unique_ptr<render::renderer> renderer_;
    scene_residency active_;
    scene_residency pending_;
    std::uint64_t frame_index_{};
    double present_milliseconds_{};
};
} // namespace arc::platform::windows
