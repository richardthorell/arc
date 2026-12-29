#pragma once

#include "windows_vulkan_presenter.h"
#include "windows_graphics_smoke.h"

#include <filesystem>
#include <fstream>

namespace arc::platform::windows
{
/** Opt-in packaged GPU acceptance. Never used by ordinary client launches. */
class windows_scene_smoke
{
public:
    std::string start(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session,
                      bool first_frame_only = false);
    std::string after_present(void* window, windows_vulkan_presenter& presenter,
                              project::packaged_runtime_session& session, double wall_seconds = 0.0);
    [[nodiscard]] bool graphics() const noexcept
    {
        return graphics_;
    }
    [[nodiscard]] bool fixed_timestep() const noexcept
    {
        return graphics_ || features_;
    }
    [[nodiscard]] bool finished() const noexcept
    {
        return graphics_ ? graphics_check_.finished() : finished_;
    }

private:
    windows_graphics_smoke graphics_check_;
    bool graphics_{};
    bool features_{};
    bool material_iteration_{};
    std::uint32_t wait_frames_{};
    std::uint64_t material_status_generation_{}, material_status_attempt_{}, material_status_rejected_{};
    std::filesystem::path directory_;
    std::vector<std::byte> first_pixels_;
    std::vector<std::byte> first_objects_;
    render::render_gpu_scene_profile initial_resources_;
    ecs::entity_guid observed_entity_{};
    std::uint64_t capture_id_{1};
    std::uint32_t frames_{};
    std::uint32_t restarts_{};
    bool finished_{};
    bool imported_instance_{};
    bool first_frame_only_{};
    bool first_frame_written_{};
    std::ifstream input_script_;
    std::uint32_t script_commands_{};
    bool script_paused_{};
    std::uint64_t script_tick_{};
    std::uint32_t script_paused_frames_{};
};
} // namespace arc::platform::windows
