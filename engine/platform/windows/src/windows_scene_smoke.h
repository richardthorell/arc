#pragma once

#include "windows_vulkan_presenter.h"

#include <filesystem>

namespace arc::platform::windows
{
/** Opt-in packaged GPU acceptance. Never used by ordinary client launches. */
class windows_scene_smoke
{
public:
    std::string start(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session);
    std::string after_present(void* window, windows_vulkan_presenter& presenter,
                              project::packaged_runtime_session& session);
    [[nodiscard]] bool finished() const noexcept
    {
        return finished_;
    }

private:
    std::filesystem::path directory_;
    std::vector<std::byte> first_pixels_;
    std::vector<std::byte> first_objects_;
    render::render_gpu_scene_profile initial_resources_;
    std::uint64_t capture_id_{1};
    std::uint32_t frames_{};
    std::uint32_t restarts_{};
    bool finished_{};
};
} // namespace arc::platform::windows
