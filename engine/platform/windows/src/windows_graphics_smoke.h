#pragma once

#include "windows_vulkan_presenter.h"

#include <filesystem>
#include <fstream>

namespace arc::platform::windows
{
/** Opt-in moving-camera capture sequence, supplied outside the packaged game. */
class windows_graphics_smoke
{
public:
    std::string start(const std::filesystem::path& directory, windows_vulkan_presenter& presenter,
                      project::packaged_runtime_session& session);
    std::string after_present(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session,
                              double wall_seconds);
    bool finished() const noexcept
    {
        return finished_;
    }

private:
    struct stage
    {
        std::string name;
        std::uint32_t frames{};
        math::vector3f position{};
        math::vector3f target{};
        int automatic{}, aa{}, shadows{}, transparent{}, capture{};
        float ev{}, compensation{}, light_scale{};
    };
    std::string next(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session);
    std::string pose(project::packaged_runtime_session& session, float fraction);
    std::filesystem::path directory_;
    std::ifstream script_;
    std::ofstream timings_;
    stage stage_;
    math::vector3f previous_position_{};
    std::uint32_t stage_index_{}, frame_{}, capture_wait_{};
    bool finished_{};
};
} // namespace arc::platform::windows
