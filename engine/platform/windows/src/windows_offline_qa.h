#pragma once

#include "windows_vulkan_presenter.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace arc::platform::windows
{
/** Opt-in external offline QA; ordinary packaged entrypoints do no QA work. */
class windows_offline_qa
{
public:
    windows_offline_qa();
    ~windows_offline_qa();
    [[nodiscard]] static bool requested() noexcept;
    std::string start(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session);
    void before_advance() noexcept;
    std::string after_present(void* window, windows_vulkan_presenter& presenter,
                              project::packaged_runtime_session& session, double wall_seconds,
                              double advance_milliseconds, std::uint32_t completed_ticks);
    [[nodiscard]] bool finished() const noexcept;
    /** Called after session shutdown so a clean teardown is part of completion. */
    std::string finish(std::string_view failure);

private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};
} // namespace arc::platform::windows
