#pragma once

#include "windows_vulkan_presenter.h"
#include <memory>

namespace arc::platform::windows
{
/** Opt-in measurement host. Ordinary packaged launches construct no recorder. */
class windows_benchmark
{
public:
    windows_benchmark();
    ~windows_benchmark();
    std::string start(windows_vulkan_presenter&, project::packaged_runtime_session&, double startup_ms);
    void before_advance();
    std::string after_present(windows_vulkan_presenter&, double advance_ms);
    [[nodiscard]] bool auto_exit() const noexcept;
    std::string finish(std::string_view failure);

private:
    struct implementation;
    std::unique_ptr<implementation> impl_;
};
} // namespace arc::platform::windows
