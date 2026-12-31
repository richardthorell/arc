#pragma once

#include <arc/framework/service.h>
#include <arc/project/runtime_benchmark.h>

#include <map>

namespace arc::project
{
inline constexpr auto runtime_benchmark_service_id = framework::make_runtime_service_id("arc.project.benchmark");

/** Serial host/presentation contract. The host supplies elapsed measurement
 * time; project systems select an authored camera and acknowledge the view.
 * No file IO, capture, renderer or platform objects are exposed to gameplay. */
class runtime_benchmark_service final : public framework::runtime_service
{
public:
    explicit runtime_benchmark_service(runtime_benchmark_options value) : options(std::move(value)) {}
    [[nodiscard]] framework::runtime_service_id id() const noexcept override
    {
        return runtime_benchmark_service_id;
    }
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "Runtime Benchmark";
    }

    const runtime_benchmark_options options;
    double elapsed_seconds{};
    bool view_selected{};
    bool completed{};
    /** Project-defined progress counters, sampled by the host before teardown.
     * Updated on the serial gameplay thread; names and values must be finite and bounded. */
    std::map<std::string, double, std::less<>> project_metrics;
};
} // namespace arc::project
