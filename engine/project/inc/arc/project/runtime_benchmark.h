#pragma once

#include <arc/project/project.h>

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace arc::project
{
/** Trusted host launch inputs, never persisted in a distribution manifest.
 * Timing and capture are separate modes; a capture run is not a performance run. */
struct runtime_benchmark_options
{
    std::string bookmark{"route"};
    double duration_seconds{60.0};
    double warmup_seconds{5.0};
    std::filesystem::path report;
    std::optional<std::filesystem::path> capture_directory;
    std::uint32_t width{1920}, height{1080};
    bool auto_exit{};
};

using runtime_benchmark_options_result = core::result<std::optional<runtime_benchmark_options>, project_error>;

/** Parses only --benchmark and --benchmark-* options, ignoring other namespaces.
 * Duplicate, unknown, malformed or incomplete benchmark arguments fail closed. */
[[nodiscard]] runtime_benchmark_options_result
parse_runtime_benchmark_arguments(std::span<const std::string_view> args);
[[nodiscard]] project_status validate_runtime_benchmark_options(const runtime_benchmark_options& options);

struct benchmark_timing_statistics
{
    std::size_t samples{};
    double mean_ms{}, median_ms{}, p95_ms{}, p99_ms{}, maximum_ms{};
    double average_fps{}, one_percent_low_fps{};
};
/** Nearest-rank percentiles. FPS is reciprocal mean time, including for the
 * slowest ceil(N/100) frames. Empty/nonfinite/nonpositive samples are rejected. */
[[nodiscard]] std::optional<benchmark_timing_statistics>
summarize_benchmark_timings(std::span<const double> milliseconds);
} // namespace arc::project
