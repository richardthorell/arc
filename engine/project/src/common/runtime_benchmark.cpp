#include <arc/project/runtime_benchmark.h>

#include <charconv>
#include <cmath>
#include <set>
#include <algorithm>
#include <numeric>
#include <vector>

namespace arc::project
{
namespace
{
project_error invalid(std::string message)
{
    return {.code = project_error_code::invalid_descriptor, .field = "benchmark", .message = std::move(message)};
}
template <class Number> bool number(std::string_view text, Number& value)
{
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}
std::filesystem::path utf8_path(std::string_view text)
{
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}
} // namespace

project_status validate_runtime_benchmark_options(const runtime_benchmark_options& value)
{
    if (value.bookmark.empty() || value.bookmark.size() > 128 ||
        value.bookmark.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") !=
            std::string::npos)
        return project_status::failure(invalid("Bookmark must be a short authored identifier"));
    if (!std::isfinite(value.duration_seconds) || value.duration_seconds < 0.1 || value.duration_seconds > 86400 ||
        !std::isfinite(value.warmup_seconds) || value.warmup_seconds < 0 || value.warmup_seconds > 3600)
        return project_status::failure(invalid("Duration or warmup is outside the supported finite range"));
    if (value.width < 64 || value.height < 64 || value.width > 8192 || value.height > 8192)
        return project_status::failure(invalid("Benchmark extent must be between 64 and 8192 pixels per axis"));
    if (!value.report.is_absolute() || value.report.filename().empty() || value.report.extension() != ".json")
        return project_status::failure(invalid("Report must be an absolute JSON file path"));
    if (value.capture_directory && !value.capture_directory->is_absolute())
        return project_status::failure(invalid("Capture directory must be absolute"));
    return project_status::success();
}

runtime_benchmark_options_result parse_runtime_benchmark_arguments(std::span<const std::string_view> args)
{
    runtime_benchmark_options options;
    std::set<std::string_view> seen;
    bool enabled{}, has_options{};
    for (std::size_t index = 0; index < args.size(); ++index)
    {
        const auto key = args[index];
        if (key != "--benchmark" && !key.starts_with("--benchmark-")) continue;
        has_options = true;
        if (!seen.insert(key).second)
            return runtime_benchmark_options_result::failure(invalid("Duplicate benchmark option"));
        if (key == "--benchmark")
        {
            enabled = true;
            continue;
        }
        if (key == "--benchmark-auto-exit")
        {
            options.auto_exit = true;
            continue;
        }
        if (index + 1 == args.size() || args[index + 1].starts_with("--"))
            return runtime_benchmark_options_result::failure(invalid("Benchmark option is missing a value"));
        const auto value = args[++index];
        bool valid = true;
        if (key == "--benchmark-bookmark")
            options.bookmark = value;
        else if (key == "--benchmark-duration")
            valid = number(value, options.duration_seconds);
        else if (key == "--benchmark-warmup")
            valid = number(value, options.warmup_seconds);
        else if (key == "--benchmark-report")
            options.report = utf8_path(value);
        else if (key == "--benchmark-capture-directory")
            options.capture_directory = utf8_path(value);
        else if (key == "--benchmark-width")
            valid = number(value, options.width);
        else if (key == "--benchmark-height")
            valid = number(value, options.height);
        else
            return runtime_benchmark_options_result::failure(invalid("Unknown benchmark option"));
        if (!valid) return runtime_benchmark_options_result::failure(invalid("Malformed numeric benchmark option"));
    }
    if (has_options && !enabled)
        return runtime_benchmark_options_result::failure(invalid("Benchmark options require --benchmark"));
    if (!enabled) return runtime_benchmark_options_result::success(std::nullopt);
    const auto valid = validate_runtime_benchmark_options(options);
    if (!valid) return runtime_benchmark_options_result::failure(valid.error());
    return runtime_benchmark_options_result::success(std::move(options));
}

std::optional<benchmark_timing_statistics> summarize_benchmark_timings(std::span<const double> milliseconds)
{
    if (milliseconds.empty() || std::any_of(milliseconds.begin(), milliseconds.end(),
                                            [](double value) { return !std::isfinite(value) || value <= 0; }))
        return std::nullopt;
    std::vector<double> sorted(milliseconds.begin(), milliseconds.end());
    std::sort(sorted.begin(), sorted.end());
    const auto count = sorted.size();
    const auto percentile = [&](double fraction)
    { return sorted[static_cast<std::size_t>(std::ceil(count * fraction)) - 1]; };
    const auto mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / count;
    const auto slow_count = (count + 99) / 100;
    const auto slow_mean =
        std::accumulate(sorted.end() - static_cast<std::ptrdiff_t>(slow_count), sorted.end(), 0.0) / slow_count;
    if (!std::isfinite(mean) || !std::isfinite(slow_mean)) return std::nullopt;
    return benchmark_timing_statistics{count,           mean,          percentile(.5), percentile(.95),
                                       percentile(.99), sorted.back(), 1000.0 / mean,  1000.0 / slow_mean};
}
} // namespace arc::project
