#include <arc/project/runtime_benchmark.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <vector>
#include <limits>
#include <catch2/catch_approx.hpp>

TEST_CASE("Benchmark launch arguments preserve typed values and reject ambiguous requests")
{
    using namespace arc::project;
    const auto report = (std::filesystem::temp_directory_path() / "Bistro reports/result.json").string();
    const std::array<std::string_view, 13> args{"--benchmark", "--benchmark-report",   report, "--benchmark-bookmark",
                                                "05-entrance", "--benchmark-duration", "1800", "--benchmark-width",
                                                "2560",        "--benchmark-height",   "1440", "--benchmark-auto-exit",
                                                "--unrelated"};
    const auto parsed = parse_runtime_benchmark_arguments(args);
    REQUIRE(parsed);
    REQUIRE(parsed.value());
    CHECK(parsed.value()->report == report);
    CHECK(parsed.value()->bookmark == "05-entrance");
    CHECK(parsed.value()->duration_seconds == 1800);
    CHECK(parsed.value()->width == 2560);
    CHECK(parsed.value()->height == 1440);
    CHECK(parsed.value()->auto_exit);
    CHECK_FALSE(parsed.value()->capture_directory);
    const auto absent = parse_runtime_benchmark_arguments({});
    REQUIRE(absent);
    CHECK_FALSE(absent.value());

    for (const auto invalid : {"nan", "inf", "-1", "0", "86401", "12oops"})
    {
        const std::array<std::string_view, 5> request{"--benchmark", "--benchmark-report", report,
                                                      "--benchmark-duration", invalid};
        CHECK_FALSE(parse_runtime_benchmark_arguments(request));
    }
    const std::array<std::string_view, 5> duplicate{"--benchmark", "--benchmark-report", report, "--benchmark", "x"};
    CHECK_FALSE(parse_runtime_benchmark_arguments(duplicate));
    const std::array<std::string_view, 2> missing_switch{"--benchmark-report", report};
    CHECK_FALSE(parse_runtime_benchmark_arguments(missing_switch));
    const std::array<std::string_view, 5> unknown{"--benchmark", "--benchmark-report", report, "--benchmark-typo", "1"};
    CHECK_FALSE(parse_runtime_benchmark_arguments(unknown));
}

TEST_CASE("Benchmark statistics use frame-time means including the slowest one percent")
{
    std::vector<double> frames(100, 10.0);
    frames.back() = 100.0;
    const auto stats = arc::project::summarize_benchmark_timings(frames);
    REQUIRE(stats);
    CHECK(stats->samples == 100);
    CHECK(stats->average_fps == Catch::Approx(1000.0 / 10.9));
    CHECK(stats->one_percent_low_fps == 10.0);
    CHECK(stats->median_ms == 10.0);
    CHECK(stats->p95_ms == 10.0);
    CHECK(stats->p99_ms == 10.0);
    CHECK(stats->maximum_ms == 100.0);
    frames.push_back(200.0);
    CHECK(arc::project::summarize_benchmark_timings(frames)->one_percent_low_fps == Catch::Approx(1000.0 / 150.0));
    CHECK_FALSE(arc::project::summarize_benchmark_timings({}));
    for (const auto bad :
         {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        frames.front() = bad;
        CHECK_FALSE(arc::project::summarize_benchmark_timings(frames));
    }
}
