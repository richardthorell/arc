#include "vulkan_timestamp_queries.h"

#include <catch2/catch_test_macros.hpp>

namespace
{
arc::render::vulkan::detail::vulkan_timestamp_queries pending_queries(std::uint64_t frame)
{
    return {.count = 2,
            .submitted_frame = frame,
            .pending = true,
            .scopes = {{.name = "geometry", .begin_query = 0, .end_query = 1}}};
}
} // namespace

TEST_CASE("Vulkan timestamp slots consume only their own completed written queries once")
{
    using namespace arc::render::vulkan::detail;
    auto first = pending_queries(11);
    auto second = pending_queries(12);
    arc::render::render_backend_frame_profile profile;
    profile.frame_index = 14;
    int reads = 0;
    const auto read = [&](std::uint32_t count, std::uint64_t* values)
    {
        ++reads;
        CHECK(count == 2); // Unwritten queries in the 64-entry pool must never be requested.
        values[0] = 100;
        values[1] = 300;
        return VK_SUCCESS;
    };
    REQUIRE_FALSE(consume_timestamp_queries(first, false, 1000.0f, 64, profile, read));
    CHECK(first.pending);
    CHECK(reads == 0);
    REQUIRE(consume_timestamp_queries(second, true, 1000.0f, 64, profile, read));
    CHECK(profile.gpu_timings_available);
    CHECK(profile.gpu_timing_frame_index == 12);
    CHECK(profile.frame_index == 14);
    REQUIRE(profile.pass_timings.size() == 1);
    CHECK(profile.pass_timings[0].milliseconds == 0.2);
    REQUIRE_FALSE(consume_timestamp_queries(second, true, 1000.0f, 64, profile, read));
    CHECK(reads == 1);
    CHECK_FALSE(profile.gpu_timings_available);
    CHECK(profile.pass_timings.empty());
    REQUIRE(consume_timestamp_queries(first, true, 1000.0f, 64, profile, read));
    CHECK(profile.gpu_timing_frame_index == 11);
    CHECK(reads == 2);
}

TEST_CASE("Vulkan incomplete or failed timestamp reads cannot reuse older profile values")
{
    using namespace arc::render::vulkan::detail;
    for (const auto result : {VK_NOT_READY, VK_ERROR_DEVICE_LOST})
    {
        auto queries = pending_queries(7);
        arc::render::render_backend_frame_profile profile;
        profile.pass_timings = {{"old", 123.0}};
        profile.gpu_timing_frame_index = 3;
        profile.gpu_timings_available = true;
        CHECK_FALSE(consume_timestamp_queries(queries, true, 1.0f, 64, profile,
                                              [result](std::uint32_t, std::uint64_t*) { return result; }));
        CHECK_FALSE(queries.pending);
        CHECK_FALSE(profile.gpu_timings_available);
        CHECK(profile.gpu_timing_frame_index == 0);
        CHECK(profile.pass_timings.empty());
    }
}

TEST_CASE("Vulkan timestamp durations respect the queue timestamp width")
{
    using namespace arc::render::vulkan::detail;
    auto queries = pending_queries(5);
    arc::render::render_backend_frame_profile profile;
    REQUIRE(consume_timestamp_queries(queries, true, 1000.0f, 8, profile,
                                      [](std::uint32_t, std::uint64_t* values)
                                      {
                                          values[0] = 250;
                                          values[1] = 14;
                                          return VK_SUCCESS;
                                      }));
    REQUIRE(profile.pass_timings.size() == 1);
    CHECK(profile.pass_timings[0].milliseconds == 0.02);
}
