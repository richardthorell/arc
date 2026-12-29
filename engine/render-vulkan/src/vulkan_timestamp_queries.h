#pragma once

#include <arc/render/render_backend.h>

#include <vulkan/vulkan.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace arc::render::vulkan::detail
{
struct vulkan_timestamp_scope
{
    std::string name;
    std::uint32_t begin_query{};
    std::uint32_t end_query{};
};

// Owned by the command-buffer/fence slot. Never reset while that slot is in flight.
struct vulkan_timestamp_queries
{
    static constexpr std::uint32_t capacity = 64;
    VkQueryPool pool{};
    std::uint32_t count{};
    std::uint64_t submitted_frame{};
    bool pending{};
    std::vector<vulkan_timestamp_scope> scopes;
};

inline void clear_timestamp_profile(render_backend_frame_profile& profile)
{
    profile.pass_timings.clear();
    profile.gpu_timing_frame_index = 0;
    profile.gpu_timings_available = false;
}

// The callback reads exactly the written queries. Availability alone cannot prove freshness:
// an older submission's values remain available until the queued reset actually executes.
template <typename ReadQueries>
bool consume_timestamp_queries(vulkan_timestamp_queries& queries, bool fence_complete, float period,
                               std::uint32_t valid_bits, render_backend_frame_profile& profile,
                               ReadQueries&& read_queries)
{
    clear_timestamp_profile(profile);
    if (!fence_complete || !queries.pending) return false;
    queries.pending = false;
    if (queries.count == 0 || queries.count > queries.capacity || queries.scopes.empty() || valid_bits == 0 ||
        valid_bits > 64 || !std::isfinite(period) || period <= 0.0f)
        return false;
    std::array<std::uint64_t, vulkan_timestamp_queries::capacity> values{};
    if (read_queries(queries.count, values.data()) != VK_SUCCESS) return false;
    const auto mask =
        valid_bits == 64 ? std::numeric_limits<std::uint64_t>::max() : (std::uint64_t{1} << valid_bits) - 1;
    profile.pass_timings.reserve(queries.scopes.size());
    for (const auto& scope : queries.scopes)
    {
        if (scope.begin_query >= queries.count || scope.end_query >= queries.count)
        {
            clear_timestamp_profile(profile);
            return false;
        }
        const auto ticks = (values[scope.end_query] - values[scope.begin_query]) & mask;
        profile.pass_timings.push_back(
            {.name = scope.name, .milliseconds = static_cast<double>(ticks) * period / 1'000'000.0});
    }
    profile.gpu_timing_frame_index = queries.submitted_frame;
    profile.gpu_timings_available = true;
    return true;
}
} // namespace arc::render::vulkan::detail
