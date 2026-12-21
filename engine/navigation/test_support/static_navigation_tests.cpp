#include <arc/navigation/static_navigation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace
{
using namespace arc::navigation;

void require(bool condition)
{
    if (!condition) throw std::runtime_error("Static navigation acceptance failed");
}

bool same_point(const arc::math::vector3f& first, const arc::math::vector3f& second)
{
    return first[0] == second[0] && first[1] == second[1] && first[2] == second[2];
}

// Independent geometric check: every returned segment stays at least radius away
// from the original blocker, sampled at 1 cm. The solver uses expanded rectangles.
void verify_clearance(const path_result& path, const static_navigation_surface& surface, const path_query& query)
{
    require(path.status == path_status::complete && path.points.size() >= 2);
    require(same_point(path.points.front(), query.start) && same_point(path.points.back(), query.goal));
    double measured_length = 0;
    for (std::size_t index = 1; index < path.points.size(); ++index)
    {
        const arc::math::vector3f delta = path.points[index] - path.points[index - 1];
        const float length = arc::math::length(delta);
        measured_length += length;
        const auto samples = static_cast<unsigned>(std::ceil(length * 100)) + 1;
        for (unsigned sample = 0; sample <= samples; ++sample)
        {
            const arc::math::vector3f point = path.points[index - 1] + delta * (static_cast<float>(sample) / samples);
            require(point[0] >= surface.minimum[0] + query.agent.radius - 1e-5F &&
                    point[0] <= surface.maximum[0] - query.agent.radius + 1e-5F &&
                    point[2] >= surface.minimum[1] + query.agent.radius - 1e-5F &&
                    point[2] <= surface.maximum[1] - query.agent.radius + 1e-5F);
            for (const auto& blocker : surface.obstacles)
            {
                if ((blocker.layer_mask & query.agent.layer_mask) == 0 ||
                    blocker.bounds.maximum[1] <= surface.elevation ||
                    blocker.bounds.minimum[1] >= surface.elevation + query.agent.height)
                    continue;
                const double dx = std::max({static_cast<double>(blocker.bounds.minimum[0]) - point[0], 0.0,
                                            point[0] - static_cast<double>(blocker.bounds.maximum[0])});
                const double dz = std::max({static_cast<double>(blocker.bounds.minimum[2]) - point[2], 0.0,
                                            point[2] - static_cast<double>(blocker.bounds.maximum[2])});
                require(std::hypot(dx, dz) >= query.agent.radius - 1e-5);
            }
        }
    }
    require(std::abs(measured_length - path.length) < 1e-4);
}
} // namespace

int main()
{
    std::array blockers{static_obstacle{.bounds = {{-1, 0, -2}, {1, 3, 2}}}};
    static_navigation_surface surface{.minimum = {-10, -10}, .maximum = {10, 10}, .obstacles = blockers};
    path_query query{.start = {-8, 0, 0}, .goal = {8, 0, 0}};
    const auto route = find_path(surface, query);
    verify_clearance(route, surface, query);
    require(route.length > 16 && route.points.size() == 4);
    const auto repeated = find_path(surface, query);
    require(std::equal(route.points.begin(), route.points.end(), repeated.points.begin(), repeated.points.end(),
                       same_point));

    // A taller agent cannot walk beneath the suspended blocker.
    blockers[0].bounds.minimum[1] = 2;
    require(find_path(surface, query).points.size() == 2);
    query.agent.height = 2.1F;
    verify_clearance(find_path(surface, query), surface, query);
    query.agent.layer_mask = 2;
    blockers[0].layer_mask = 1;
    require(find_path(surface, query).points.size() == 2);

    // A narrow passage between blockers admits a small agent, not a wide one.
    std::array corridor{static_obstacle{.bounds = {{-1, -1, -10}, {1, 3, -0.6F}}},
                        static_obstacle{.bounds = {{-1, -1, 0.6F}, {1, 3, 10}}}};
    surface.obstacles = corridor;
    query.agent = {};
    verify_clearance(find_path(surface, query), surface, query);
    query.agent.radius = 0.7F;
    require(find_path(surface, query).status == path_status::unreachable);
    query.allow_partial_path = true;
    require(find_path(surface, query).status == path_status::unreachable);

    // Max distance cannot silently return a complete route beyond the budget.
    surface.obstacles = {};
    query = {.start = {-8, 0, 0}, .goal = {8, 0, 0}, .max_path_length = 3};
    require(find_path(surface, query).status == path_status::unreachable);
    query.allow_partial_path = true;
    const auto partial = find_path(surface, query);
    require(partial.status == path_status::partial && partial.length == 3);
    require(same_point(partial.points.back(), {-5, 0, 0}));
    query.max_path_length = std::numeric_limits<float>::infinity();
    query.goal = query.start;
    require(find_path(surface, query).status == path_status::complete && find_path(surface, query).length == 0);

    query.goal = {0, 0, 0};
    query.start = {-10, 0, 0}; // Agent extends beyond the surface.
    require(find_path(surface, query).status == path_status::unreachable);
    query.start = {-8, 1, 0}; // No implicit projection onto another floor.
    require(find_path(surface, query).status == path_status::unreachable);
    query.start = {-8, 0, 0};
    query.agent.radius = std::numeric_limits<float>::quiet_NaN();
    require(find_path(surface, query).status == path_status::unreachable);
    query.agent.radius = 0.5F;
    surface.maximum[0] = std::numeric_limits<float>::infinity();
    require(find_path(surface, query).status == path_status::unreachable);
    surface.maximum[0] = 10;
    blockers[0].bounds.minimum[0] = 5;
    surface.obstacles = blockers;
    require(find_path(surface, query).status == path_status::unreachable);

    // Overlapping blockers must not contribute corners inside one another.
    std::array overlapping{static_obstacle{.bounds = {{-2, 0, -2}, {1, 3, 1}}},
                           static_obstacle{.bounds = {{-1, 0, -1}, {2, 3, 2}}}};
    surface.obstacles = overlapping;
    query.goal = {8, 0, 0};
    verify_clearance(find_path(surface, query), surface, query);
    query.goal = {0, 0, 0};
    require(find_path(surface, query).status == path_status::unreachable);

    // At large coordinates, a sub-ULP radius must still survive float waypoints.
    std::array distant{static_obstacle{.bounds = {{100000000, 0, -16}, {100000016, 3, 16}}}};
    surface = {.minimum = {99999936, -100}, .maximum = {100000080, 100}, .obstacles = distant};
    query = {.start = {99999960, 0, 0}, .goal = {100000048, 0, 0}};
    verify_clearance(find_path(surface, query), surface, query);
    return 0;
}
