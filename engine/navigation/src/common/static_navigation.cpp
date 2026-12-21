#include <arc/navigation/static_navigation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace arc::navigation
{
namespace
{

struct point
{
    double x{};
    double z{};
};

struct rectangle
{
    point minimum;
    point maximum;
};

double round_down(double value)
{
    const float rounded = static_cast<float>(value);
    return rounded > value ? std::nextafter(rounded, -std::numeric_limits<float>::infinity()) : rounded;
}

double round_up(double value)
{
    const float rounded = static_cast<float>(value);
    return rounded < value ? std::nextafter(rounded, std::numeric_limits<float>::infinity()) : rounded;
}

bool inside(const point& value, const rectangle& bounds)
{
    return value.x >= bounds.minimum.x && value.x <= bounds.maximum.x && value.z >= bounds.minimum.z &&
           value.z <= bounds.maximum.z;
}

bool interior(const point& value, const rectangle& bounds)
{
    return value.x > bounds.minimum.x && value.x < bounds.maximum.x && value.z > bounds.minimum.z &&
           value.z < bounds.maximum.z;
}

bool crosses_interior(const point& from, const point& to, const rectangle& bounds)
{
    double first = 0;
    double last = 1;
    const std::array origins{from.x, from.z};
    const std::array directions{to.x - from.x, to.z - from.z};
    const std::array minima{bounds.minimum.x, bounds.minimum.z};
    const std::array maxima{bounds.maximum.x, bounds.maximum.z};
    for (std::size_t axis = 0; axis < 2; ++axis)
    {
        if (directions[axis] == 0)
        {
            if (origins[axis] <= minima[axis] || origins[axis] >= maxima[axis]) return false;
            continue;
        }
        double enter = (minima[axis] - origins[axis]) / directions[axis];
        double leave = (maxima[axis] - origins[axis]) / directions[axis];
        if (enter > leave) std::swap(enter, leave);
        first = std::max(first, enter);
        last = std::min(last, leave);
        if (first >= last) return false;
    }
    return first < last;
}

double distance(const point& from, const point& to)
{
    return std::hypot(to.x - from.x, to.z - from.z);
}

} // namespace

path_result find_path(const static_navigation_surface& surface, const path_query& query)
{
    if (validate(query) != validation_error::none || !std::isfinite(surface.elevation) ||
        query.start[1] != surface.elevation || query.goal[1] != surface.elevation)
        return {};
    for (std::size_t axis = 0; axis < 2; ++axis)
        if (!std::isfinite(surface.minimum[axis]) || !std::isfinite(surface.maximum[axis]) ||
            surface.minimum[axis] >= surface.maximum[axis])
            return {};

    const double radius = query.agent.radius;
    // Waypoints are floats. Round clearance boundaries conservatively so converting
    // a graph corner back to the public vector cannot put an agent inside a blocker.
    const rectangle surface_bounds{{round_up(surface.minimum[0] + radius), round_up(surface.minimum[1] + radius)},
                                   {round_down(surface.maximum[0] - radius), round_down(surface.maximum[1] - radius)}};
    const point start{query.start[0], query.start[2]};
    const point goal{query.goal[0], query.goal[2]};
    if (!inside(start, surface_bounds) || !inside(goal, surface_bounds)) return {};

    std::vector<rectangle> blockers;
    blockers.reserve(surface.obstacles.size());
    for (const auto& obstacle : surface.obstacles)
    {
        if (validate(obstacle.bounds) != validation_error::none) return {};
        if ((obstacle.layer_mask & query.agent.layer_mask) == 0 || obstacle.bounds.maximum[1] <= surface.elevation ||
            obstacle.bounds.minimum[1] >= static_cast<double>(surface.elevation) + query.agent.height)
            continue;
        const rectangle expanded{
            {round_down(obstacle.bounds.minimum[0] - radius), round_down(obstacle.bounds.minimum[2] - radius)},
            {round_up(obstacle.bounds.maximum[0] + radius), round_up(obstacle.bounds.maximum[2] + radius)}};
        if (expanded.maximum.x < surface_bounds.minimum.x || expanded.minimum.x > surface_bounds.maximum.x ||
            expanded.maximum.z < surface_bounds.minimum.z || expanded.minimum.z > surface_bounds.maximum.z)
            continue;
        if (interior(start, expanded) || interior(goal, expanded)) return {};
        blockers.push_back(expanded);
    }

    const auto traversable = [&](const point& value)
    {
        return inside(value, surface_bounds) && std::none_of(blockers.begin(), blockers.end(), [&](const auto& blocker)
                                                             { return interior(value, blocker); });
    };
    const auto visible = [&](const point& from, const point& to)
    {
        return std::none_of(blockers.begin(), blockers.end(),
                            [&](const auto& blocker) { return crosses_interior(from, to, blocker); });
    };
    std::vector<point> vertices{start, goal};
    for (const auto& blocker : blockers)
    {
        const std::array corners{blocker.minimum, point{blocker.minimum.x, blocker.maximum.z}, blocker.maximum,
                                 point{blocker.maximum.x, blocker.minimum.z}};
        for (const auto& corner : corners)
            if (traversable(corner)) vertices.push_back(corner);
    }

    // Evaluate edges on demand: no dense matrix or persistent project/world state.
    std::vector<double> lengths(vertices.size(), std::numeric_limits<double>::infinity());
    std::vector<std::size_t> previous(vertices.size(), vertices.size());
    std::vector<bool> visited(vertices.size(), false);
    lengths[0] = 0;
    for (std::size_t iteration = 0; iteration < vertices.size(); ++iteration)
    {
        auto nearest = vertices.size();
        for (std::size_t index = 0; index < vertices.size(); ++index)
            if (!visited[index] && std::isfinite(lengths[index]) &&
                (nearest == vertices.size() || lengths[index] < lengths[nearest]))
                nearest = index;
        if (nearest == vertices.size()) return {};
        if (nearest == 1) break;
        visited[nearest] = true;
        for (std::size_t index = 1; index < vertices.size(); ++index)
        {
            if (visited[index]) continue;
            const double candidate = lengths[nearest] + distance(vertices[nearest], vertices[index]);
            if (candidate < lengths[index] && visible(vertices[nearest], vertices[index]))
            {
                lengths[index] = candidate;
                previous[index] = nearest;
            }
        }
    }
    if (!std::isfinite(lengths[1]) || lengths[1] > std::numeric_limits<float>::max() ||
        (lengths[1] > query.max_path_length && !query.allow_partial_path))
        return {};
    std::vector<std::size_t> route;
    for (std::size_t vertex = 1; vertex != 0; vertex = previous[vertex])
        route.push_back(vertex);
    route.push_back(0);
    std::reverse(route.begin(), route.end());

    path_result result{.status = path_status::complete};
    result.points.reserve(route.size());
    result.points.push_back(query.start);
    double accumulated = 0;
    for (std::size_t index = 1; index < route.size(); ++index)
    {
        const auto& from = vertices[route[index - 1]];
        const auto& to = vertices[route[index]];
        const double segment = distance(from, to);
        if (accumulated + segment > query.max_path_length)
        {
            const double ratio = (query.max_path_length - accumulated) / segment;
            result.points.push_back({static_cast<float>(from.x + (to.x - from.x) * ratio), surface.elevation,
                                     static_cast<float>(from.z + (to.z - from.z) * ratio)});
            result.status = path_status::partial;
            result.length = query.max_path_length;
            return result;
        }
        accumulated += segment;
        result.points.push_back({static_cast<float>(to.x), surface.elevation, static_cast<float>(to.z)});
    }
    result.length = static_cast<float>(accumulated);
    return result;
}

} // namespace arc::navigation
