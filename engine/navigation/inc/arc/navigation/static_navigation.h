#pragma once

#include <arc/navigation/navigation.h>

#include <span>

namespace arc::navigation
{

struct static_obstacle
{
    navigation_bounds bounds{};
    navigation_layer layer_mask = all_layers;
};

/** A finite, flat XZ walking surface, independent of render or terrain topology. */
struct static_navigation_surface
{
    math::vector<float, 2> minimum{};
    math::vector<float, 2> maximum{};
    float elevation = 0.0F;
    std::span<const static_obstacle> obstacles{};
};

/**
 * Route an upright agent around static, axis-aligned blockers on a flat surface.
 * Radius shrinks the surface and expands blocker XZ rectangles conservatively;
 * height and layers select blockers. Touching the clearance boundary is allowed.
 * Endpoints must lie on the surface elevation. Invalid input and disconnected
 * endpoints return unreachable. Partial paths only truncate a reachable route to
 * max_path_length; they do not approximate unreachable destinations.
 *
 * The deterministic visibility graph uses O(B) scratch storage and O(B^3) work
 * for B blockers. Intended for small static layouts; cache paths at project level.
 * This is not a navmesh, terrain builder, dynamic avoidance or physics solver.
 */
[[nodiscard]] path_result find_path(const static_navigation_surface& surface, const path_query& query);

} // namespace arc::navigation
