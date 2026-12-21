#pragma once

#include <arc/navigation/static_navigation.h>
#include <arc/scene/query.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace offline_fixture
{
namespace spatial_acceptance
{
using clock = std::chrono::steady_clock;
using arc::math::vector3f;

inline void require(bool condition)
{
    if (!condition) throw std::runtime_error("Public SDK spatial acceptance failed");
}

inline double milliseconds(clock::duration elapsed)
{
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

struct instance
{
    arc::ecs::entity entity;
    vector3f position;
    vector3f extent;
    bool active;
    bool visible;
};

inline bool included(const instance& item, const arc::scene::scene_query_filter& filter)
{
    return (filter.include_inactive || item.active) && (filter.include_hidden || item.visible) &&
           item.entity != filter.ignore_entity &&
           std::find(filter.ignored_entities.begin(), filter.ignored_entities.end(), item.entity) ==
               filter.ignored_entities.end();
}

inline bool radius_reference(const instance& item, const vector3f& center, float radius)
{
    double squared = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        // Fixture owns translation-only boxes: no engine transform/query helper.
        const double outside =
            std::max(0.0, std::abs(static_cast<double>(center[axis]) - item.position[axis]) - item.extent[axis]);
        squared += outside * outside;
    }
    return squared <= static_cast<double>(radius) * radius;
}

inline double ray_reference(const instance& item, const vector3f& origin, const vector3f& direction)
{
    // Intersect each box face independently rather than reusing the engine's slab test.
    std::array<double, 3> normalized{};
    const double length =
        std::sqrt(static_cast<double>(direction[0]) * direction[0] + static_cast<double>(direction[1]) * direction[1] +
                  static_cast<double>(direction[2]) * direction[2]);
    bool inside = true;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        normalized[axis] = direction[axis] / length;
        inside = inside && std::abs(static_cast<double>(origin[axis]) - item.position[axis]) <= item.extent[axis];
    }
    if (inside) return 0;
    double nearest = std::numeric_limits<double>::infinity();
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        if (normalized[axis] == 0) continue;
        for (const double sign : {-1.0, 1.0})
        {
            const double plane = item.position[axis] + sign * item.extent[axis];
            const double distance = (plane - origin[axis]) / normalized[axis];
            if (distance < 0) continue;
            bool face_hit = true;
            for (std::size_t other = 0; other < 3; ++other)
            {
                if (other == axis) continue;
                const double point = origin[other] + normalized[other] * distance;
                face_hit = face_hit && std::abs(point - item.position[other]) <= item.extent[other];
            }
            if (face_hit) nearest = std::min(nearest, distance);
        }
    }
    return nearest;
}

inline void verify_queries(std::size_t count)
{
    using namespace arc;
    ecs::world world;
    std::vector<instance> instances;
    instances.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
    {
        const auto entity = world.create();
        const vector3f extent{0.25F, 0.5F, 0.25F};
        world.emplace<scene::transform_component>(entity);
        world.emplace<scene::bounds_component>(
            entity, scene::bounds_component{
                        .local_bounds = {{-extent[0], -extent[1], -extent[2]}, {extent[0], extent[1], extent[2]}}});
        world.emplace<scene::active_component>(entity, scene::active_component{.active = index % 7 != 0});
        world.emplace<scene::mesh_renderer_component>(entity,
                                                      scene::mesh_renderer_component{.visible = index % 11 != 0});
        instances.push_back({entity, {}, extent, index % 7 != 0, index % 11 != 0});
    }
    constexpr unsigned ticks = 8;
    constexpr unsigned queries_per_tick = 8;
    const std::array ignored{instances[0].entity, instances[count / 3].entity, instances[count / 2].entity};
    double radius_ms = 0;
    double ray_ms = 0;
    double update_ms = 0;
    unsigned radius_matches = 0;
    unsigned directional_hits = 0;
    for (unsigned tick = 0; tick < ticks; ++tick)
    {
        const auto update_start = clock::now();
        for (std::size_t index = 0; index < count; ++index)
        {
            auto& item = instances[index];
            item.position = {static_cast<float>(index % 128) * 1.25F - 80 + tick * 0.0625F, 0.5F,
                             static_cast<float>(index / 128) * 1.25F - 40 + static_cast<float>(index % 3) * 0.03125F -
                                 tick * 0.015625F};
            world.get<scene::transform_component>(item.entity).set_position(item.position);
        }
        update_ms += milliseconds(clock::now() - update_start);
        for (unsigned query = 0; query < queries_per_tick; ++query)
        {
            const scene::scene_query_filter filter{.ignore_entity = instances[query * 17].entity,
                                                   .ignored_entities = ignored,
                                                   .include_inactive = (query & 1) != 0,
                                                   .include_hidden = (query & 2) != 0};
            const vector3f center{-70 + query * 15.0F, 0.75F, -40 + tick * 0.125F};
            const float radius = 2 + query * 0.5F;
            const auto radius_start = clock::now();
            auto actual = scene::overlap_scene_radius(world, center, radius, filter);
            radius_ms += milliseconds(clock::now() - radius_start);
            std::vector<ecs::entity> expected;
            for (const auto& item : instances)
                if (included(item, filter) && radius_reference(item, center, radius)) expected.push_back(item.entity);
            const auto order = [](ecs::entity first, ecs::entity second) { return first.index < second.index; };
            std::sort(actual.begin(), actual.end(), order);
            std::sort(expected.begin(), expected.end(), order);
            require(actual == expected);
            radius_matches += static_cast<unsigned>(actual.size());

            const vector3f origin{-100, 0.5F, -40 + static_cast<float>(query % (count / 128)) * 1.25F};
            const vector3f direction{3, 0, query % 2 == 0 ? 0.0F : 0.03125F};
            const auto ray_start = clock::now();
            const auto hit = scene::raycast_scene(world, nullptr, origin, direction, 200, filter);
            ray_ms += milliseconds(clock::now() - ray_start);
            ecs::entity nearest;
            double distance = std::numeric_limits<double>::infinity();
            for (const auto& item : instances)
            {
                if (!included(item, filter)) continue;
                const double candidate = ray_reference(item, origin, direction);
                if (candidate <= 200 && candidate < distance)
                {
                    distance = candidate;
                    nearest = item.entity;
                }
            }
            require(hit.entity == nearest);
            if (hit)
            {
                require(!hit.exact && std::abs(hit.distance - distance) < 0.005);
                ++directional_hits;
            }
        }
    }
    require(radius_matches > 0 && directional_hits > 0);
    std::cout << "ARC spatial profile: entities=" << count << " ticks=" << ticks
              << " radius_queries=" << ticks * queries_per_tick << " ray_queries=" << ticks * queries_per_tick
              << " update_ms=" << update_ms << " radius_ms=" << radius_ms << " ray_ms=" << ray_ms
              << " radius_matches=" << radius_matches << " directional_hits=" << directional_hits << '\n';
}

inline void verify_navigation()
{
    using namespace arc;
    using namespace navigation;
    const std::array obstacles{static_obstacle{.bounds = {{-2, 0, -3}, {0, 3, 3}}},
                               static_obstacle{.bounds = {{2, 0, 1}, {4, 3, 4}}},
                               static_obstacle{.bounds = {{2, 0, -5}, {4, 3, -2}}}};
    const static_navigation_surface surface{.minimum = {-10, -10}, .maximum = {10, 10}, .obstacles = obstacles};
    struct moving_agent
    {
        vector3f position;
        path_result path;
        std::size_t next = 1;
    };
    std::vector<moving_agent> agents;
    constexpr unsigned count = 64;
    const auto route_start = clock::now();
    for (unsigned index = 0; index < count; ++index)
    {
        const path_query query{.start = {-8, 0, -6 + index * 12.0F / (count - 1)},
                               .goal = {8, 0, 6 - index * 12.0F / (count - 1)}};
        auto route = find_path(surface, query);
        require(route.status == path_status::complete && math::length(route.points.front() - query.start) == 0 &&
                math::length(route.points.back() - query.goal) == 0);
        agents.push_back({query.start, std::move(route)});
    }
    const double route_ms = milliseconds(clock::now() - route_start);
    unsigned reached = 0;
    unsigned ticks = 0;
    for (; ticks < 1200 && reached < count; ++ticks)
    {
        reached = 0;
        for (auto& agent : agents)
        {
            float remaining = 2.0F / 60;
            while (remaining > 0 && agent.next < agent.path.points.size())
            {
                const vector3f delta = agent.path.points[agent.next] - agent.position;
                const float distance = math::length(delta);
                if (distance <= remaining)
                {
                    agent.position = agent.path.points[agent.next++];
                    remaining -= distance;
                }
                else
                {
                    agent.position = agent.position + delta * (remaining / distance);
                    remaining = 0;
                }
            }
            if (agent.next == agent.path.points.size()) ++reached;
            for (const auto& blocker : obstacles)
            {
                const double dx = std::max({static_cast<double>(blocker.bounds.minimum[0]) - agent.position[0], 0.0,
                                            agent.position[0] - static_cast<double>(blocker.bounds.maximum[0])});
                const double dz = std::max({static_cast<double>(blocker.bounds.minimum[2]) - agent.position[2], 0.0,
                                            agent.position[2] - static_cast<double>(blocker.bounds.maximum[2])});
                require(std::hypot(dx, dz) >= 0.5 - 0.0001);
            }
        }
    }
    require(reached == count);
    const std::array corridor{static_obstacle{.bounds = {{-1, 0, -10}, {1, 3, -0.6F}}},
                              static_obstacle{.bounds = {{-1, 0, 0.6F}, {1, 3, 10}}}};
    const static_navigation_surface narrow{.minimum = {-10, -10}, .maximum = {10, 10}, .obstacles = corridor};
    path_query query{.start = {-8, 0, 0}, .goal = {8, 0, 0}};
    require(find_path(narrow, query).status == path_status::complete);
    query.agent.radius = 0.7F;
    require(find_path(narrow, query).status == path_status::unreachable);
    std::cout << "ARC navigation verified: agents=" << count << " blockers=" << obstacles.size()
              << " route_ms=" << route_ms << " movement_ticks=" << ticks << " clearance=0.5 unreachable=1\n";
}
} // namespace spatial_acceptance

inline void verify_spatial_acceptance()
{
    for (const std::size_t count : {256U, 2048U, 8192U})
        spatial_acceptance::verify_queries(count);
    spatial_acceptance::verify_navigation();
    std::cout
        << "ARC offline spatial acceptance verified: filtered radius and directional references, static navigation\n";
}
} // namespace offline_fixture
