#include <arc/scene/query.h>
#include <arc/scene/transforms.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <limits>

TEST_CASE("radius queries use spherical distance and shared scene filters", "[scene][query]")
{
    using namespace arc;
    ecs::world world;
    const auto add = [&](math::vector3f position)
    {
        const auto entity = world.create();
        world.emplace<scene::transform_component>(entity, scene::transform_component{.position = position});
        world.emplace<scene::bounds_component>(entity,
                                               scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
        return entity;
    };
    const auto tangent = add({2, 0, 0});
    const auto corner = add({2, 2, 0}); // Overlaps query cube, outside query sphere.
    const auto hidden = add({0, 0, 0});
    const auto inactive = add({0, 0, 0});
    world.emplace<scene::mesh_renderer_component>(hidden, scene::mesh_renderer_component{.visible = false});
    world.emplace<scene::active_component>(inactive, scene::active_component{.active = false});

    CHECK(scene::overlap_scene_radius(world, {}, 1) == std::vector{tangent});
    CHECK(scene::overlap_scene_radius(world, {}, 0).empty());
    CHECK(scene::overlap_scene_radius(world, {}, 1, {.ignore_entity = tangent}).empty());
    CHECK(scene::overlap_scene_radius(world, {}, 1, {.include_inactive = true}).size() == 2);
    CHECK(scene::overlap_scene_radius(world, {}, 1, {.include_hidden = true}).size() == 2);
    const std::array ignored{tangent, hidden, inactive};
    CHECK(scene::overlap_scene_radius(world, {}, 1,
                                      {.ignored_entities = ignored, .include_inactive = true, .include_hidden = true})
              .empty());
    const auto both = scene::overlap_scene_radius(world, {}, 1.5F);
    REQUIRE(both.size() == 2);
    CHECK(std::find(both.begin(), both.end(), corner) != both.end());
    REQUIRE(world.destroy(tangent));
    CHECK(scene::overlap_scene_radius(world, {}, 1).empty());
}

TEST_CASE("radius queries reject invalid inputs and respect cached world transforms", "[scene][query]")
{
    using namespace arc;
    ecs::world world;
    const auto entity = world.create();
    scene::transform_component transform{.position = {3, 0, 0}, .scale = {2, 1, 1}};
    transform.world = scene::local_matrix(transform);
    transform.dirty = false;
    transform.position = {100, 100, 100}; // Cached world is authoritative after hierarchy propagation.
    world.emplace<scene::transform_component>(entity, transform);
    world.emplace<scene::bounds_component>(entity, scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
    CHECK(scene::overlap_scene_radius(world, {}, 1) == std::vector{entity});
    CHECK(scene::overlap_scene_radius(world, {}, -1).empty());
    CHECK(scene::overlap_scene_radius(world, {}, std::numeric_limits<float>::quiet_NaN()).empty());
    CHECK(scene::overlap_scene_radius(world, {}, std::numeric_limits<float>::infinity()).empty());
    CHECK(scene::overlap_scene_radius(world, {std::numeric_limits<float>::quiet_NaN(), 0, 0}, 1).empty());
    // Squared finite radii must not overflow to a false all-space match.
    world.get<scene::transform_component>(entity).world = math::identity<float, 4>();
    CHECK(scene::overlap_scene_radius(world, {3e38F, 0, 0}, 1e38F).empty());
}
