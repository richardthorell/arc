#include <arc/scene/hierarchy.h>

#include <catch2/catch_test_macros.hpp>

#include <utility>

TEST_CASE("unchanged hierarchy updates preserve bounds and do not append change events", "[scene][hierarchy]")
{
    using namespace arc;
    ecs::world world;
    const auto parent = world.create();
    world.emplace<scene::transform_component>(parent).set_position({10, 0, 0});
    const auto child = world.create();
    world.emplace<scene::transform_component>(child).set_scale({2, 3, 4});
    world.emplace<scene::bounds_component>(child, scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
    REQUIRE(scene::reparent(world, child, parent, {}, scene::reparent_transform_policy::preserve_local));
    scene::update_world_transforms(world);
    const auto& read = std::as_const(world);
    const auto& bounds = read.get<scene::bounds_component>(child);
    CHECK_FALSE(bounds.dirty);
    CHECK(bounds.world_bounds.min[0] == 8);
    CHECK(bounds.world_bounds.max[0] == 12);
    CHECK(bounds.world_bounds.min[1] == -3);
    CHECK(bounds.world_bounds.max[2] == 4);
    const auto revision = world.revision();
    for (int frame = 0; frame < 120; ++frame)
        scene::update_world_transforms(world);
    CHECK(world.revision() == revision);

    // Existing direct field writes must keep working even without mark_dirty().
    world.get<scene::transform_component>(parent).position[0] = 20;
    scene::update_world_transforms(world);
    CHECK(read.get<scene::transform_component>(child).world(0, 3) == 20);
    CHECK(bounds.world_bounds.min[0] == 18);
    CHECK(bounds.world_bounds.max[0] == 22);
    CHECK_FALSE(bounds.dirty);

    auto& edited_bounds = world.get<scene::bounds_component>(child);
    edited_bounds.local_bounds.max[0] = 5;
    // Bounds field edits also remain compatible without an explicit dirty flag.
    scene::update_world_transforms(world);
    CHECK(bounds.world_bounds.max[0] == 30);
    CHECK_FALSE(bounds.dirty);
}
