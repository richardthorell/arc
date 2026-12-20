#include <arc/scene/scene.h>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("World feedback overlays follow active entity lifetime without GPU handles", "[scene][ui]")
{
    using namespace arc;
    ecs::world world;
    const auto camera = world.create();
    world.emplace<scene::transform_component>(camera).set_position({0, 0, 10});
    world.emplace<scene::camera_component>(camera);
    const auto feedback = world.create();
    auto& stream = world.emplace<scene::world_overlay_component>(feedback).draws;
    stream.lines.push_back({{1, 2, 3}, {2, 3, 4}, {1, 1, 0, 1}, render::debug_overlay_depth_mode::always});
    stream.triangles.push_back({{0, 0, 0}, {1, 0, 0}, {1, 0, 1}});
    render::renderer renderer;
    const auto extract = [&]
    {
        REQUIRE(scene::render_scene(world, renderer, 800, 600).camera_found);
        auto packet = renderer.frame_queue().commit(1);
        return std::get<render::render_world_event>(packet.events.front().payload).packet->debug_overlay;
    };
    auto output = extract();
    REQUIRE(output.lines.size() == 1);
    CHECK(output.lines[0].start[1] == 2);
    CHECK(output.lines[0].depth == render::debug_overlay_depth_mode::always);
    CHECK(output.triangles.size() == 1);
    world.emplace<scene::active_component>(feedback, false);
    CHECK(extract().lines.empty());
    world.get<scene::active_component>(feedback).active = true;
    CHECK(extract().lines.size() == 1);
    REQUIRE(world.destroy(feedback));
    CHECK(extract().triangles.empty());
}
