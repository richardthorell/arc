#include <arc/scene/render_scene.h>
#include <arc/scene/ui_canvas.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("Scene UI layers scale and follow valid camera-projected anchors", "[scene][ui]")
{
    using namespace arc;
    ecs::world world;
    const auto camera = world.create();
    world.emplace<scene::transform_component>(camera).set_position({0, 0, 10});
    world.emplace<scene::camera_component>(camera);
    const auto target = world.create();
    world.emplace<scene::transform_component>(target);
    const auto top = world.create();
    auto& anchored = world.emplace<scene::ui_canvas_component>(top);
    anchored.layer = 1;
    anchored.world_anchor = target;
    anchored.offset = {5, 7};
    anchored.scale = 2;
    anchored.draws.quad({1, 2, 4, 5}, {1, 0, 0, 1});
    auto& background = world.emplace<scene::ui_canvas_component>(world.create());
    background.draws.quad({0, 0, 1600, 900}, {0, 0, 1, 1});
    render::renderer renderer;
    const auto extract = [&]
    {
        REQUIRE(scene::render_scene(world, renderer, 800, 600).camera_found);
        auto packet = renderer.frame_queue().commit(1);
        return std::get<render::render_world_event>(packet.events.front().payload).packet->ui;
    };
    auto list = extract();
    REQUIRE(list.vertices().size() == 12);
    CHECK(list.vertices()[2].position[0] == 800);
    CHECK(list.vertices()[2].position[1] == 600);
    CHECK(list.vertices()[6].position[0] == Catch::Approx(407));
    CHECK(list.vertices()[6].position[1] == Catch::Approx(311));
    CHECK(list.vertices()[8].position[0] == Catch::Approx(415));
    CHECK(list.vertices()[6].color[0] == 1);
    CHECK(list.batches().size() == 1);
    world.get<scene::transform_component>(target).set_position({1, 0, 0});
    CHECK(extract().vertices()[6].position[0] > list.vertices()[6].position[0]);
    world.get<scene::transform_component>(target).set_position({0, 0, 20});
    CHECK(extract().vertices().size() == 6);
    REQUIRE(world.destroy(target));
    CHECK(extract().vertices().size() == 6);
    world.emplace<scene::active_component>(top, false);
    CHECK(extract().vertices().size() == 6);
}
