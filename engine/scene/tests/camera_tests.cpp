#include <arc/scene/camera.h>
#include <arc/scene/hierarchy.h>
#include <arc/scene/query.h>
#include <arc/scene/render_scene.h>
#include <arc/scene/transforms.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <numbers>

namespace
{
using namespace arc;

void near(const math::vector3f& actual, const math::vector3f& expected)
{
    for (std::size_t axis = 0; axis < 3; ++axis)
        REQUIRE(actual[axis] == Catch::Approx(expected[axis]).margin(0.002f));
}

ecs::entity add_camera(ecs::world& world, math::vector3f position = {})
{
    const auto entity = world.create();
    world.emplace<scene::transform_component>(entity).set_position(position);
    world.emplace<scene::camera_component>(entity);
    return entity;
}
} // namespace

TEST_CASE("runtime camera selection matches extraction and rejects stale or disabled targets", "[camera]")
{
    ecs::world world;
    const auto first = add_camera(world, {0.0f, 0.0f, 10.0f});
    const auto second = add_camera(world, {2.0f, 0.0f, 10.0f});
    REQUIRE(scene::find_active_camera(world) == first);
    REQUIRE(scene::find_active_camera(world, second) == second);
    REQUIRE(scene::select_camera(world, second));
    REQUIRE_FALSE(world.get<scene::camera_component>(first).active);
    REQUIRE(scene::find_active_camera(world, first) == second);
    world.emplace<scene::active_component>(first, false);
    REQUIRE_FALSE(scene::select_camera(world, first));
    const auto incomplete = world.create();
    world.emplace<scene::camera_component>(incomplete);
    REQUIRE_FALSE(scene::select_camera(world, incomplete));
    REQUIRE(scene::find_active_camera(world) == second);

    render::renderer renderer;
    REQUIRE(scene::render_scene(world, renderer, 1600, 900).camera_found);
    const auto frame = renderer.frame_queue().commit(1);
    const auto& rendered = std::get<render::render_world_event>(frame.events.front().payload).packet->camera;
    scene::camera_view snapshot;
    REQUIRE(scene::make_camera_view(world.get<scene::camera_component>(second),
                                    world.get<scene::transform_component>(second), {0, 0, 1600, 900}, snapshot));
    for (std::size_t row = 0; row < 4; ++row)
        for (std::size_t column = 0; column < 4; ++column)
            REQUIRE(rendered.view_projection(row, column) == snapshot.view_projection(row, column));
    REQUIRE(world.destroy(second));
    REQUIRE_FALSE(scene::select_camera(world, second));
    REQUIRE_FALSE(scene::find_active_camera(world).valid());
}

TEST_CASE("camera projection round trips perspective and orthographic with aspect DPI and viewport offsets", "[camera]")
{
    scene::camera_component camera;
    camera.near_plane = 0.1f;
    camera.far_plane = 100.0f;
    scene::transform_component transform;
    transform.set_position({3.0f, 2.0f, 7.0f});
    transform.rotation = math::from_axis_angle(math::vector3f{0, 1, 0}, 0.4f);
    const auto world_point = math::transform_point(scene::local_matrix(transform), math::vector3f{1, 1, -5});
    for (const auto projection : {scene::camera_projection::perspective, scene::camera_projection::orthographic})
    {
        camera.projection = projection;
        for (const auto viewport :
             {scene::camera_viewport{0, 0, 1600, 900, 1}, scene::camera_viewport{80, 40, 600, 1000, 2},
              scene::camera_viewport{20, 60, 900, 900, 1.5f}})
        {
            scene::camera_view view;
            REQUIRE(scene::make_camera_view(camera, transform, viewport, view));
            scene::projected_point projected;
            REQUIRE(scene::world_to_screen(view, world_point, projected));
            REQUIRE(projected.inside);
            REQUIRE(projected.in_front);
            math::vector3f restored;
            REQUIRE(scene::screen_to_world(view, projected.screen, projected.depth, restored));
            near(restored, world_point);
            scene::camera_ray ray;
            REQUIRE(scene::screen_to_ray(view, projected.screen, ray));
            REQUIRE(math::length(ray.direction) == Catch::Approx(1));
            near(math::normalize(world_point - ray.origin), ray.direction);
            REQUIRE(scene::world_to_screen(
                view, math::transform_point(scene::local_matrix(transform), math::vector3f{0, 0, -5}), projected));
            REQUIRE(projected.screen[0] == Catch::Approx((viewport.x + viewport.width / 2) / viewport.dpi_scale));
            REQUIRE(projected.screen[1] == Catch::Approx((viewport.y + viewport.height / 2) / viewport.dpi_scale));
        }
    }
}

TEST_CASE("camera zoom and near plane rays use the rendered projection", "[camera]")
{
    scene::camera_component camera;
    camera.near_plane = 1;
    camera.far_plane = 20;
    camera.fov_y_radians = std::numbers::pi_v<float> / 2;
    camera.orthographic_height = 4;
    scene::camera_view view;
    for (const auto projection : {scene::camera_projection::perspective, scene::camera_projection::orthographic})
    {
        camera.projection = projection;
        REQUIRE(scene::make_camera_view(camera, {}, {0, 0, 800, 400, 2}, view));
        scene::projected_point point;
        REQUIRE(scene::world_to_screen(view, {1, 1, -2}, point));
        REQUIRE(point.screen[0] == Catch::Approx(250));
        REQUIRE(point.screen[1] == Catch::Approx(50));
        scene::camera_ray center, corner;
        REQUIRE(scene::screen_to_ray(view, {200, 100}, center));
        REQUIRE(scene::screen_to_ray(view, {400, 0}, corner));
        near(center.origin, {0, 0, -1});
        near(center.direction, {0, 0, -1});
        if (projection == scene::camera_projection::orthographic)
        {
            near(corner.origin, {4, 2, -1});
            near(corner.direction, center.direction);
            camera.orthographic_height = 2;
        }
        else
        {
            near(corner.origin, {2, 1, -1});
            near(corner.direction, math::normalize(math::vector3f{2, 1, -1}));
            camera.fov_y_radians = 2 * std::atan(0.5f);
        }
        REQUIRE(scene::make_camera_view(camera, {}, {0, 0, 800, 400, 2}, view));
        REQUIRE(scene::world_to_screen(view, {1, 1, -2}, point));
        REQUIRE(point.screen[0] == Catch::Approx(300));
        REQUIRE(point.screen[1] == Catch::Approx(0).margin(0.0001f));
    }
}

TEST_CASE("camera projection distinguishes behind near far and offscreen points", "[camera]")
{
    for (const auto projection : {scene::camera_projection::perspective, scene::camera_projection::orthographic})
    {
        scene::camera_component camera;
        camera.projection = projection;
        camera.near_plane = 1;
        camera.far_plane = 10;
        scene::camera_view view;
        REQUIRE(scene::make_camera_view(camera, {}, {0, 0, 800, 600}, view));
        scene::projected_point point;
        REQUIRE(scene::world_to_screen(view, {0, 0, 2}, point));
        REQUIRE_FALSE(point.in_front);
        REQUIRE_FALSE(point.inside);
        for (const auto position : {math::vector3f{0, 0, -0.5f}, math::vector3f{0, 0, -11}, math::vector3f{100, 0, -5}})
        {
            REQUIRE(scene::world_to_screen(view, position, point));
            REQUIRE(point.in_front);
            REQUIRE_FALSE(point.inside);
        }
        if (projection == scene::camera_projection::perspective)
            REQUIRE_FALSE(scene::world_to_screen(view, {0, 0, 0}, point));
    }
}

TEST_CASE("camera snapshots use parent transforms and rays hit existing scene queries", "[camera]")
{
    ecs::world world;
    const auto parent = world.create();
    auto& pose = world.emplace<scene::transform_component>(parent);
    pose.set_position({4, 2, 0});
    pose.rotation = math::from_axis_angle(math::vector3f{0, 1, 0}, std::numbers::pi_v<float> / 2);
    const auto camera = add_camera(world, {0, 0, 5});
    REQUIRE(scene::reparent(world, camera, parent, {}, scene::reparent_transform_policy::preserve_local));
    scene::update_world_transforms(world);
    scene::camera_view view;
    REQUIRE(scene::make_camera_view(world.get<scene::camera_component>(camera),
                                    world.get<scene::transform_component>(camera), {0, 0, 800, 600}, view));
    scene::projected_point projected;
    REQUIRE(scene::world_to_screen(view, {4, 2, 0}, projected));
    REQUIRE(projected.screen[0] == Catch::Approx(400));
    REQUIRE(projected.screen[1] == Catch::Approx(300));
    scene::camera_ray ray;
    REQUIRE(scene::screen_to_ray(view, projected.screen, ray));
    const auto target = world.create();
    world.emplace<scene::transform_component>(target).set_position({4, 2, 0});
    world.emplace<scene::bounds_component>(target).local_bounds = {{-1, -1, -1}, {1, 1, 1}};
    const auto hit = scene::raycast_scene(world, nullptr, ray.origin, ray.direction, 20);
    REQUIRE(hit.entity == target);
    near(hit.position, {5, 2, 0});
}

TEST_CASE("invalid camera inputs fail without overwriting outputs", "[camera]")
{
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    scene::camera_component camera;
    scene::camera_view view;
    REQUIRE(scene::make_camera_view(camera, {}, {0, 0, 800, 600}, view));
    for (const auto viewport : {scene::camera_viewport{}, scene::camera_viewport{0, 0, 1, 1, 0},
                                scene::camera_viewport{0, 0, -1, 1}, scene::camera_viewport{nan, 0, 1, 1}})
        REQUIRE_FALSE(scene::make_camera_view(camera, {}, viewport, view));
    REQUIRE(view.viewport.width == 800);
    auto invalid = camera;
    invalid.fov_y_radians = nan;
    REQUIRE_FALSE(scene::make_camera_view(invalid, {}, view.viewport, view));
    invalid = camera;
    invalid.near_plane = invalid.far_plane;
    REQUIRE_FALSE(scene::make_camera_view(invalid, {}, view.viewport, view));
    invalid = camera;
    invalid.projection = scene::camera_projection::orthographic;
    invalid.orthographic_height = 0;
    REQUIRE_FALSE(scene::make_camera_view(invalid, {}, view.viewport, view));
    scene::transform_component transform;
    transform.scale = {0, 1, 1};
    REQUIRE_FALSE(scene::make_camera_view(camera, transform, view.viewport, view));
    transform.scale = {1, 1, 1};
    transform.position = {nan, 0, 0};
    REQUIRE_FALSE(scene::make_camera_view(camera, transform, view.viewport, view));
    scene::projected_point point{.depth = 42};
    REQUIRE_FALSE(scene::world_to_screen(view, {nan, 0, 0}, point));
    REQUIRE(point.depth == 42);
    math::vector3f restored{42, 42, 42};
    REQUIRE_FALSE(scene::screen_to_world(view, {0, 0}, -1, restored));
    REQUIRE_FALSE(scene::screen_to_world(view, {nan, 0}, 0, restored));
    near(restored, {42, 42, 42});
    scene::camera_ray ray{.origin = {42, 42, 42}};
    REQUIRE_FALSE(scene::screen_to_ray({}, {0, 0}, ray));
    near(ray.origin, {42, 42, 42});
}
