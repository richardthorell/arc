#pragma once

#include <arc/scene/camera.h>
#include <arc/scene/hierarchy.h>
#include <arc/scene/transforms.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace offline_fixture
{
inline void verify_camera(arc::ecs::world& world)
{
    using namespace arc;
    const auto require = [](bool condition)
    {
        if (!condition) throw std::runtime_error("Public SDK runtime camera acceptance failed");
    };
    const auto authored = scene::find_active_camera(world);
    require(authored.valid());
    // The fixture owns camera policy. No native host or renderer internals are used.
    const auto selected = world.create();
    auto& pose = world.emplace<scene::transform_component>(selected, world.get<scene::transform_component>(authored));
    auto& camera = world.emplace<scene::camera_component>(selected, world.get<scene::camera_component>(authored));
    const auto authored_pose = pose;
    pose.set_position({3, 2, 7});
    pose.rotation = math::from_axis_angle(math::vector3f{0, 1, 0}, 0.4f);
    require(scene::select_camera(world, selected));
    require(scene::find_active_camera(world) == selected);
    scene::update_world_transforms(world);
    const auto target = math::transform_point(pose.world, math::vector3f{1, 1, -5});
    const auto behind = math::transform_point(pose.world, math::vector3f{0, 0, 5});
    for (const auto projection : {scene::camera_projection::perspective, scene::camera_projection::orthographic})
    {
        camera.projection = projection;
        for (const auto viewport :
             {scene::camera_viewport{0, 0, 1280, 720, 1}, scene::camera_viewport{80, 40, 600, 1000, 2}})
        {
            scene::camera_view view;
            require(scene::make_camera_view(camera, pose, viewport, view));
            scene::projected_point projected;
            require(scene::world_to_screen(view, target, projected) && projected.inside);
            math::vector3f restored;
            require(scene::screen_to_world(view, projected.screen, projected.depth, restored));
            require(math::length(restored - target) < 0.005f);
            scene::camera_ray ray;
            require(scene::screen_to_ray(view, projected.screen, ray));
            require(math::length(math::normalize(target - ray.origin) - ray.direction) < 0.002f);
            require(scene::world_to_screen(view, behind, projected) && !projected.in_front && !projected.inside);
            const auto original_fov = camera.fov_y_radians;
            const auto original_height = camera.orthographic_height;
            camera.fov_y_radians *= 0.8f;
            camera.orthographic_height *= 0.8f;
            scene::camera_view zoomed;
            require(scene::make_camera_view(camera, pose, viewport, zoomed));
            require(zoomed.projection(0, 0) > view.projection(0, 0));
            camera.fov_y_radians = original_fov;
            camera.orthographic_height = original_height;
        }
    }
    // Leave a game-selected orthographic camera with a changed pose for actual GPU extraction.
    pose = authored_pose;
    pose.position[0] += 0.25f;
    pose.position[1] += 2.0f;
    pose.rotation = math::from_axis_angle(math::vector3f{1, 0, 0}, -0.45f);
    pose.mark_dirty();
    camera.projection = scene::camera_projection::orthographic;
    camera.orthographic_height = 10;
    scene::update_world_transforms(world);
    std::cout << "ARC offline runtime camera verified\n";
}
} // namespace offline_fixture
