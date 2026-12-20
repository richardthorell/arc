#pragma once

#include <arc/framework/runtime.h>
#include <arc/scene/camera.h>
#include <arc/scene/query.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace offline_fixture
{
// Project policy: select the imported object, otherwise intersect the ground plane.
// This intentionally uses conservative bounds, without renderer/GPU readback access.
struct pointer_target
{
    arc::ecs::entity entity{};
    arc::math::vector3f position{};
};

inline pointer_target resolve_pointer(const arc::ecs::world& world, const arc::scene::camera_view& camera,
                                      const arc::ecs::simulation_input_command& command,
                                      const arc::scene::scene_query_filter& filter)
{
    using namespace arc;
    scene::camera_ray ray;
    const math::vector2f logical{static_cast<float>(command.x) / camera.viewport.dpi_scale,
                                 static_cast<float>(command.y) / camera.viewport.dpi_scale};
    if (!scene::screen_to_ray(camera, logical, ray)) throw std::runtime_error("Cannot construct pointer ray");
    const auto hit = scene::raycast_scene(world, nullptr, ray.origin, ray.direction, 1000, filter);
    if (hit) return {hit.entity, hit.position};
    if (std::abs(ray.direction[1]) < 1e-6f) throw std::runtime_error("Pointer ray is parallel to ground");
    const float distance = -ray.origin[1] / ray.direction[1];
    if (distance < 0 || distance > 1000) throw std::runtime_error("Ground is outside pointer range");
    return {{}, ray.origin + ray.direction * distance};
}

inline void verify_pointer_input(arc::ecs::world& scene_world)
{
    using namespace arc;
    const auto require = [](bool condition)
    {
        if (!condition) throw std::runtime_error("Public SDK pointer input acceptance failed");
    };
    ecs::entity selectable;
    scene_world.view<scene::name_component>().each(
        [&](ecs::entity entity, const scene::name_component& name)
        {
            if (name.value == "Imported Textured Box") selectable = entity;
        });
    require(selectable.valid());
    // Bounds are runtime query data. Supply the generated box's known [-1,1]
    // extent before graphics realization, using the same cooked entity/transform.
    if (!scene_world.has<scene::bounds_component>(selectable))
        scene_world.emplace<scene::bounds_component>(
            selectable, scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
    std::vector<ecs::entity> ignored;
    scene_world.view<scene::bounds_component>().each(
        [&](ecs::entity entity, const scene::bounds_component&)
        {
            if (entity != selectable) ignored.push_back(entity);
        });
    const scene::scene_query_filter filter{.ignored_entities = ignored};
    const auto selected_camera = scene::find_active_camera(scene_world);
    scene::camera_view camera;
    require(scene::make_camera_view(scene_world.get<scene::camera_component>(selected_camera),
                                    scene_world.get<scene::transform_component>(selected_camera),
                                    {80, 40, 1280, 720, 2}, camera));
    const auto position =
        math::transform_point(scene_world.get<scene::transform_component>(selectable).world, math::vector3f{});
    scene::projected_point entity_screen, ground_screen;
    const math::vector3f ground{3, 0, 0};
    require(scene::world_to_screen(camera, position, entity_screen) && entity_screen.inside);
    require(scene::world_to_screen(camera, ground, ground_screen) && ground_screen.inside);

    // Drive the installed SDK's real scheduler deterministically against the cooked
    // scene, without depending on OS timing or modifying the packaged host's loop.
    framework::application app;
    framework::runtime host(app);
    auto& world = host.worlds().create({.name = "Pointer acceptance", .install_placeholder_systems = false});
    require(world.attach_entities(scene_world));
    std::vector<pointer_target> actions;
    bool held{};
    require(world.systems().add({.name = "Project pointer actions",
                                 .phase = ecs::system_phase::gameplay_commands,
                                 .exclusive_world_access = true,
                                 .execute = [&](ecs::system_context& context)
                                 {
                                     for (const auto& command : context.input().commands)
                                     {
                                         if (command.kind == ecs::simulation_input_kind::focus && command.value == 0)
                                             held = false;
                                         if (command.kind != ecs::simulation_input_kind::mouse_button ||
                                             command.code != static_cast<int>(framework::mouse_button::left))
                                             continue;
                                         held = command.action == ecs::simulation_input_action::pressed;
                                         if (held)
                                             actions.push_back(
                                                 resolve_pointer(context.owner(), camera, command, filter));
                                     }
                                 }}));
    unsigned ui_presses{};
    const auto token = host.push_input_interceptor(
        [&](const framework::event& event)
        {
            if (event.x >= 64) return false;
            if (event.type == framework::event_type::mouse_button_down) ++ui_presses;
            return true;
        });
    require(token.valid());
    world.on_stop([&host, token] { (void)host.remove_input_interceptor(token); });
    host.start();
    const auto pointer = [&](framework::event_type type, const scene::projected_point& point)
    {
        host.dispatch({.type = type,
                       .button = framework::mouse_button::left,
                       .x = static_cast<int>(std::lround(point.screen[0] * camera.viewport.dpi_scale)),
                       .y = static_cast<int>(std::lround(point.screen[1] * camera.viewport.dpi_scale))});
    };
    const auto press = framework::event_type::mouse_button_down;
    const auto release = framework::event_type::mouse_button_up;
    const auto advance = [&](double delta)
    {
        const auto frame = host.advance(delta);
        require(world.state() != framework::runtime_world_state::faulted);
        return frame.completed_ticks;
    };
    const auto ui_click = [&]
    {
        host.dispatch({.type = press, .button = framework::mouse_button::left, .x = 20, .y = 20});
        pointer(release, entity_screen); // UI retains ownership outside its region.
    };

    pointer(press, entity_screen);
    require(advance(0) == 0 && actions.empty());
    require(advance(0) == 0 && actions.empty());
    pointer(release, entity_screen);
    require(advance(3.0 / 60) == 3 && actions.size() == 1);
    require(actions.back().entity == selectable && !held);
    pointer(press, ground_screen);
    pointer(release, ground_screen);
    require(advance(2.0 / 60) == 2 && actions.size() == 2);
    require(!actions.back().entity.valid() && math::length(actions.back().position - ground) < 0.05f);
    ui_click();
    advance(1.0 / 60);
    require(ui_presses == 1 && actions.size() == 2);

    pointer(press, entity_screen);
    advance(0);
    host.dispatch({.type = framework::event_type::focus_lost});
    pointer(release, entity_screen);
    pointer(press, entity_screen);
    host.dispatch({.type = framework::event_type::focus_gained});
    advance(2.0 / 60);
    require(actions.size() == 2 && !held);
    for (int index = 0; index < 2; ++index)
    {
        pointer(press, entity_screen);
        pointer(release, entity_screen);
    }
    advance(0);
    require(advance(4.0 / 60) == 4 && actions.size() == 4 && !held);
    host.pause();
    ui_click();
    require(ui_presses == 2 && advance(1) == 0 && actions.size() == 4);
    host.resume();
    advance(1.0 / 60);
    require(actions.size() == 4);
    pointer(press, entity_screen);
    advance(1.0 / 60);
    require(held && actions.size() == 5);
    host.dispatch({.type = framework::event_type::focus_lost});
    advance(1.0 / 60);
    require(!held && actions.size() == 5);
    host.shutdown();
    require(world.detach_entities());
    std::cout << "ARC offline pointer input verified: entity, ground, five world actions, two UI actions\n";
}
} // namespace offline_fixture
