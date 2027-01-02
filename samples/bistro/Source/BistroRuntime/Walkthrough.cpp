#include "Walkthrough.h"
#include "BistroData.h"
#include "BistroBenchmarkData.h"
#include "Camera.h"

#include <arc/input/input.h>
#include <arc/project/input_config.h>
#include <arc/project/runtime_physics_service.h>
#include <arc/project/runtime_benchmark_service.h>
#include <arc/scene/hierarchy.h>
#include <arc/scene/ui_canvas.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace Bistro
{
bool present_benchmark(arc::ecs::system_context& context);
namespace
{
using namespace arc;

struct walker
{
    input::input_system input;
    input::input_device_id keyboard, mouse;
    ecs::entity camera;
    render::font_atlas font;
    std::uint64_t input_epoch{};
    math::vector3f flight_previous{}, flight_position{}, last_walk_position{};
    math::vector3f movement_velocity{};
    float yaw{data::spawnYawRadians}, pitch{};
    float frame_seconds{};
    std::int32_t mouse_x{}, mouse_y{};
    bool mouse_known{}, paused{}, flying{}, help{true}, statistics{};
    std::string message;
    std::size_t route_waypoint{};
    std::uint64_t route_laps{}, route_reached{};
    float route_waypoint_seconds{};

    explicit walker(ecs::entity camera_entity) : camera(camera_entity)
    {
        keyboard = input.connect_device({.type = input::input_device_type::keyboard,
                                         .name = "Walkthrough keyboard",
                                         .capabilities = {.buttons = true}});
        mouse = input.connect_device({.type = input::input_device_type::mouse,
                                      .name = "Walkthrough pointer",
                                      .capabilities = {.buttons = true, .axes = true}});
        const auto config = project::parse_input_config(data::controls);
        if (!config.succeeded) throw std::runtime_error(config.error);
        const auto applied = project::apply_input_config(config.config, input);
        if (!applied.succeeded) throw std::runtime_error(applied.error);
        std::u32string glyphs;
        for (char32_t c = 32; c < 127; ++c)
            glyphs += c;
        auto atlas = render::rasterize_font(data::font_bytes(), glyphs, 18);
        if (!atlas) throw std::runtime_error(atlas.error);
        font = std::move(atlas.atlas);
    }

    void clear_input()
    {
        input.release_all();
        mouse_known = false;
        movement_velocity = {};
    }
};

struct walker_component
{
    std::shared_ptr<walker> state;
};

std::optional<input::key> routed_key(std::int32_t code)
{
    if (code >= 'A' && code <= 'Z') return static_cast<input::key>(static_cast<unsigned>(input::key::a) + code - 'A');
    // Both hosts normalize letters to uppercase. Lowercase ASCII overlaps
    // Win32 function-key codes (for example F3 is 114, also ASCII 'r').
    if (code >= 112 && code <= 123) return static_cast<input::key>(static_cast<unsigned>(input::key::f1) + code - 112);
    switch (code)
    {
        case 16:
        case 160:
        case 0x1010: // Editor's platform-neutral Shift code.
            return input::key::left_shift;
        case 161:
            return input::key::right_shift;
        case 27:
            return input::key::escape;
        case 32:
            return input::key::space;
        default:
            return std::nullopt;
    }
}

void sample_input(walker& state, const ecs::simulation_input_snapshot& snapshot)
{
    state.input.begin_frame();
    float dx{}, dy{};
    for (const auto& command : snapshot.commands)
    {
        if (command.kind == ecs::simulation_input_kind::focus && command.value <= 0)
        {
            state.clear_input();
            state.paused = true;
            dx = dy = 0;
        }
        else if (command.kind == ecs::simulation_input_kind::focus && command.value > 0)
        {
            state.clear_input();
            state.paused = false;
        }
        else if (command.kind == ecs::simulation_input_kind::pointer_cancel)
            state.mouse_known = false;
        else if (command.kind == ecs::simulation_input_kind::key)
        {
            if (const auto key = routed_key(command.code))
                state.input.submit_button(state.keyboard, input::make_key_control(*key),
                                          command.action != ecs::simulation_input_action::released);
        }
        else if (command.kind == ecs::simulation_input_kind::mouse_delta)
        {
            if (!state.paused)
            {
                dx += static_cast<float>(command.x);
                dy += static_cast<float>(command.y);
            }
            state.mouse_known = false;
        }
        else if (command.kind == ecs::simulation_input_kind::mouse_position)
        {
            if (state.mouse_known && !state.paused)
            {
                dx += static_cast<float>(command.x - state.mouse_x);
                dy += static_cast<float>(command.y - state.mouse_y);
            }
            state.mouse_x = command.x;
            state.mouse_y = command.y;
            state.mouse_known = true;
        }
    }
    state.input.submit_axis(state.mouse, input::make_mouse_axis_control(input::mouse_axis::delta_x), dx);
    state.input.submit_axis(state.mouse, input::make_mouse_axis_control(input::mouse_axis::delta_y), dy);
}

project::runtime_physics_service& physics(ecs::system_context& context)
{
    auto* service =
        context.service<project::runtime_physics_service>(scene::physics_transform_authority_service::service_id);
    if (!service) throw std::runtime_error("Bistro walkthrough requires the ARC physics service");
    return *service;
}

walker& get_walker(ecs::system_context& context, ecs::entity entity)
{
    auto& world = context.owner();
    if (auto* existing = world.try_get<walker_component>(entity)) return *existing->state;
    ecs::entity camera;
    for (auto candidate : world.view<scene::camera_component, scene::name_component>().entities())
        if (std::as_const(world).get<scene::name_component>(candidate).value == "Bistro Camera")
        {
            camera = candidate;
            break;
        }
    if (!camera.valid()) throw std::runtime_error("Bistro Camera is missing");
    // Runtime components are attached at the schedule boundary. Even systems
    // with exclusive access must not change archetypes during execution.
    if (!world.has<scene::ui_canvas_component>(camera)) context.commands().add<scene::ui_canvas_component>(camera, {});
    auto state = std::make_shared<walker>(camera);
    context.commands().add<walker_component>(entity, walker_component{state});
    return *state;
}

bool reset(walker& state, project::runtime_physics_service& service, framework::runtime_entity entity)
{
    if (!service.teleport(entity, data::spawn))
    {
        state.message = "Spawn is obstructed; move away or restart Play.";
        return false;
    }
    state.flying = false;
    state.last_walk_position = data::spawn;
    state.yaw = data::spawnYawRadians;
    state.pitch = 0;
    state.clear_input();
    (void)service.suspend(entity, state.paused);
    state.message.clear();
    return true;
}

void route_input(walker& state, const physics::character_state& character,
                 project::runtime_benchmark_service& benchmark, float delta)
{
    // This project-owned driver feeds the same semantic input/controller path
    // as ordinary play. It never teleports the player or bypasses collision.
    state.input.release_all();
    state.paused = false;
    auto& metrics = benchmark.project_metrics;
    metrics["traversalLaps"] = static_cast<double>(state.route_laps);
    metrics["waypointsReached"] = static_cast<double>(state.route_reached);
    metrics["currentWaypoint"] = static_cast<double>(state.route_waypoint);
    metrics["playerX"] = character.position[0];
    metrics["playerY"] = character.position[1];
    metrics["playerZ"] = character.position[2];
    metrics["grounded"] = character.grounded ? 1.0 : 0.0;
    if (character.position[1] < data::recoveryHeight)
        throw std::runtime_error("Bistro walking benchmark fell out of collision");
    if (benchmark.elapsed_seconds <= 0) return;
    state.route_waypoint_seconds += delta;
    if (state.route_waypoint_seconds > 30.0f)
        throw std::runtime_error("Bistro walking benchmark stalled at waypoint " +
                                 std::to_string(state.route_waypoint));
    math::vector3f offset = data::walkthrough_route[state.route_waypoint] - character.position;
    if (std::hypot(offset[0], offset[2]) < 0.2f && std::abs(offset[1]) < 0.15f && character.grounded)
    {
        ++state.route_reached;
        state.route_waypoint_seconds = 0;
        if (++state.route_waypoint == std::size(data::walkthrough_route))
        {
            state.route_waypoint = 0;
            ++state.route_laps;
        }
        offset = data::walkthrough_route[state.route_waypoint] - character.position;
    }
    const auto desired_yaw = std::atan2(-offset[0], -offset[2]);
    const auto turn = std::remainder(desired_yaw - state.yaw, 2.0f * math::pi<float>);
    const auto look = -std::clamp(turn, -2.5f * delta, 2.5f * delta) / data::mouseRadiansPerPixel;
    state.input.submit_axis(state.mouse, input::make_mouse_axis_control(input::mouse_axis::delta_x), look);
    state.input.submit_axis(state.mouse, input::make_mouse_axis_control(input::mouse_axis::delta_y),
                            state.pitch / data::mouseRadiansPerPixel);
    state.input.submit_button(state.keyboard, input::make_key_control(input::key::w), std::abs(turn) < 0.15f);
}
} // namespace

void step_walkthrough(arc::ecs::system_context& context)
{
    using namespace arc;
    auto* benchmark = context.service<project::runtime_benchmark_service>(project::runtime_benchmark_service_id);
    if (benchmark && !benchmark->completed && benchmark->options.bookmark != "walk-route") return;
    auto& service = physics(context);
    auto& world = context.owner();
    // Only the sample's authored player participates; other engine characters
    // remain owned by their own project systems.
    for (auto entity : world.view<scene::character_controller_component, scene::name_component>().entities())
    {
        if (std::as_const(world).get<scene::name_component>(entity).value != "Bistro Player") continue;
        auto& state = get_walker(context, entity);
        const framework::runtime_entity owner{{context.world_id()}, entity};
        const auto epoch = service.input_epoch(owner.world);
        if (state.input_epoch != epoch)
        {
            state.clear_input();
            state.input_epoch = epoch;
        }
        const bool was_paused = state.paused;
        sample_input(state, context.input());
        const auto character = service.character(owner);
        if (!character) throw std::runtime_error("Bistro Player has no live capsule");
        if (benchmark && !benchmark->completed)
            route_input(state, *character, *benchmark, context.fixed_delta_seconds());
        const auto& player = state.input.player(0);
        if (player.pressed("Help")) state.help = !state.help;
        if (player.pressed("Statistics")) state.statistics = !state.statistics;
        if (player.pressed("Pause"))
        {
            state.paused = !state.paused;
            state.clear_input();
        }
        // Focus events already clear older input while sampling. Keep commands
        // arriving after focus regain in the same snapshot (for example R).
        if (state.paused != was_paused) (void)service.suspend(owner, state.paused || state.flying);
        if (player.pressed("Reset") || (!state.flying && character->position[1] < data::recoveryHeight))
        {
            (void)reset(state, service, owner);
            continue;
        }
        if (state.paused) continue;
        const auto look = player.axis2d("Look");
        state.yaw -= look[0] * data::mouseRadiansPerPixel;
        state.pitch = std::clamp(state.pitch - look[1] * data::mouseRadiansPerPixel, -1.5f, 1.5f);
        if (player.pressed("FreeFlight"))
        {
            if (!state.flying)
            {
                state.last_walk_position = character->position;
                state.flight_position = state.flight_previous = character->position;
                state.flying = service.suspend(owner, true);
            }
            else if (service.teleport(owner, state.flight_position) ||
                     service.teleport(owner, state.last_walk_position))
            {
                state.flying = false;
                (void)service.suspend(owner, false);
            }
            else
            {
                state.message = "Cannot return to collision safely. R resets to spawn.";
            }
            state.clear_input();
        }
        const auto movement = player.axis2d("Move");
        const float length = std::max(1.0f, std::sqrt(movement[0] * movement[0] + movement[1] * movement[1]));
        const float speed = player.down("Sprint") ? data::sprintSpeed : data::walkSpeed;
        const float forward = movement[1] * speed / length, right = movement[0] * speed / length;
        math::vector3f velocity{std::cos(state.yaw) * right - std::sin(state.yaw) * forward, 0.0f,
                                -std::sin(state.yaw) * right - std::cos(state.yaw) * forward};
        if (state.flying)
        {
            velocity[1] = std::sin(state.pitch) * forward;
            velocity[0] = std::cos(state.yaw) * right - std::sin(state.yaw) * std::cos(state.pitch) * forward;
            velocity[2] = -std::sin(state.yaw) * right - std::cos(state.yaw) * std::cos(state.pitch) * forward;
        }
        const auto change = velocity - state.movement_velocity;
        const float change_length = std::sqrt(change[0] * change[0] + change[1] * change[1] + change[2] * change[2]);
        const float acceleration = (forward == 0 && right == 0) ? data::braking : data::acceleration;
        if (change_length > 0)
            state.movement_velocity =
                state.movement_velocity +
                change * std::min(1.0f, acceleration * context.fixed_delta_seconds() / change_length);
        if (state.flying)
        {
            state.flight_previous = state.flight_position;
            state.flight_position = state.flight_position + state.movement_velocity * context.fixed_delta_seconds();
        }
        else if (!service.input(owner,
                                {.horizontal_velocity = state.movement_velocity, .jump = player.pressed("Jump")}))
            throw std::runtime_error("Bistro Player input was rejected");
    }
}

void present_walkthrough(arc::ecs::system_context& context)
{
    using namespace arc;
    if (present_benchmark(context)) return;
    auto& service = physics(context);
    auto& world = context.owner();
    for (auto entity : world.view<walker_component>().entities())
    {
        auto& state = *world.get<walker_component>(entity).state;
        if (!world.alive(state.camera)) continue;
        const auto character = service.character({{context.world_id()}, entity});
        if (!character) continue;
        const float alpha = std::clamp(context.interpolation_alpha(), 0.0f, 1.0f);
        const auto previous = state.flying ? state.flight_previous : character->previous_position;
        const auto current = state.flying ? state.flight_position : character->position;
        auto& camera = world.get<scene::transform_component>(state.camera);
        camera.set_position(previous * (1.0f - alpha) + current * alpha + math::vector3f{0, data::eyeHeight, 0});
        camera.set_rotation(camera_rotation(state.yaw, state.pitch));
        if (auto* benchmark =
                context.service<project::runtime_benchmark_service>(project::runtime_benchmark_service_id);
            benchmark && benchmark->options.bookmark == "walk-route")
            benchmark->view_selected = true;
        scene::mark_transform_subtree_dirty(world, state.camera);
        auto& draws = world.get<scene::ui_canvas_component>(state.camera).draws;
        draws.clear();
        std::string text = state.paused   ? "PAUSED - Escape to resume\n"
                           : state.flying ? "FREE FLIGHT - F3 to walk\n"
                                          : "BISTRO\n";
        if (state.help)
            text += "WASD move / Mouse look / Shift sprint / Space jump\nClick to capture (right-click in "
                    "editor)\nEscape pause / F1 help / F2 stats / F3 flight "
                    "/ R reset\n";
        const float dt = context.frame_delta_seconds();
        if (dt > 0) state.frame_seconds = state.frame_seconds > 0 ? state.frame_seconds * 0.9f + dt * 0.1f : dt;
        if (state.statistics && state.frame_seconds > 0)
            text += "Frame " + std::to_string(static_cast<int>(state.frame_seconds * 1000)) + " ms / " +
                    std::to_string(static_cast<int>(1 / state.frame_seconds)) + " FPS (presentation)\n";
        text += state.message;
        const auto lines = static_cast<float>(std::count(text.begin(), text.end(), '\n') + 1);
        draws.quad({12, 12, 620, 12 + 22 * lines}, {0.02f, 0.025f, 0.03f, 0.82f});
        state.font.draw(draws, std::u32string(text.begin(), text.end()), {22, 34});
    }
}

bool install_walkthrough(arc::framework::runtime_world& world)
{
    using namespace arc;
    return world.systems().add({.name = "bistro.walk",
                                .phase = ecs::system_phase::movement,
                                .affinity = jobs::job_affinity::main_thread,
                                .exclusive_world_access = true,
                                .execute = step_walkthrough}) &&
           world.systems().add({.name = "bistro.camera",
                                .phase = ecs::system_phase::presentation_extraction,
                                .affinity = jobs::job_affinity::main_thread,
                                .exclusive_world_access = true,
                                .execute = present_walkthrough});
}
} // namespace Bistro
