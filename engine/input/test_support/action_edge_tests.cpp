#include <arc/input/gamepad.h>
#include <arc/input/input.h>

#include <cstdio>
#include <cstdlib>

namespace
{
void require(bool condition, const char* message)
{
    if (condition) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

arc::input::input_binding key_binding(arc::input::key key)
{
    return {.device = arc::input::input_device_type::keyboard, .control = arc::input::make_key_control(key)};
}
} // namespace

int main()
{
    using namespace arc::input;
    input_system input;
    const auto keyboard = input.connect_device({.type = input_device_type::keyboard});
    const auto gamepad = input.connect_device({.type = input_device_type::gamepad});
    input.assign_device(0, gamepad);
    auto& player = input.player(0);
    player.bind_action("gameplay", "reset", key_binding(key::r));
    player.bind_action("gameplay", "reset", key_binding(key::enter));
    auto save = key_binding(key::s);
    save.modifiers.push_back(key_binding(key::left_control));
    player.bind_action("gameplay", "save", save);
    player.bind_action(
        "gameplay", "trigger",
        {.device = input_device_type::gamepad, .control = make_gamepad_axis_control(gamepad_axis::left_x)});
    const auto button = [&](key value, bool down) { input.submit_button(keyboard, make_key_control(value), down); };

    input.begin_frame();
    button(key::r, true);
    button(key::r, false);
    require(player.pressed("reset"), "A complete tap between samples must retain its press");
    require(player.released("reset") && !player.down("reset"), "A complete tap must retain its release");
    require(player.pressed("reset"), "Querying an edge must not consume it");
    input.begin_frame();
    require(!player.pressed("reset") && !player.released("reset"), "Edges expire at the next frame");

    button(key::r, true);
    input.begin_frame();
    button(key::r, true);
    require(!player.pressed("reset"), "Key repeat must not generate another press");
    button(key::enter, true);
    button(key::r, false);
    require(player.down("reset") && !player.released("reset"), "Alternative binding keeps the action held");
    button(key::enter, false);
    button(key::r, true);
    require(player.pressed("reset") && player.released("reset") && player.down("reset"),
            "Release then repress must retain both edges, even when the frame starts and ends held");
    input.release_all();
    input.begin_frame();

    button(key::left_control, true);
    button(key::left_control, false);
    button(key::s, true);
    button(key::s, false);
    require(!player.pressed("save"), "Nonoverlapping keys must not form a phantom chord");
    button(key::left_control, true);
    button(key::s, true);
    button(key::left_control, false);
    button(key::s, false);
    require(player.pressed("save") && player.released("save"), "A complete chord between samples retains both edges");

    input.submit_axis(gamepad, make_gamepad_axis_control(gamepad_axis::left_x), 0.75f);
    input.submit_axis(gamepad, make_gamepad_axis_control(gamepad_axis::left_x), 0.0f);
    require(player.pressed("trigger") && player.released("trigger"), "Analog threshold pulses retain both edges");

    input.begin_frame();
    button(key::r, true);
    input.disconnect_device(keyboard);
    require(player.pressed("reset") && player.released("reset") && !player.down("reset"),
            "Disconnect after a press retains the release");
    input.begin_frame();
    require(!player.pressed("reset") && !player.released("reset"), "Disconnected edges expire");

    input.connect_device({.id = keyboard, .type = input_device_type::keyboard});
    player.add_context("menu", 100);
    player.bind_action("menu", "reset", key_binding(key::space));
    button(key::r, true);
    button(key::r, false);
    require(!player.pressed("reset"), "An overridden context must not leak edges");
    button(key::space, true);
    button(key::space, false);
    require(player.pressed("reset"), "The active context retains quick taps");
    player.set_context_enabled("menu", false);
    require(!player.pressed("reset"), "A newly enabled context must not replay suppressed taps");
    button(key::r, true);
    input.release_all();
    require(!player.pressed("reset") && !player.down("reset"), "Focus loss cancels a pending press immediately");
    input.begin_frame();
    require(!player.down("reset") && !player.pressed("reset") && !player.released("reset"),
            "Focus-loss release followed by a new frame clears pending actions");
    return 0;
}
