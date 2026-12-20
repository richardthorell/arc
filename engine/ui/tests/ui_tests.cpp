#include <arc/ui/ui.h>
#include <arc/framework/runtime.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <limits>

using namespace arc;

TEST_CASE("Lost pointer capture cancels queued mouse input without losing keyboard focus", "[ui][framework]")
{
    framework::application app;
    framework::runtime host(app);
    auto& world = host.worlds().create({.name = "Capture", .install_placeholder_systems = false});
    unsigned mouse_presses{}, cancellations{}, key_presses{};
    REQUIRE(world.systems().add({.name = "input",
                                 .phase = ecs::system_phase::gameplay_commands,
                                 .execute = [&](ecs::system_context& context)
                                 {
                                     for (const auto& command : context.input().commands)
                                     {
                                         if (command.kind == ecs::simulation_input_kind::pointer_cancel)
                                             ++cancellations;
                                         if (command.action != ecs::simulation_input_action::pressed) continue;
                                         if (command.kind == ecs::simulation_input_kind::mouse_button) ++mouse_presses;
                                         if (command.kind == ecs::simulation_input_kind::key) ++key_presses;
                                     }
                                 }}));
    const auto token = host.push_input_interceptor(
        [](const framework::event& event) { return event.type == framework::event_type::pointer_capture_lost; });
    REQUIRE(token.valid());
    host.start();
    host.dispatch({.type = framework::event_type::mouse_button_down, .button = framework::mouse_button::left});
    CHECK(host.advance(0).completed_ticks == 0);
    host.dispatch({.type = framework::event_type::pointer_capture_lost});
    host.dispatch({.type = framework::event_type::mouse_button_up, .button = framework::mouse_button::left});
    host.dispatch({.type = framework::event_type::key_down, .key_code = 65});
    (void)host.advance(3.0 / 60);
    CHECK(mouse_presses == 0);
    CHECK(cancellations == 1);
    CHECK(key_presses == 1);
    host.dispatch({.type = framework::event_type::mouse_button_down, .button = framework::mouse_button::left});
    (void)host.advance(1.0 / 60);
    CHECK(mouse_presses == 1);
    CHECK(cancellations == 1);
    host.shutdown();
}

TEST_CASE("UI anchors share physical hit coordinates across DPI and resize", "[ui]")
{
    const ui::anchors bottom_right{{1, 1}, {1, 1}, {-110, -60, 100, 50}};
    const auto a = ui::layout({80, 40, 800, 600}, bottom_right, 2);
    CHECK(a.x == 660);
    CHECK(a.y == 520);
    CHECK(a.width == 200);
    CHECK(a.height == 100);
    CHECK(ui::contains(a, {660, 520}));
    CHECK_FALSE(ui::contains(a, {860, 520}));
    CHECK(ui::layout({80, 40, 960, 540}, bottom_right).x == 930);
    const auto stretched = ui::layout({0, 0, 100, 100}, {{0, 0}, {1, 1}, {5, 5, -10, -10}});
    CHECK(stretched.width == 90);
    CHECK(ui::layout({0, 0, 100, 100}, bottom_right, 0).width == 0);
    CHECK(ui::layout({0, 0, 100, 100}, {{0, 0}, {0, 0}, {0, 0, -1, 2}}).width == 0);
    CHECK_FALSE(ui::contains(a, {std::numeric_limits<float>::quiet_NaN(), 520}));
}

TEST_CASE("UI capture respects painter order clipping and press ownership", "[ui]")
{
    ui::context ui;
    std::array widgets{ui::widget{{1}, {0, 0, 100, 100}},
                       ui::widget{{2}, ui::intersect({50, 0, 100, 100}, {0, 0, 100, 80})}};
    REQUIRE(ui.set_widgets(widgets));
    CHECK(ui.process({ui::input_kind::pointer_press, {75, 20}}).consumed);
    CHECK(ui.captured() == ui::widget_id{2});
    CHECK(ui.process({ui::input_kind::pointer_move, {200, 20}}).consumed);
    CHECK_FALSE(ui.process({ui::input_kind::pointer_release, {200, 20}}).activated.valid());
    CHECK_FALSE(ui.process({ui::input_kind::pointer_press, {150, 20}}).consumed);
    CHECK_FALSE(ui.process({ui::input_kind::pointer_release, {75, 20}}).activated.valid());
    (void)ui.process({ui::input_kind::pointer_press, {75, 85}});
    CHECK(ui.process({ui::input_kind::pointer_release, {75, 85}}).activated == ui::widget_id{1});
    (void)ui.process({ui::input_kind::pointer_press, {75, 20}});
    (void)ui.process({ui::input_kind::pointer_press, {10, 20}, true});
    CHECK(ui.process({ui::input_kind::pointer_release, {75, 20}}).activated == ui::widget_id{2});
    CHECK_FALSE(ui.process({ui::input_kind::pointer_release, {75, 20}}).activated.valid());
}

TEST_CASE("UI layout replacement cancels removed disabled and hidden targets", "[ui]")
{
    ui::context ui;
    std::array widgets{ui::widget{{1}, {0, 0, 100, 100}}};
    REQUIRE(ui.set_widgets(widgets));
    (void)ui.process({ui::input_kind::pointer_press, {5, 5}});
    widgets[0].enabled = false;
    REQUIRE(ui.set_widgets(widgets));
    CHECK_FALSE(ui.captured().valid());
    const auto release = ui.process({ui::input_kind::pointer_release, {5, 5}});
    CHECK(release.consumed);
    CHECK_FALSE(release.activated.valid());
    CHECK(ui.process({ui::input_kind::pointer_press, {5, 5}}).consumed);
    CHECK_FALSE(ui.focus({1}));
    ui.cancel();
    widgets[0].enabled = true;
    REQUIRE(ui.set_widgets(widgets));
    REQUIRE(ui.focus({1}));
    (void)ui.process({ui::input_kind::activate_press});
    REQUIRE(ui.set_widgets({}));
    CHECK_FALSE(ui.process({ui::input_kind::activate_release}).activated.valid());
    widgets[0].bounds.width = 0;
    REQUIRE(ui.set_widgets(widgets));
    CHECK_FALSE(ui.process({ui::input_kind::focus_next}).consumed);
    widgets[0].id = {};
    CHECK_FALSE(ui.set_widgets(widgets));
    const std::array duplicate{ui::widget{{3}, {0, 0, 1, 1}}, ui::widget{{3}, {1, 0, 1, 1}}};
    CHECK_FALSE(ui.set_widgets(duplicate));
}

TEST_CASE("UI focus navigation activation and cancellation work in a paused runtime", "[ui]")
{
    ui::context ui;
    const std::array widgets{ui::widget{{1}, {0, 0, 100, 100}}, ui::widget{{2}, {100, 0, 100, 100}, false},
                             ui::widget{{3}, {200, 0, 100, 100}}};
    REQUIRE(ui.set_widgets(widgets, true));
    CHECK(ui.process({ui::input_kind::focus_previous}).consumed);
    CHECK(ui.focused() == ui::widget_id{3});
    (void)ui.process({ui::input_kind::focus_next});
    CHECK(ui.focused() == ui::widget_id{1});
    (void)ui.process({ui::input_kind::activate_press});
    (void)ui.process({ui::input_kind::activate_press, {}, true});
    CHECK(ui.process({ui::input_kind::activate_release}).activated == ui::widget_id{1});
    CHECK_FALSE(ui.process({ui::input_kind::activate_release}).activated.valid());
    (void)ui.process({ui::input_kind::activate_press});
    (void)ui.process({ui::input_kind::focus_next});
    CHECK_FALSE(ui.process({ui::input_kind::activate_release}).activated.valid());
    (void)ui.process({ui::input_kind::pointer_press, {5, 5}});
    (void)ui.process({ui::input_kind::cancel});
    CHECK_FALSE(ui.process({ui::input_kind::pointer_release, {5, 5}}).activated.valid());

    framework::application app;
    framework::runtime host(app);
    auto& world = host.worlds().create({.name = "UI", .install_placeholder_systems = false});
    unsigned actions{}, ticks{}, world_clicks{};
    REQUIRE(world.systems().add({.name = "gameplay",
                                 .phase = ecs::system_phase::gameplay_commands,
                                 .execute = [&](ecs::system_context& context)
                                 {
                                     ++ticks;
                                     for (const auto& command : context.input().commands)
                                         if (command.kind == ecs::simulation_input_kind::mouse_button) ++world_clicks;
                                 }}));
    const auto token = host.push_input_interceptor(
        [&](const framework::event& event)
        {
            if (event.type == framework::event_type::focus_lost)
            {
                ui.cancel();
                return false;
            }
            if (event.type != framework::event_type::mouse_button_down &&
                event.type != framework::event_type::mouse_button_up)
                return false;
            const auto result =
                ui.process({event.type == framework::event_type::mouse_button_down ? ui::input_kind::pointer_press
                                                                                   : ui::input_kind::pointer_release,
                            {static_cast<float>(event.x), static_cast<float>(event.y)},
                            event.repeat});
            if (result.activated.valid()) ++actions;
            return result.consumed;
        });
    REQUIRE(token.valid());
    host.start();
    CHECK(host.surface_size().width == host.config().initial_width);
    host.dispatch({.type = framework::event_type::resized, .width = 960, .height = 540});
    CHECK(host.surface_size().width == 960);
    CHECK(host.surface_size().height == 540);
    host.pause();
    host.dispatch(
        {.type = framework::event_type::mouse_button_down, .button = framework::mouse_button::left, .x = 5, .y = 5});
    CHECK(host.advance(1).completed_ticks == 0);
    host.dispatch(
        {.type = framework::event_type::mouse_button_up, .button = framework::mouse_button::left, .x = 5, .y = 5});
    CHECK(actions == 1);
    CHECK(ticks == 0);
    host.resume();
    (void)host.advance(3.0 / 60);
    CHECK(world_clicks == 0);
    CHECK(actions == 1);
    REQUIRE(host.remove_input_interceptor(token));
    host.shutdown();
}
