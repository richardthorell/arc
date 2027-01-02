#include <arc/framework/framework.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace arc::framework;
using commands = std::vector<simulation_input_command>;

struct input_application : application
{
    void on_event(const event& value) override
    {
        events.push_back(value);
    }
    std::vector<event> events;
};

struct input_fixture
{
    input_application app;
    runtime host{app};
    std::vector<commands> fixed;
    std::vector<commands> presented;

    input_fixture()
    {
        auto& world = host.worlds().create({.name = "Input fixture", .install_placeholder_systems = false});
        REQUIRE(world.systems().add({.name = "Fixed input",
                                     .phase = arc::ecs::system_phase::input,
                                     .execute = [this](arc::ecs::system_context& context) {
                                         fixed.emplace_back(context.input().commands.begin(),
                                                            context.input().commands.end());
                                     }}));
        REQUIRE(world.systems().add({.name = "Frame input",
                                     .phase = arc::ecs::system_phase::presentation_extraction,
                                     .execute = [this](arc::ecs::system_context& context) {
                                         presented.emplace_back(context.input().commands.begin(),
                                                                context.input().commands.end());
                                     }}));
        host.start();
    }
    ~input_fixture()
    {
        host.shutdown();
    }
    void press(int x = 100)
    {
        host.dispatch({.type = event_type::mouse_button_down, .button = mouse_button::left, .x = x, .y = 40});
    }
    void release(int x = 100)
    {
        host.dispatch({.type = event_type::mouse_button_up, .button = mouse_button::left, .x = x, .y = 40});
    }
};
} // namespace

TEST_CASE("routed input survives zero ticks and is not replayed by catch-up or presentation", "[input-routing]")
{
    input_fixture f;
    f.press();
    REQUIRE(f.host.advance(0).completed_ticks == 0);
    REQUIRE(f.fixed.empty());
    REQUIRE(f.presented.back().size() == 1);
    f.release();
    f.press();
    f.release();
    REQUIRE(f.host.advance(0).completed_ticks == 0);
    REQUIRE(f.presented.back().size() == 3);
    REQUIRE(f.host.advance(3.0 / 60).completed_ticks == 3);
    REQUIRE(f.fixed.size() == 3);
    REQUIRE(f.fixed[0].size() == 4);
    CHECK(f.fixed[0][0].action == simulation_input_action::pressed);
    CHECK(f.fixed[0][1].action == simulation_input_action::released);
    CHECK(f.fixed[0][2].action == simulation_input_action::pressed);
    CHECK(f.fixed[0][3].action == simulation_input_action::released);
    CHECK(f.fixed[1].empty());
    CHECK(f.fixed[2].empty());
    CHECK(f.presented.back().empty());
}

TEST_CASE("relative mouse input is sampled once and cleared on focus loss", "[input-routing]")
{
    input_fixture f;
    f.host.dispatch({.type = event_type::mouse_relative, .x = 14, .y = -8});
    f.host.dispatch({.type = event_type::mouse_relative, .x = -3, .y = 2});
    f.host.advance(0);
    f.host.advance(2.0 / 60);
    REQUIRE(f.fixed.size() == 2);
    REQUIRE(f.fixed[0].size() == 2);
    CHECK(f.fixed[0][0].kind == simulation_input_kind::mouse_delta);
    CHECK(f.fixed[0][0].x == 14);
    CHECK(f.fixed[0][0].y == -8);
    CHECK(f.fixed[0][1].x == -3);
    CHECK(f.fixed[1].empty());
    f.host.dispatch({.type = event_type::mouse_relative, .x = 200});
    f.host.dispatch({.type = event_type::focus_lost});
    f.host.dispatch({.type = event_type::mouse_relative, .x = 500});
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 1);
    CHECK(f.fixed.back()[0].kind == simulation_input_kind::focus);
    f.host.dispatch({.type = event_type::focus_gained});
    const auto interceptor =
        f.host.push_input_interceptor([](const event& e) { return e.type == event_type::mouse_relative; });
    f.host.dispatch({.type = event_type::mouse_relative, .x = 700});
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 1);
    CHECK(f.fixed.back()[0].kind == simulation_input_kind::focus);
    CHECK(f.host.remove_input_interceptor(interceptor));
}

TEST_CASE("UI consumption keeps press ownership through release and replacement", "[input-routing]")
{
    input_fixture f;
    const auto original = f.host.push_input_interceptor([](const event& e) { return e.x < 50; });
    REQUIRE(original.valid());
    f.press(20);
    f.release(100); // Release outside the UI must not leak into the world.
    f.press(100);
    f.release(20); // Release over UI must still release the world's button.
    f.press(20);
    const auto replacement = f.host.push_input_interceptor([](const event&) { return false; });
    CHECK(f.host.remove_input_interceptor(original));
    CHECK_FALSE(f.host.remove_input_interceptor(original));
    f.release(100);
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 2);
    CHECK(f.fixed.back()[0].action == simulation_input_action::pressed);
    CHECK(f.fixed.back()[1].action == simulation_input_action::released);
    REQUIRE(f.app.events.size() == 2);
    CHECK(f.host.remove_input_interceptor(replacement));
}

TEST_CASE("focus loss cancels pending and sampled actions and releases held state", "[input-routing]")
{
    input_fixture f;
    f.press();
    f.host.advance(0); // This press is already in the fixed backlog.
    f.release();
    f.press(); // This press is still pending.
    f.host.dispatch({.type = event_type::focus_lost});
    f.release();
    f.press(); // Unfocused controls cannot enter either route.
    f.host.dispatch({.type = event_type::focus_gained});
    f.host.dispatch({.type = event_type::key_down, .key_code = 87, .repeat = true});
    f.release(); // No owned press remains after focus loss.
    f.host.advance(2.0 / 60);
    REQUIRE(f.fixed[0].size() == 2);
    CHECK(f.fixed[0][0].kind == simulation_input_kind::focus);
    CHECK(f.fixed[0][0].value == 0);
    CHECK(f.fixed[0][1].value == 1);
    CHECK(f.fixed[1].empty());
    f.press();
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 1);
    CHECK(f.fixed.back()[0].action == simulation_input_action::pressed);
}

TEST_CASE("OS repeats are not simulation presses and lifecycle events cannot be consumed", "[input-routing]")
{
    input_fixture f;
    f.host.dispatch({.type = event_type::key_down, .key_code = 87});
    f.host.dispatch({.type = event_type::key_down, .key_code = 87, .repeat = true});
    f.host.dispatch({.type = event_type::key_down, .key_code = 87});
    f.host.dispatch({.type = event_type::key_up, .key_code = 87});
    f.host.dispatch({.type = event_type::key_up, .key_code = 87});
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 2);
    REQUIRE(f.host.push_input_interceptor([](const event&) { return true; }).valid());
    f.host.dispatch({.type = event_type::resized, .width = 800, .height = 600});
    CHECK(f.app.events.back().type == event_type::resized);
    f.host.dispatch({.type = event_type::focus_lost});
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 1);
    CHECK(f.fixed.back()[0].kind == simulation_input_kind::focus);
    f.host.dispatch({.type = event_type::close_requested});
    CHECK_FALSE(f.host.running());
}

TEST_CASE("paused UI routes immediately and stepping consumes world input once", "[input-routing]")
{
    input_fixture f;
    int ui_presses{};
    REQUIRE(f.host
                .push_input_interceptor(
                    [&](const event& e)
                    {
                        if (e.x >= 50) return false;
                        if (e.type == event_type::mouse_button_down) ++ui_presses;
                        return true;
                    })
                .valid());
    f.host.pause();
    f.press(20);
    f.release(20);
    CHECK(ui_presses == 1);
    f.press();
    REQUIRE(f.host.advance(1).completed_ticks == 0);
    REQUIRE(f.host.step(3));
    REQUIRE(f.host.advance(0).completed_ticks == 3);
    REQUIRE(f.fixed.size() == 3);
    CHECK(f.fixed[0].size() == 1);
    CHECK(f.fixed[1].empty());
    CHECK(f.fixed[2].empty());
}

TEST_CASE("interceptor callbacks cannot replace themselves or reenter dispatch", "[input-routing]")
{
    input_fixture f;
    input_interceptor_token token;
    token = f.host.push_input_interceptor(
        [&](const event&)
        {
            CHECK_FALSE(f.host.remove_input_interceptor(token));
            CHECK_FALSE(f.host.push_input_interceptor([](const event&) { return false; }).valid());
            CHECK_THROWS_AS(f.host.dispatch({}), std::logic_error);
            CHECK_THROWS_AS(f.host.advance(0), std::logic_error);
            CHECK_THROWS_AS(f.host.shutdown(), std::logic_error);
            return false;
        });
    f.press();
    CHECK(f.host.remove_input_interceptor(token));
    const auto throwing =
        f.host.push_input_interceptor([](const event&) -> bool { throw std::runtime_error("UI failure"); });
    REQUIRE_THROWS_AS(f.release(), std::runtime_error);
    REQUIRE(f.host.remove_input_interceptor(throwing));
    f.release();
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 2);
}

TEST_CASE("shutdown drops queued actions and callbacks before another start", "[input-routing]")
{
    input_fixture f;
    int calls{};
    const auto token = f.host.push_input_interceptor(
        [&](const event&)
        {
            ++calls;
            return false;
        });
    f.press();
    f.host.advance(0);
    f.release();
    f.host.shutdown();
    CHECK_FALSE(f.host.remove_input_interceptor(token));
    f.host.start();
    f.host.advance(1.0 / 60);
    CHECK(f.fixed.back().empty());
    f.press();
    CHECK(calls == 2);
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 1);
}

TEST_CASE("all worlds and fixed phases see the same edges on the first catch-up tick", "[input-routing]")
{
    input_application app;
    runtime host(app);
    std::array<std::vector<std::size_t>, 4> counts;
    for (int world_index = 0; world_index < 2; ++world_index)
    {
        auto& world = host.worlds().create({.install_placeholder_systems = false});
        for (int phase_index = 0; phase_index < 2; ++phase_index)
        {
            const int index = world_index * 2 + phase_index;
            REQUIRE(world.systems().add(
                {.name = "Input observer " + std::to_string(index),
                 .phase = phase_index == 0 ? arc::ecs::system_phase::input : arc::ecs::system_phase::movement,
                 .execute = [&, index](arc::ecs::system_context& context)
                 { counts[index].push_back(context.input().commands.size()); }}));
        }
    }
    host.dispatch({.type = event_type::key_down, .key_code = 87});
    host.dispatch({.type = event_type::key_up, .key_code = 87});
    REQUIRE(host.advance(3.0 / 60).completed_ticks == 3);
    for (const auto& count : counts)
        CHECK(count == std::vector<std::size_t>{2, 0, 0});
    host.shutdown();
}

TEST_CASE("removing an uncommitted UI scope restores the previous input route", "[input-routing]")
{
    input_fixture f;
    int original_calls{}, candidate_calls{};
    const auto original = f.host.push_input_interceptor(
        [&](const event&)
        {
            ++original_calls;
            return true;
        });
    const auto candidate = f.host.push_input_interceptor(
        [&](const event&)
        {
            ++candidate_calls;
            return false;
        });
    f.press();
    f.release();
    REQUIRE(candidate_calls == 2);
    REQUIRE(original_calls == 0);
    REQUIRE(f.host.remove_input_interceptor(candidate));
    f.press();
    f.release();
    REQUIRE(original_calls == 2);
    REQUIRE(f.host.remove_input_interceptor(original));
    f.host.advance(1.0 / 60);
    REQUIRE(f.fixed.back().size() == 2);
}

TEST_CASE("an unstarted runtime releases world input scopes before callback storage", "[input-routing]")
{
    input_application app;
    bool removed{}, alive_during_cleanup{};
    std::weak_ptr<int> lifetime;
    {
        runtime host(app);
        auto state = std::make_shared<int>(0);
        lifetime = state;
        const auto token = host.push_input_interceptor([state](const event&) { return *state != 0; });
        state.reset();
        auto& world = host.worlds().create({.install_placeholder_systems = false});
        world.on_stop(
            [&host, &removed, &alive_during_cleanup, &lifetime, token]
            {
                alive_during_cleanup = !lifetime.expired();
                if (alive_during_cleanup) removed = host.remove_input_interceptor(token);
            });
    }
    CHECK(alive_during_cleanup);
    CHECK(removed);
    CHECK(lifetime.expired());
}
