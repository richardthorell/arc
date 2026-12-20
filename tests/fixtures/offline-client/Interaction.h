#pragma once

#include "PointerAcceptance.h"
#include <arc/scene/world_overlay.h>
#include <arc/scene/ui_canvas.h>
#include <arc/ui/ui.h>
#include <array>
#include <chrono>
#include <memory>

namespace offline_fixture
{
// Neutral project policy, shared by real window input and deterministic captures.
// The engine provides interaction state and drawing, not HUD/game rules.
struct interaction
{
    arc::ui::context controls;
    arc::render::font_atlas font;
    arc::ecs::entity canvas{}, overlay{}, target{};
    arc::framework::runtime* host{};
    float width{1280}, height{720};
    unsigned value{63}, world_actions{};
    bool selected{}, marker_visible{}, paused{}, shift{}, enter_down{}, space_down{};
    arc::math::vector3f ground{};
    arc::render::ui_rect panel{}, button{}, menu{}, resume{};

    void layout()
    {
        using namespace arc;
        panel = ui::layout({0, 0, width, height}, {{0, 1}, {0, 1}, {16, -104, 304, 88}});
        button = ui::layout(panel, {{1, 0}, {1, 0}, {-100, 12, 88, 32}});
        menu = ui::layout({0, 0, width, height}, {{0.5f, 0.5f}, {0.5f, 0.5f}, {-100, -50, 200, 100}});
        resume = ui::layout(menu, {{0, 0}, {0, 0}, {12, 48, 176, 36}});
        const std::array normal{ui::widget{{1}, panel, true, false}, ui::widget{{2}, button}};
        const std::array modal{ui::widget{{3}, menu, true, false}, ui::widget{{4}, resume}};
        if (!(paused ? controls.set_widgets(modal, true) : controls.set_widgets(normal)))
            throw std::runtime_error("Cannot lay out fixture UI");
    }

    void toggle_pause()
    {
        paused = !paused;
        if (paused)
            host->pause();
        else
            host->resume();
        layout();
        (void)controls.focus(paused ? arc::ui::widget_id{4} : arc::ui::widget_id{2});
        std::cout << "ARC interaction pause " << paused << '\n';
    }

    bool event(const arc::framework::event& event)
    {
        using namespace arc;
        if (event.type == framework::event_type::resized)
        {
            if (event.width && event.height)
            {
                width = static_cast<float>(event.width);
                height = static_cast<float>(event.height);
                layout();
            }
            return false;
        }
        if (event.type == framework::event_type::focus_lost ||
            event.type == framework::event_type::pointer_capture_lost)
        {
            controls.cancel();
            shift = enter_down = space_down = false;
            return false;
        }
        ui::input_event input{.position = {static_cast<float>(event.x), static_cast<float>(event.y)},
                              .repeat = event.repeat};
        if (event.type == framework::event_type::mouse_moved)
            input.kind = ui::input_kind::pointer_move;
        else if ((event.type == framework::event_type::mouse_button_down ||
                  event.type == framework::event_type::mouse_button_up) &&
                 event.button == framework::mouse_button::left)
            input.kind = event.type == framework::event_type::mouse_button_down ? ui::input_kind::pointer_press
                                                                                : ui::input_kind::pointer_release;
        else if (event.type == framework::event_type::key_down || event.type == framework::event_type::key_up)
        {
            const bool down = event.type == framework::event_type::key_down;
            // The fixture targets Windows; ARC UI receives semantic inputs only.
            if (event.key_code == 16)
            {
                shift = down;
                return paused;
            }
            if (event.key_code == 27)
            {
                if (down && !event.repeat) toggle_pause();
                return true;
            }
            if (event.key_code == 9)
            {
                if (!down) return true;
                input.kind = shift ? ui::input_kind::focus_previous : ui::input_kind::focus_next;
            }
            else if (event.key_code == 13 || event.key_code == 32)
            {
                const bool was_down = enter_down || space_down;
                (event.key_code == 13 ? enter_down : space_down) = down;
                const bool now_down = enter_down || space_down;
                if (was_down == now_down) return controls.focused().valid() || paused;
                input.kind = now_down ? ui::input_kind::activate_press : ui::input_kind::activate_release;
            }
            else
                return paused;
        }
        else
            return paused && (event.type == framework::event_type::mouse_wheel ||
                              event.type == framework::event_type::mouse_button_down ||
                              event.type == framework::event_type::mouse_button_up);
        const auto result = controls.process(input);
        if (result.activated == ui::widget_id{2}) toggle_pause();
        if (result.activated == ui::widget_id{4}) toggle_pause();
        return result.consumed;
    }

    void fixed(arc::ecs::system_context& context)
    {
        using namespace arc;
        scene::update_world_transforms(context.owner());
        const auto camera_entity = scene::find_active_camera(context.owner());
        scene::camera_view camera;
        if (!scene::make_camera_view(context.owner().get<scene::camera_component>(camera_entity),
                                     context.owner().get<scene::transform_component>(camera_entity),
                                     {0, 0, width, height}, camera))
            throw std::runtime_error("Interaction camera unavailable");
        std::vector<ecs::entity> ignored;
        context.owner().view<scene::bounds_component>().each(
            [&](ecs::entity entity, const scene::bounds_component&)
            {
                if (entity != target) ignored.push_back(entity);
            });
        for (const auto& command : context.input().commands)
        {
            if (command.kind != ecs::simulation_input_kind::mouse_button ||
                command.action != ecs::simulation_input_action::pressed ||
                command.code != static_cast<int>(framework::mouse_button::left))
                continue;
            const auto hit = resolve_pointer(context.owner(), camera, command, {.ignored_entities = ignored});
            selected = hit.entity == target;
            if (!hit.entity.valid())
            {
                ground = hit.position;
                marker_visible = true;
            }
            value = (value + 1) % 100;
            ++world_actions;
            std::cout << "ARC interaction world action " << world_actions << " value " << value << " selected "
                      << selected << '\n';
        }
    }

    void draw(arc::ecs::world& world)
    {
        using namespace arc;
        const auto started = std::chrono::steady_clock::now();
        auto& list = world.get<scene::ui_canvas_component>(canvas).draws;
        list.clear();
        list.quad(panel, {0, 0, 0, 1});
        list.quad(button, controls.focused() == ui::widget_id{2} ? math::vector4f{0, 0.5f, 1, 1}
                                                                 : math::vector4f{0.2f, 0.2f, 0.2f, 1});
        list.quad({panel.x + 12, panel.y + 56, 200, 12}, {0.1f, 0.1f, 0.1f, 1});
        list.quad({panel.x + 12, panel.y + 56, 2.0f * value, 12}, {0, 1, 0, 1});
        if (paused)
        {
            list.quad(menu, {0, 0, 0.5f, 1});
            list.quad(resume, controls.captured() == ui::widget_id{4} ? math::vector4f{1, 0.5f, 0, 1}
                                                                      : math::vector4f{0, 0.5f, 1, 1});
        }
        const char32_t text[]{U'V',
                              U'A',
                              U'L',
                              U'U',
                              U'E',
                              U' ',
                              static_cast<char32_t>(U'0' + value / 10),
                              static_cast<char32_t>(U'0' + value % 10)};
        font.draw(list, {text, std::size(text)}, {panel.x + 12, panel.y + 32}, {1, 1, 1, 1}, 2);
        font.draw(list, U"PAUSE", {button.x + 8, button.y + 22}, {1, 1, 1, 1}, 2);
        if (paused)
        {
            font.draw(list, U"PAUSED", {menu.x + 12, menu.y + 28}, {1, 1, 1, 1}, 2);
            font.draw(list, U"RESUME", {resume.x + 8, resume.y + 24}, {1, 1, 1, 1}, 2);
        }
        auto& feedback = world.get<scene::world_overlay_component>(overlay).draws;
        feedback.lines.clear();
        feedback.triangles.clear();
        if (selected && world.alive(target))
        {
            const auto& matrix = world.get<scene::transform_component>(target).world;
            const auto corner = [&](unsigned i)
            {
                return math::transform_point(
                    matrix, math::vector3f{i & 1 ? 1.06f : -1.06f, i & 2 ? 1.06f : -1.06f, i & 4 ? 1.06f : -1.06f});
            };
            for (unsigned i = 0; i < 8; ++i)
                for (unsigned axis = 1; axis <= 4; axis *= 2)
                    if (!(i & axis))
                        feedback.lines.push_back(
                            {corner(i), corner(i | axis), {1, 1, 0, 1}, render::debug_overlay_depth_mode::always});
        }
        if (marker_visible)
        {
            const auto point = [&](unsigned i, float radius)
            {
                const float angle = static_cast<float>(i) * 6.283185307f / 32;
                return ground + math::vector3f{std::cos(angle) * radius, 0.02f, std::sin(angle) * radius};
            };
            for (unsigned i = 0; i < 32; ++i)
            {
                feedback.triangles.push_back({point(i, 0.4f),
                                              point(i + 1, 0.4f),
                                              point(i, 0.3f),
                                              {0, 1, 1, 1},
                                              render::debug_overlay_depth_mode::always});
                feedback.triangles.push_back({point(i, 0.3f),
                                              point(i + 1, 0.4f),
                                              point(i + 1, 0.3f),
                                              {0, 1, 1, 1},
                                              render::debug_overlay_depth_mode::always});
            }
        }
        if (world_actions && last_reported_actions != world_actions)
        {
            last_reported_actions = world_actions;
            const auto micros =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
            std::cout << "ARC interaction feedback lines " << feedback.lines.size() << " triangles "
                      << feedback.triangles.size() << " uiVertices " << list.vertices().size() << " buildMicroseconds "
                      << micros << '\n';
        }
    }
    unsigned last_reported_actions{};
};

struct interaction_component
{
    std::shared_ptr<interaction> state;
};

inline bool install_interaction(arc::framework::runtime_world& world, arc::render::font_atlas font)
{
    using namespace arc;
    auto state = std::make_shared<interaction>();
    state->font = std::move(font);
    auto& entities = world.entities();
    state->canvas = entities.create();
    entities.emplace<scene::ui_canvas_component>(state->canvas).layer = 2;
    state->overlay = entities.create();
    entities.emplace<scene::world_overlay_component>(state->overlay);
    entities.view<scene::name_component>().each(
        [&](ecs::entity entity, const scene::name_component& name)
        {
            if (name.value == "Imported Textured Box") state->target = entity;
        });
    if (!state->target.valid()) return false;
    entities.emplace<interaction_component>(state->canvas, state);
    state->layout();
    state->draw(entities);
    return world.systems().add({.name = "offline.interaction",
                                .phase = ecs::system_phase::gameplay_commands,
                                .exclusive_world_access = true,
                                .execute = [state](ecs::system_context& context) { state->fixed(context); }}) &&
           world.systems().add({.name = "offline.hud",
                                .phase = ecs::system_phase::presentation_extraction,
                                .exclusive_world_access = true,
                                .execute = [state](ecs::system_context& context)
                                {
                                    scene::update_world_transforms(context.owner());
                                    state->draw(context.owner());
                                }});
}

inline void activate_interaction(arc::framework::runtime& host, arc::framework::runtime_world& world)
{
    using namespace arc;
    std::shared_ptr<interaction> state;
    world.entities().view<interaction_component>().each([&](ecs::entity, const interaction_component& component)
                                                        { state = component.state; });
    if (!state) throw std::runtime_error("Interaction state missing");
    state->host = &host;
    state->paused = host.paused();
    // Scene replacement creates a fresh HUD while retaining the current surface extent.
    state->width = static_cast<float>(host.surface_size().width);
    state->height = static_cast<float>(host.surface_size().height);
    state->layout();
    const auto token =
        host.push_input_interceptor([state](const framework::event& event) { return state->event(event); });
    if (!token.valid()) throw std::runtime_error("Interaction scope failed");
    world.on_stop([&host, token] { (void)host.remove_input_interceptor(token); });
    std::cout << "ARC interaction activated\n";
}
} // namespace offline_fixture
