#pragma once

#include "TestFont.h"
#include <arc/scene/ui_canvas.h>
#include <iostream>
#include <stdexcept>

namespace offline_fixture
{
inline arc::render::font_atlas install_ui(arc::ecs::world& world)
{
    using namespace arc;
    auto font = render::rasterize_font(std::as_bytes(std::span(test_font, sizeof(test_font) - 1)),
                                       U"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789? ", 8);
    if (!font) throw std::runtime_error(font.error);
    auto& screen = world.emplace<scene::ui_canvas_component>(world.create());
    auto& list = screen.draws;
    list.quad({16, 16, 304, 180}, {0, 0, 0, 1});
    list.quad({32, 64, 200, 16}, {0, 0, 1, 1});
    list.push_clip({32, 64, 96, 16});
    list.quad({32, 64, 200, 16}, {0, 1, 1, 1});
    list.pop_clip();
    list.quad({248, 64, 48, 32}, {1, 0, 0, 1});
    list.quad({264, 80, 32, 16}, {0, 1, 0, 1});
    auto icon = std::make_shared<render::ui_image>();
    icon->width = icon->height = 2;
    const unsigned char rgba[]{255, 0, 0, 255, 255, 255, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255};
    for (auto byte : rgba)
        icon->pixels.push_back(static_cast<std::byte>(byte));
    list.quad({248, 24, 32, 32}, {1, 1, 1, 1}, icon);
    font.atlas.draw(list, U"ARC 63", {32, 48}, {1, 1, 1, 1}, 2);
    font.atlas.draw(list, U"ARC", {32, 116});
    font.atlas.draw(list, U"ARC", {32, 156}, {1, 1, 1, 1}, 2);
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col)
            font.atlas.draw(list, U"ARC", {350.0f + col * 40.0f, 24.0f + row * 16.0f});
    if (list.batches().size() != 3) throw std::runtime_error("UI labels did not batch");
    ecs::entity anchor;
    world.view<scene::name_component>().each(
        [&](ecs::entity entity, const scene::name_component& name)
        {
            if (name.value == "Imported Textured Box") anchor = entity;
        });
    if (!anchor.valid()) throw std::runtime_error("UI world anchor is missing");
    auto& label = world.emplace<scene::ui_canvas_component>(world.create());
    label.layer = 1;
    label.world_anchor = anchor;
    label.world_offset = {0, 1, 0};
    label.offset = {-20, -16};
    label.draws.quad({0, 0, 40, 16}, {1, 0, 1, 1});
    font.atlas.draw(label.draws, U"BOX", {2, 12});
    std::cout << "ARC offline UI verified: FreeType atlas, 64 batched labels, world anchor\n";
    return std::move(font.atlas);
}
} // namespace offline_fixture
