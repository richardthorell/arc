#include <arc/render/ui.h>
#include "../../../tests/fixtures/offline-client/TestFont.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <limits>

using namespace arc::render;
using Catch::Approx;

TEST_CASE("UI nested clips preserve texture coordinates and painter order", "[render][ui]")
{
    auto image = std::make_shared<ui_image>();
    image->width = image->height = 1;
    image->pixels.resize(4, std::byte{255});
    ui_draw_list list;
    list.push_clip({10, 10, 20, 20});
    list.push_clip({20, 0, 20, 20});
    list.quad({0, 0, 40, 40}, {1, 1, 1, 1}, image);
    REQUIRE(list.vertices().size() == 6);
    CHECK(list.vertices()[0].position[0] == 20);
    CHECK(list.vertices()[0].position[1] == 10);
    CHECK(list.vertices()[2].position[0] == 30);
    CHECK(list.vertices()[2].position[1] == 20);
    CHECK(list.vertices()[0].uv[0] == Approx(0.5f));
    CHECK(list.vertices()[2].uv[1] == Approx(0.5f));
    list.pop_clip();
    list.pop_clip();
    list.quad({0, 0, 10, 10}, {1, 1, 1, 1}, image);
    REQUIRE(list.batches().size() == 1);
    list.quad({0, 0, 10, 10}, {1, 0, 0, 0.5f});
    list.quad({0, 0, 10, 10}, {1, 1, 1, 1}, image);
    REQUIRE(list.batches().size() == 3);
    CHECK(list.batches()[1].first_vertex == 12);
    CHECK(list.batches()[2].first_vertex == 18);
}

TEST_CASE("UI transform and clipping reject degenerate input", "[render][ui]")
{
    ui_draw_list source, target;
    source.quad({1, 2, 3, 4}, {1, 1, 1, 1});
    target.push_clip({0, 0, 12, 14});
    target.append(source, 2, {4, 6});
    REQUIRE(target.vertices().size() == 6);
    CHECK(target.vertices()[0].position[0] == 6);
    CHECK(target.vertices()[0].position[1] == 10);
    CHECK(target.vertices()[2].position[1] == 14);
    target.append(source, std::numeric_limits<float>::infinity());
    target.append(target);
    target.push_clip({0, 0, -1, 1});
    target.quad({0, 0, 10, 10}, {1, 1, 1, 1});
    CHECK(target.vertices().size() == 6);
    target.clear();
    CHECK(target.vertices().empty());
    CHECK(target.batches().empty());
}

TEST_CASE("FreeType atlases rasterize font bytes and batch repeated labels", "[render][ui][font]")
{
    const auto bytes = std::as_bytes(std::span(offline_fixture::test_font, sizeof(offline_fixture::test_font) - 1));
    auto result = rasterize_font(bytes, U"ARC 63?", 8);
    INFO(result.error);
    REQUIRE(result);
    REQUIRE(result.atlas.image->valid());
    const auto* a = result.atlas.find(U'A');
    REQUIRE(a);
    CHECK(a->advance == 6);
    CHECK(a->bounds.height == 7);
    const auto x = static_cast<std::size_t>(a->uv.x * static_cast<float>(result.atlas.image->width));
    const auto y = static_cast<std::size_t>(a->uv.y * static_cast<float>(result.atlas.image->height));
    const auto alpha = [&](std::size_t col)
    { return result.atlas.image->pixels[(y * result.atlas.image->width + x + col) * 4 + 3]; };
    CHECK(alpha(0) == std::byte{0});
    CHECK(alpha(1) == std::byte{255});
    ui_draw_list list;
    for (int i = 0; i < 100; ++i)
        result.atlas.draw(list, U"ARC", {0, static_cast<float>(i * 10)});
    REQUIRE(list.batches().size() == 1);
    CHECK(list.vertices().size() == 1800);
    list.clear();
    result.atlas.draw(list, U"A\n\U0001f600", {10, 20}, {1, 1, 1, 1}, 2);
    REQUIRE(list.vertices().size() == 12);
    CHECK(list.vertices()[6].position[0] == 10);
    CHECK(list.vertices()[6].position[1] == Approx(20 + result.atlas.line_height * 2 - 14));
    CHECK_FALSE(rasterize_font({}, U"A", 8));
    CHECK_FALSE(rasterize_font(bytes, U"A", 0));
    CHECK_FALSE(rasterize_font(bytes, U"A", 257));
    CHECK_FALSE(rasterize_font(bytes.first(12), U"A", 8));
}
