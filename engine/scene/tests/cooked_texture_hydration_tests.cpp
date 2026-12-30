#include <arc/scene/cooked_texture_hydration.h>
#include <arc/scene/light_assets.h>
#include <arc/scene/components.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>

namespace
{
arc::render::texture_data texture()
{
    arc::render::texture_data value;
    value.width = 4;
    value.height = 4;
    value.format = arc::render::texture_format::rgba8_unorm;
    value.color_space = arc::render::texture_color_space::linear;
    value.semantic = arc::render::texture_semantic::normal;
    value.pixels.assign(64, std::byte{0x7f});
    value.mips.push_back({.width = 4, .height = 4, .offset = 0, .size = 64});
    return value;
}
} // namespace

TEST_CASE("Light assets resolve once per GUID and rebind only within a renderer generation", "[shaping]")
{
    using namespace arc;
    ecs::world world;
    const auto first = world.create();
    const auto second = world.create();
    world.emplace<scene::directional_light_component>(first).cookie_asset.path_hint = "cookie.png";
    auto& spot = world.emplace<scene::spot_light_component>(second);
    spot.cookie_asset = {.guid = {1, 2}, .expected_type = assets::asset_types::texture_2d};
    spot.ies_profile = {.guid = {3, 4}, .expected_type = assets::asset_types::photometric_profile};
    unsigned calls = 0;
    const auto decoded = scene::decode_scene_light_assets(world,
                                                          [&](assets::asset_reference& reference)
                                                          {
                                                              ++calls;
                                                              if (!reference.guid.valid()) reference.guid = {1, 2};
                                                              return scene::light_texture_result::success(texture());
                                                          });
    REQUIRE(decoded);
    CHECK(calls == 2);
    CHECK(decoded.value().size() == 2);
    render::renderer renderer;
    scene::cooked_texture_residencies residency;
    REQUIRE(scene::hydrate_cooked_scene_textures(renderer, decoded.value(), residency).empty());
    scene::bind_scene_light_assets(world, residency);
    const auto old = spot.cookie_texture;
    CHECK(old.valid());
    CHECK(spot.ies_texture.valid());
    CHECK(world.get<scene::directional_light_component>(first).cookie_texture == old);
    scene::release_cooked_scene_textures(renderer, residency);
    scene::bind_scene_light_assets(world, residency);
    CHECK_FALSE(spot.cookie_texture.valid());
    CHECK_FALSE(spot.ies_texture.valid());
    CHECK_FALSE(renderer.texture_alive(old));
    REQUIRE(scene::hydrate_cooked_scene_textures(renderer, decoded.value(), residency).empty());
    scene::bind_scene_light_assets(world, residency);
    CHECK(spot.cookie_texture.valid());
    CHECK(spot.cookie_texture != old);
    const auto failed = scene::decode_scene_light_assets(
        world, [](assets::asset_reference&) { return scene::light_texture_result::failure("missing asset"); });
    REQUIRE_FALSE(failed);
    CHECK(failed.error().find("missing asset") != std::string::npos);
    spot.ies_profile.expected_type = assets::asset_types::texture_2d;
    CHECK_FALSE(scene::decode_scene_light_assets(world, [](assets::asset_reference&)
                                                 { return scene::light_texture_result::success(texture()); }));
    // A malformed scene can assign one GUID to both typed fields. Deduplication
    // must not bypass the registry's type check for the second use.
    spot.ies_profile = {.guid = spot.cookie_asset.guid, .expected_type = assets::asset_types::photometric_profile};
    const auto conflicting =
        scene::decode_scene_light_assets(world,
                                         [](assets::asset_reference& reference)
                                         {
                                             if (reference.expected_type == assets::asset_types::photometric_profile)
                                                 return scene::light_texture_result::failure("registry type mismatch");
                                             return scene::light_texture_result::success(texture());
                                         });
    REQUIRE_FALSE(conflicting);
    CHECK(conflicting.error().find("type") != std::string::npos);
    scene::release_cooked_scene_textures(renderer, residency);
}

TEST_CASE("V3.4d.2 deduplicates cooked textures by GUID and releases renderer generation")
{
    arc::render::renderer renderer;
    const arc::assets::asset_guid first{1, 2};
    const arc::assets::asset_guid second{3, 4};
    const std::array uploads{arc::scene::cooked_texture_upload{.asset = first, .texture = texture()},
                             arc::scene::cooked_texture_upload{.asset = second, .texture = texture()},
                             arc::scene::cooked_texture_upload{.asset = first, .texture = texture()}};
    arc::scene::cooked_texture_residencies residency;

    CHECK(arc::scene::hydrate_cooked_scene_textures(renderer, uploads, residency).empty());
    REQUIRE(residency.size() == 2);
    const auto first_handle = arc::scene::find_cooked_scene_texture(residency, first);
    const auto second_handle = arc::scene::find_cooked_scene_texture(residency, second);
    REQUIRE(first_handle.valid());
    REQUIRE(second_handle.valid());
    CHECK(renderer.texture_alive(first_handle));
    CHECK(renderer.texture_alive(second_handle));
    CHECK_FALSE(arc::scene::find_cooked_scene_texture(residency, {9, 10}).valid());
    CHECK_FALSE(arc::scene::hydrate_cooked_scene_textures(renderer, uploads, residency).empty());

    arc::scene::release_cooked_scene_textures(renderer, residency);
    CHECK(residency.empty());
    CHECK_FALSE(renderer.texture_alive(first_handle));
    CHECK_FALSE(renderer.texture_alive(second_handle));
    CHECK(arc::scene::hydrate_cooked_scene_textures(renderer, uploads, residency).empty());
    REQUIRE(residency.size() == 2);
    arc::scene::release_cooked_scene_textures(renderer, residency);
}

TEST_CASE("V3.4d.2 rejects malformed cooked textures before publishing any handles")
{
    arc::render::renderer renderer;
    arc::scene::cooked_texture_residencies residency;
    auto invalid = texture();
    invalid.pixels.clear();
    const std::array bad_payload{arc::scene::cooked_texture_upload{.asset = {1, 2}, .texture = texture()},
                                 arc::scene::cooked_texture_upload{.asset = {3, 4}, .texture = invalid}};
    CHECK_FALSE(arc::scene::hydrate_cooked_scene_textures(renderer, bad_payload, residency).empty());
    CHECK(residency.empty());

    const std::array bad_guid{arc::scene::cooked_texture_upload{.asset = {}, .texture = texture()}};
    CHECK_FALSE(arc::scene::hydrate_cooked_scene_textures(renderer, bad_guid, residency).empty());
    CHECK(residency.empty());
}
