#include <arc/editor/scene_document.h>
#include <arc/editor/editor_state.h>
#include <arc/render/render.h>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include <fstream>

TEST_CASE("Physics scene components preserve collision dependencies and character settings", "[physics]")
{
    using namespace arc;
    const auto root = std::filesystem::temp_directory_path() /
                      ("arc-physics-document-" + assets::to_string(assets::generate_asset_guid()));
    struct cleanup
    {
        std::filesystem::path path;
        ~cleanup()
        {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } remove{root};
    std::filesystem::create_directories(root / "Content");
    editor::editor_scene_state state;
    const auto floor = state.scene.create();
    state.scene.emplace<scene::name_component>(floor, "Floor");
    state.scene.emplace<scene::transform_component>(floor);
    const assets::asset_reference shape{
        .guid = {31, 32}, .expected_type = assets::asset_types::collision, .path_hint = "Content/floor.arccollision"};
    state.scene.emplace<scene::static_collider_component>(floor).shape = shape;
    const auto character = state.scene.create();
    state.scene.emplace<scene::name_component>(character, "Character");
    state.scene.emplace<scene::transform_component>(character);
    auto& controller = state.scene.emplace<scene::character_controller_component>(character);
    controller.height = 2.0f;
    controller.radius = 0.4f;
    controller.step_height = 0.2f;
    controller.max_slope_degrees = 40;
    controller.jump_speed = 6;
    const auto saved = editor::save_scene_document(state, root, root / "fixture.arcscene");
    INFO(saved.message);
    REQUIRE(saved.succeeded);
    std::ifstream stream(root / "fixture.arcscene");
    const auto document = nlohmann::json::parse(stream);
    REQUIRE(document["dependencies"].size() == 1);
    CHECK(document["dependencies"][0]["guid"] == assets::to_string(shape.guid));
    CHECK(document["dependencies"][0]["required"] == true);
    render::renderer renderer;
    editor::editor_scene_state loaded;
    const auto restored = editor::load_scene_document(loaded, renderer, root, root / "fixture.arcscene");
    INFO(restored.message);
    REQUIRE(restored.succeeded);
    unsigned found{};
    for (auto entity : loaded.scene.entities())
    {
        if (const auto* collider = loaded.scene.try_get<scene::static_collider_component>(entity))
        {
            CHECK(collider->shape == shape);
            ++found;
        }
        if (const auto* value = loaded.scene.try_get<scene::character_controller_component>(entity))
        {
            CHECK(value->height == 2.0f);
            CHECK(value->radius == 0.4f);
            CHECK(value->step_height == 0.2f);
            CHECK(value->max_slope_degrees == 40);
            CHECK(value->jump_speed == 6);
            ++found;
        }
    }
    CHECK(found == 2);
}
