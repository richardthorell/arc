#include <arc/editor/data_asset_document.h>
#include <arc/editor/scene_document.h>

#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include <filesystem>

namespace
{
constexpr arc::ecs::component_type_id definition_type{0xda7aed1700000001ull, 1};
constexpr arc::assets::asset_guid definition_guid{0xda7aed1700000002ull, 1};
constexpr arc::assets::asset_guid material_guid{0xda7aed1700000002ull, 2};

struct authored_definition
{
    authored_definition()
    {
        root = std::filesystem::temp_directory_path() /
               ("arc-editor-data-" + arc::assets::to_string(arc::assets::generate_asset_guid()));
        entity = scene.scene.create();
        arc::editor::ensure_scene_authoring_metadata(scene);
        entity_guid = arc::editor::entity_guid_of(scene, entity);
        record = {{"Unit",
                   {{"typeId", arc::ecs::to_string(definition_type)},
                    {"version", 1},
                    {"health", 37},
                    {"material",
                     {{"guid", arc::assets::to_string(material_guid)},
                      {"expectedType", arc::assets::to_string(arc::assets::asset_types::material)},
                      {"pathHint", "Content/Unit.arcmat"}}},
                    {"_arcFieldIds", {{"0000000000000042", "health"}, {"0000000000000043", "material"}}}}}};
        sync();
    }
    ~authored_definition()
    {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
    void sync()
    {
        scene.unknown_component_records = {{entity_guid, record.dump()}};
    }
    std::filesystem::path root;
    arc::editor::editor_scene_state scene;
    arc::ecs::entity entity;
    arc::ecs::entity_guid entity_guid;
    nlohmann::json record;
};
} // namespace

TEST_CASE("Inspector project definitions export stable typed assets and dependency references")
{
    authored_definition source;
    const auto path = source.root / "Definition.arcdata";
    const auto saved = arc::editor::save_project_component_data_asset(source.scene, source.entity_guid, definition_type,
                                                                      definition_guid, path);
    INFO(saved.error);
    REQUIRE(saved.succeeded);
    CHECK(source.scene.unknown_component_records.front().second == source.record.dump());
    const auto reopened = arc::persistence::document_store{}.load_json(path);
    REQUIRE(reopened.succeeded);
    const arc::persistence::component_persistence_registry schemas;
    const auto archive = arc::persistence::read_reflected_json(reopened.text, schemas);
    REQUIRE(archive.succeeded());
    REQUIRE(arc::persistence::validate_data_asset(archive.document));
    REQUIRE(archive.document.dependencies.size() == 1);
    CHECK(archive.document.dependencies.front().reference.guid == material_guid);
    const auto& definition = archive.document.entities.front().components.front();
    CHECK(definition.type == definition_type);
    REQUIRE(definition.fields.size() == 2);
    CHECK(definition.fields.front().id == 0x42);
    CHECK(definition.fields.front().value.unsigned_integer == 37);

    source.record["Unit"]["health"] = 41;
    source.sync();
    CHECK(arc::editor::save_project_component_data_asset(source.scene, source.entity_guid, definition_type,
                                                         definition_guid, path)
              .succeeded);
    const auto before_reject = arc::assets::hash_file(path);
    REQUIRE(before_reject);
    const auto rejected = arc::editor::save_project_component_data_asset(source.scene, source.entity_guid,
                                                                         definition_type, material_guid, path);
    CHECK_FALSE(rejected.succeeded);
    const auto after_reject = arc::assets::hash_file(path);
    REQUIRE(after_reject);
    CHECK(before_reject.value() == after_reject.value());
}

TEST_CASE("Inspector definition export rejects stale entities and malformed typed references")
{
    authored_definition source;
    SECTION("stale entity")
    {
        source.scene.scene.destroy(source.entity);
    }
    SECTION("missing asset GUID")
    {
        source.record["Unit"]["material"]["guid"] = "";
        source.sync();
    }
    SECTION("invalid schema")
    {
        source.record["Unit"]["version"] = 0;
        source.sync();
    }
    const auto saved = arc::editor::save_project_component_data_asset(
        source.scene, source.entity_guid, definition_type, definition_guid, source.root / "Rejected.arcdata");
    CHECK_FALSE(saved.succeeded);
    CHECK_FALSE(std::filesystem::exists(source.root / "Rejected.arcdata"));
}

TEST_CASE("editor scene roundtrips preserve document data dependencies without retaining owned stale bindings")
{
    using json = nlohmann::json;
    authored_definition source;
    const json dependency{{"guid", arc::assets::to_string(definition_guid)},
                          {"expectedType", arc::assets::to_string(arc::assets::asset_types::data_asset)},
                          {"pathHint", "Content/Data/Definition.arcdata"},
                          {"required", true}};
    auto owned = dependency;
    owned["guid"] = arc::assets::to_string(material_guid);
    owned["ownerEntity"] = arc::ecs::to_string(source.entity_guid);
    owned["ownerComponent"] = arc::ecs::to_string(definition_type);
    owned["ownerField"] = "0000000000000042";
    json document{{"format", "arc.scene"},
                  {"formatVersion", arc::persistence::archive_document::current_scene_version},
                  {"scene", {{"id", "00000000000000010000000000000001"}, {"name", "Definitions"}}},
                  {"entities", {{{"id", arc::ecs::to_string(source.entity_guid)}, {"components", source.record}}}},
                  {"dependencies", {dependency, dependency, owned}}};
    const auto path = source.root / "Definitions.arcscene";
    REQUIRE(arc::persistence::document_store{0}.save_json(path, document.dump()).succeeded);
    arc::render::renderer renderer;
    arc::editor::editor_scene_state loaded;
    for (unsigned repeat = 0; repeat < 3; ++repeat)
    {
        const auto opened = arc::editor::load_scene_document(loaded, renderer, source.root, path);
        INFO(opened.message);
        REQUIRE(opened.succeeded);
        REQUIRE(loaded.document_dependencies.size() == 1);
        const auto saved = arc::editor::save_scene_document(loaded, source.root, path);
        INFO(saved.message);
        REQUIRE(saved.succeeded);
        const auto text = arc::persistence::document_store{0}.load_json(path);
        REQUIRE(text.succeeded);
        const auto read = arc::persistence::read_reflected_json(text.text, {});
        REQUIRE(read.succeeded());
        REQUIRE(read.document.dependencies.size() == 1);
        const auto& reference = read.document.dependencies.front();
        CHECK(reference.reference.guid == definition_guid);
        CHECK(reference.reference.expected_type == arc::assets::asset_types::data_asset);
        CHECK(reference.reference.path_hint == "Content/Data/Definition.arcdata");
        CHECK(reference.required);
        CHECK_FALSE(reference.owner_entity.valid());
        CHECK_FALSE(reference.owner_component.valid());
    }
    document["dependencies"] = json::array();
    REQUIRE(arc::persistence::document_store{0}.save_json(path, document.dump()).succeeded);
    REQUIRE(arc::editor::load_scene_document(loaded, renderer, source.root, path).succeeded);
    CHECK(loaded.document_dependencies.empty());
}
