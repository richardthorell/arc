#include <arc/persistence/data_asset.h>
#include <arc/assets/package_artifact_reader.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>

namespace
{
struct unit_definition
{
    float health{};
};

constexpr arc::ecs::component_field_descriptor definition_fields[] = {
    {.id = 0x42,
     .name = "health",
     .display_name = "Health",
     .kind = arc::ecs::reflected_field_kind::floating_point,
     .offset = offsetof(unit_definition, health),
     .value_size = sizeof(float)}};
constexpr arc::ecs::component_descriptor definition_type{.id = {0xda7a000000000001ull, 1},
                                                         .canonical_name = "fixture.unit_definition",
                                                         .display_name = "Unit definition",
                                                         .schema_version = 2,
                                                         .size = sizeof(unit_definition),
                                                         .alignment = alignof(unit_definition),
                                                         .fields = definition_fields};
constexpr arc::assets::asset_guid definition_guid{0xda7a000000000002ull, 1};
constexpr arc::assets::asset_guid dependency_guid{0xda7a000000000002ull, 2};

arc::persistence::component_persistence_registry definition_registry()
{
    arc::persistence::component_persistence_registry registry;
    REQUIRE(registry.register_component({.component = &definition_type}));
    REQUIRE(registry.freeze());
    return registry;
}

arc::persistence::archive_document definition_document(arc::assets::asset_guid guid = definition_guid)
{
    const unit_definition value{73.0F};
    auto result = arc::persistence::make_data_asset(guid, "Unit", definition_type.id, &value, definition_registry());
    REQUIRE(result);
    return std::move(result).value();
}

class data_project
{
public:
    data_project()
        : root(std::filesystem::temp_directory_path() /
               ("arc-data-" + arc::assets::to_string(arc::assets::generate_asset_guid()))),
          jobs({.worker_count = 2, .io_worker_count = 1, .enable_render_thread = false, .memory = &memory}),
          files(jobs), manager({.project_root = root,
                                .asset_root = root / "Content",
                                .cache_root = root / "cache",
                                .enable_source_monitor = false},
                               jobs, files, memory),
          context(services)
    {
        std::filesystem::create_directories(root / "Content");
        manager.on_start(context);
    }

    ~data_project()
    {
        manager.on_shutdown(context);
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }

    void save(std::string_view name, const arc::persistence::archive_document& document)
    {
        auto encoded = arc::persistence::write_reflected_json(document, true);
        REQUIRE(encoded);
        REQUIRE(arc::persistence::document_store{0}.save_json(root / "Content" / name, encoded.value()).succeeded);
    }

    std::filesystem::path root;
    arc::memory::memory_system memory;
    arc::jobs::job_system jobs;
    arc::io::async_file_service files;
    arc::assets::asset_manager manager;
    arc::framework::runtime_service_registry services;
    arc::framework::runtime_service_context context;
};
} // namespace

namespace arc::ecs
{
template <> constexpr const component_descriptor& component_metadata<unit_definition>() noexcept
{
    return definition_type;
}
} // namespace arc::ecs

TEST_CASE("data definitions reuse reflected field identities and typed migration")
{
    using namespace arc::persistence;
    auto authored = definition_document();
    auto& definition = authored.entities.front().components.front();
    definition.schema_version = 1;
    definition.fields.front().name = "oldHealth";
    definition.fields.front().value.floating_point = 36.5;
    const auto text = write_reflected_json(authored, true);
    REQUIRE(text);
    CHECK(text.value().find("arc.data") != std::string::npos);
    CHECK(text.value().find("_arcFieldIds") != std::string::npos);
    const component_persistence_registry empty;
    const auto cooked_source = read_reflected_json(text.value(), empty);
    REQUIRE(cooked_source.succeeded());
    CHECK(cooked_source.document.entities.front().components.front().fields.front().id == 0x42);
    const auto binary = write_tagged_binary(cooked_source.document, "fixture-target");
    REQUIRE(binary);

    const auto registry = definition_registry();
    const auto old = read_data_asset(binary.value(), definition_guid, registry);
    REQUIRE(old.succeeded());
    CHECK_FALSE(decode_data_asset<unit_definition>(old.document, registry));
    schema_migration_registry migrations;
    REQUIRE(migrations.register_component(definition_type.id, 1, 2,
                                          [](archive_component_record& record)
                                          {
                                              record.fields.front().name = "health";
                                              record.fields.front().value.floating_point *= 2;
                                              return persistence_status::success();
                                          }));
    REQUIRE(migrations.freeze());
    const auto migrated = read_data_asset(binary.value(), definition_guid, registry, &migrations);
    REQUIRE(migrated.succeeded());
    CHECK(migrated.migrated);
    const auto decoded = decode_data_asset<unit_definition>(migrated.document, registry);
    REQUIRE(decoded);
    CHECK(decoded.value().health == 73.0F);
    CHECK_FALSE(read_data_asset(binary.value(), dependency_guid, registry, &migrations).succeeded());
    schema_migration_registry missing;
    REQUIRE(missing.freeze());
    CHECK_FALSE(read_data_asset(binary.value(), definition_guid, registry, &missing).succeeded());
}

TEST_CASE("data definitions reject ambiguous shape schema and references")
{
    using namespace arc::persistence;
    auto document = definition_document();
    SECTION("runtime hierarchy")
    {
        document.entities.front().parent = {1, 1};
    }
    SECTION("multiple definitions")
    {
        document.entities.front().components.push_back(document.entities.front().components.front());
    }
    SECTION("wrong identity")
    {
        document.entities.front().id = {1, 1};
    }
    SECTION("zero schema")
    {
        document.entities.front().components.front().schema_version = 0;
    }
    SECTION("zero field identity")
    {
        document.entities.front().components.front().fields.front().id = 0;
    }
    SECTION("duplicate field identity")
    {
        auto duplicate = document.entities.front().components.front().fields.front();
        duplicate.name = "anotherName";
        document.entities.front().components.front().fields.push_back(duplicate);
    }
    SECTION("duplicate field name")
    {
        auto duplicate = document.entities.front().components.front().fields.front();
        duplicate.id = 99;
        document.entities.front().components.front().fields.push_back(duplicate);
    }
    SECTION("reserved field name")
    {
        document.entities.front().components.front().fields.front().name = "typeId";
    }
    SECTION("wrong envelope")
    {
        document.kind = document_kind::scene;
    }
    SECTION("path only dependency")
    {
        document.dependencies.push_back({.reference = {.expected_type = arc::assets::asset_types::data_asset,
                                                       .path_hint = "Content/Unit.arcdata"}});
    }
    SECTION("optional dependency")
    {
        document.dependencies.push_back(
            {.reference = {.guid = dependency_guid, .expected_type = arc::assets::asset_types::data_asset},
             .required = false});
    }
    CHECK_FALSE(validate_data_asset(document));
    CHECK_FALSE(decode_data_asset<unit_definition>(document, definition_registry()));
}

TEST_CASE("data definitions reject future and different project types")
{
    auto document = definition_document();
    SECTION("future schema")
    {
        ++document.entities.front().components.front().schema_version;
    }
    SECTION("different type")
    {
        document.entities.front().components.front().type.low = 99;
    }
    CHECK_FALSE(arc::persistence::decode_data_asset<unit_definition>(document, definition_registry()));
}

TEST_CASE("renamed data assets cook dependency closure and load without authoring files")
{
    using namespace arc::assets;
    using namespace arc::persistence;
    data_project project;
    auto document = definition_document();
    document.dependencies.push_back({.reference = {.guid = dependency_guid,
                                                   .expected_type = asset_types::data_asset,
                                                   .path_hint = "Content/Dependency.arcdata"}});
    project.save("Unit.arcdata", document);
    project.save("Dependency.arcdata", definition_document(dependency_guid));
    REQUIRE(project.manager.scan().succeeded());
    REQUIRE(project.manager.find(definition_guid));
    REQUIRE(project.manager.find(dependency_guid));
    const auto renamed = project.manager.rename(dependency_guid, "Renamed.arcdata");
    REQUIRE(renamed.succeeded());
    CHECK(project.manager.find(dependency_guid)->source_path.filename() == "Renamed.arcdata");

    derived_data_cache cache({.root = project.root / "cook-cache"});
    asset_cooker cooker(project.manager, cache);
    REQUIRE(cooker.register_processor(std::make_unique<data_asset_cook_processor>()));
    const cook_request request{.roots = {definition_guid}, .output = project.root / "cooked"};
    const auto cooked = cooker.cook(request);
    INFO(cooked.error.message);
    REQUIRE(cooked.succeeded());
    REQUIRE(cooked.manifest.artifacts.size() == 2);
    CHECK(std::find(cooked.manifest.dependency_closure.begin(), cooked.manifest.dependency_closure.end(),
                    dependency_guid) != cooked.manifest.dependency_closure.end());
    const auto packaged = build_asset_packages(cooked.manifest, cache, project.root / "package");
    REQUIRE(packaged.succeeded());
    std::filesystem::remove_all(project.root / "Content");
    std::filesystem::remove_all(project.root / "cook-cache");
    package_artifact_reader reader;
    REQUIRE(reader.mount(packaged.manifest_path));
    const auto bytes = reader.read({definition_guid, artifact_schemas::data_asset, "definition"});
    REQUIRE(bytes);
    const auto registry = definition_registry();
    const auto loaded = read_data_asset(bytes.value(), definition_guid, registry);
    REQUIRE(loaded.succeeded());
    const auto value = decode_data_asset<unit_definition>(loaded.document, registry);
    REQUIRE(value);
    CHECK(value.value().health == 73.0F);
    CHECK(reader.read({dependency_guid, artifact_schemas::data_asset, "definition"}));
}

TEST_CASE("data asset cooking fails closed on missing and mistyped GUID dependencies")
{
    using namespace arc::assets;
    using namespace arc::persistence;
    auto document = definition_document();
    document.dependencies.push_back({.reference = {.guid = dependency_guid,
                                                   .expected_type = asset_types::data_asset,
                                                   .path_hint = "Content/Dependency.arcdata"}});
    const auto text = write_reflected_json(document, false);
    REQUIRE(text);
    asset_cook_context context;
    context.asset.guid = definition_guid;
    const auto source = std::as_bytes(std::span(text.value().data(), text.value().size()));
    context.source.bytes.assign(source.begin(), source.end());
    SECTION("missing") {}
    SECTION("wrong asset type")
    {
        context.dependencies.push_back({.guid = dependency_guid, .type = asset_types::material});
    }
    const auto result = data_asset_cook_processor{}.cook(context);
    CHECK_FALSE(result.succeeded());
    CHECK(result.error.code == asset_error_code::dependency_failed);
}
