#include <arc/assets/assets.h>
#include <arc/assets/audio.h>
#include <arc/assets/audio_cook.h>
#include <arc/assets/cook.h>
#include <arc/assets/water_types.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <semaphore>
#include <thread>

namespace
{

std::string test_wav_source()
{
    std::string bytes;
    const auto append = [&](std::uint32_t value, unsigned count)
    {
        for (unsigned index = 0; index < count; ++index)
            bytes.push_back(static_cast<char>((value >> (index * 8)) & 0xffu));
    };
    bytes += "RIFF";
    append(40, 4);
    bytes += "WAVEfmt ";
    append(16, 4);
    append(1, 2); // PCM
    append(2, 2); // stereo
    append(48000, 4);
    append(192000, 4);
    append(4, 2);  // block alignment
    append(16, 2); // bits per sample
    bytes += "data";
    append(4, 4);
    append(0, 4); // one silent frame
    return bytes;
}

class temporary_project
{
public:
    explicit temporary_project(std::string_view asset_directory = "assets")
    {
        root = std::filesystem::temp_directory_path() /
               ("arc-assets-" + arc::assets::to_string(arc::assets::generate_asset_guid()));
        assets = root / asset_directory;
        std::filesystem::create_directories(assets);
    }
    ~temporary_project()
    {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }

    void write(std::string_view relative, std::string_view contents)
    {
        const auto path = assets / relative;
        std::filesystem::create_directories(path.parent_path());
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    }

    std::filesystem::path root;
    std::filesystem::path assets;
};

struct asset_fixture
{
    asset_fixture(temporary_project& project, std::size_t workers = 2, bool monitor = false)
        : jobs({.worker_count = workers, .io_worker_count = 1, .enable_render_thread = false, .memory = &memory}),
          files(jobs), manager({.project_root = project.root,
                                .asset_root = project.assets,
                                .cache_root = project.root / ".arc" / "cache",
                                .enable_source_monitor = monitor,
                                .source_poll_interval = std::chrono::milliseconds{0}},
                               jobs, files, memory),
          context(services)
    {
        manager.on_start(context);
    }

    ~asset_fixture()
    {
        manager.on_shutdown(context);
    }

    arc::memory::memory_system memory;
    arc::jobs::job_system jobs;
    arc::io::async_file_service files;
    arc::assets::asset_manager manager;
    arc::framework::runtime_service_registry services;
    arc::framework::runtime_service_context context;
};

class test_cook_processor final : public arc::assets::asset_cook_processor
{
public:
    test_cook_processor(arc::assets::asset_type_id type, arc::assets::cook_processor_id id,
                        arc::assets::artifact_schema_id schema, std::shared_ptr<std::size_t> runs)
        : runs_(std::move(runs))
    {
        descriptor_.id = id;
        descriptor_.name = "Test cook processor";
        descriptor_.schema = schema;
        descriptor_.input_types.push_back(type);
    }

    const arc::assets::asset_cook_processor_descriptor& descriptor() const noexcept override
    {
        return descriptor_;
    }
    std::string toolchain_fingerprint() const override
    {
        return "test-toolchain/1";
    }
    arc::assets::asset_cook_result cook(const arc::assets::asset_cook_context& context) override
    {
        ++*runs_;
        return {.artifacts = {{.name = "test",
                               .extension = ".test",
                               .schema = descriptor_.schema,
                               .schema_version = descriptor_.schema_version,
                               .bytes = context.source.bytes}}};
    }

private:
    arc::assets::asset_cook_processor_descriptor descriptor_;
    std::shared_ptr<std::size_t> runs_;
};

} // namespace

TEST_CASE("asset identifiers and SHA-256 hashes are stable")
{
    using namespace arc::assets;
    const auto guid = generate_asset_guid();
    REQUIRE(guid.valid());
    REQUIRE(parse_asset_guid(to_string(guid)) == guid);
    REQUIRE(parse_asset_type_id(to_string(asset_types::material)) == asset_types::material);
    REQUIRE(parse_asset_type_id(to_string(asset_types::material_function)) == asset_types::material_function);
    REQUIRE(parse_asset_importer_id(to_string(importer_ids::material)) == importer_ids::material);
    REQUIRE(parse_asset_importer_id(to_string(importer_ids::material_function)) == importer_ids::material_function);
    REQUIRE_FALSE(parse_asset_guid("not-a-guid"));

    constexpr std::string_view abc = "abc";
    const auto hash = hash_bytes(std::as_bytes(std::span(abc.data(), abc.size())));
    REQUIRE(to_string(hash) == "ba7816bf8f01cfea414140de5dae2223"
                               "b00361a396177a9cb410ff61f20015ad");
    REQUIRE(parse_asset_hash(to_string(hash)) == hash);
}

TEST_CASE("Water preset paths classify as versioned Water assets")
{
    using namespace arc::assets;
    const auto classification = classify_asset_path("Content/Water/Open Ocean.arcwater");
    REQUIRE(classification.has_value());
    CHECK(classification->first == asset_types::water_preset);
    CHECK(classification->second == importer_ids::water_preset);
}

TEST_CASE("Flow graph paths classify as immutable source assets")
{
    using namespace arc::assets;
    const auto classification = classify_asset_path("GameContent/Logic/Player.arcflow");
    REQUIRE(classification.has_value());
    CHECK(classification->first == asset_types::flow_graph);
    CHECK(classification->second == importer_ids::flow);

    const auto uppercase = classify_asset_path("GameContent/Logic/Player.ARCFLOW");
    REQUIRE(uppercase.has_value());
    CHECK(uppercase->first == asset_types::flow_graph);
    CHECK(uppercase->second == importer_ids::flow);
}

TEST_CASE("Material Function source assets have a distinct first-class classification")
{
    using namespace arc::assets;

    const auto function = classify_asset_path("Content/MaterialFunctions/Checker.arcmatfn");
    REQUIRE(function);
    CHECK(function->first == asset_types::material_function);
    CHECK(function->second == importer_ids::material_function);

    const auto uppercase = classify_asset_path("Content/MaterialFunctions/Checker.ARCMATFN");
    REQUIRE(uppercase);
    CHECK(uppercase->first == asset_types::material_function);
    CHECK(uppercase->second == importer_ids::material_function);
}

TEST_CASE("Material and nested Material Function dependencies are reverse indexed")
{
    using namespace arc::assets;
    temporary_project project;

    project.write(
        "functions/base.arcmatfn",
        R"({"kind":"materialFunction","version":1,"name":"Base","inputs":[],"outputs":[{"id":"color","name":"Color","type":"float3"}],"graph":{"version":1,"nodes":[{"id":"out","type":"functionOutput","values":{}}],"connections":[]}})");
    project.write(
        "functions/checker.arcmatfn",
        R"({"kind":"materialFunction","version":1,"name":"Checker","inputs":[],"outputs":[{"id":"color","name":"Color","type":"float3"}],"graph":{"version":1,"nodes":[{"id":"nested","type":"functionCall","values":{"path":"functions/base.arcmatfn"}},{"id":"out","type":"functionOutput","values":{}}],"connections":[]}})");
    project.write(
        "materials/uses_checker.arcmat",
        R"({"version":4,"graph":{"version":1,"nodes":[{"id":"fn","type":"functionCall","values":{"path":"functions/checker.arcmatfn"}},{"id":"out","type":"output","values":{}}],"connections":[]}})");

    asset_fixture fixture(project);
    const auto material = fixture.manager.find("assets/materials/uses_checker.arcmat");
    const auto checker = fixture.manager.find("assets/functions/checker.arcmatfn");
    const auto base = fixture.manager.find("assets/functions/base.arcmatfn");
    REQUIRE(material);
    REQUIRE(checker);
    REQUIRE(base);
    REQUIRE(checker->type == asset_types::material_function);
    REQUIRE(checker->importer == importer_ids::material_function);

    const auto checker_loaded =
        fixture.manager
            .load<source_asset_data>(
                {.reference = {checker->guid, asset_types::material_function, "assets/functions/checker.arcmatfn"}})
            .get();
    REQUIRE(checker_loaded.succeeded());
    REQUIRE(fixture.manager.dependencies(checker->guid) == std::vector<asset_guid>{base->guid});
    REQUIRE(fixture.manager.reverse_dependencies(base->guid) == std::vector<asset_guid>{checker->guid});

    const auto material_loaded = fixture.manager
                                     .load<source_asset_data>({.reference = {material->guid, asset_types::material,
                                                                             "assets/materials/uses_checker.arcmat"}})
                                     .get();
    REQUIRE(material_loaded.succeeded());
    REQUIRE(fixture.manager.dependencies(material->guid) == std::vector<asset_guid>{checker->guid});
    REQUIRE(fixture.manager.reverse_dependencies(checker->guid) == std::vector<asset_guid>{material->guid});
}

TEST_CASE("source monitoring invalidates cached sidecars after edits replacement and corruption")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("material.arcmat", R"({"version":1})");
    const auto path = metadata_path_for(project.assets / "material.arcmat");
    asset_source_metadata metadata{.guid = generate_asset_guid(),
                                   .type = asset_types::material,
                                   .importer = importer_ids::material,
                                   .title = "before"};
    REQUIRE(save_asset_metadata(path, metadata));
    asset_fixture fixture(project, 2, true);
    fixture.manager.poll();
    REQUIRE(fixture.manager.find(metadata.guid)->title == "before");

    const auto initial_time = std::filesystem::last_write_time(path);
    const auto initial_size = std::filesystem::file_size(path);
    metadata.title = "after!";
    REQUIRE(save_asset_metadata(path, metadata));
    REQUIRE(std::filesystem::file_size(path) == initial_size);
    std::filesystem::last_write_time(path, initial_time + std::chrono::seconds{1});
    fixture.manager.poll();
    REQUIRE(fixture.manager.find(metadata.guid)->title == "after!");

    // Size invalidation also matters on filesystems with coarse timestamps.
    const auto edited_time = std::filesystem::last_write_time(path);
    metadata.description = "Changed without a distinct filesystem timestamp";
    REQUIRE(save_asset_metadata(path, metadata));
    std::filesystem::last_write_time(path, edited_time);
    fixture.manager.poll();
    REQUIRE(fixture.manager.find(metadata.guid)->description == metadata.description);

    metadata.guid = generate_asset_guid();
    REQUIRE(save_asset_metadata(path, metadata));
    std::filesystem::last_write_time(path, edited_time + std::chrono::seconds{1});
    fixture.manager.poll();
    REQUIRE(fixture.manager.find("assets/material.arcmat")->guid == metadata.guid);

    project.write("material.arcmat.arcmeta", "invalid sidecar");
    const auto corrupt = fixture.manager.scan();
    REQUIRE_FALSE(corrupt.diagnostics.empty());
    REQUIRE(corrupt.diagnostics.front().category == "metadata");
    REQUIRE(save_asset_metadata(path, metadata));
    fixture.manager.poll();
    REQUIRE(fixture.manager.find("assets/material.arcmat")->guid == metadata.guid);
}

TEST_CASE("asset metadata round trips stable subasset identities")
{
    using namespace arc::assets;
    temporary_project project;
    asset_source_metadata source{.guid = generate_asset_guid(),
                                 .type = asset_types::imported_scene,
                                 .importer = importer_ids::gltf,
                                 .title = "Cabin Model",
                                 .description = "A reusable cabin asset for metadata testing.",
                                 .tags = {"cabin", "wood", "rustic"},
                                 .categories = {"Architecture/Building", "Style/Rustic"},
                                 .settings_version = 2,
                                 .canonical_settings = R"({"normalizeAxes":true})",
                                 .subassets = {{.persistent_key = "mesh:Cabin",
                                                .guid = generate_asset_guid(),
                                                .type = asset_types::static_mesh,
                                                .name = "Cabin"},
                                               {.persistent_key = "mesh:Removed",
                                                .guid = generate_asset_guid(),
                                                .type = asset_types::static_mesh,
                                                .name = "Removed",
                                                .tombstoned = true}}};
    const auto path = project.assets / "cabin.glb.arcmeta";
    REQUIRE(save_asset_metadata(path, source));
    auto loaded_result = load_asset_metadata(path);
    REQUIRE(loaded_result);
    const asset_source_metadata& loaded = loaded_result.value();
    REQUIRE(loaded.guid == source.guid);
    REQUIRE(loaded.type == source.type);
    REQUIRE(loaded.importer == source.importer);
    REQUIRE(loaded.title == "Cabin Model");
    REQUIRE(loaded.description == "A reusable cabin asset for metadata testing.");
    REQUIRE(loaded.tags == std::vector<std::string>{"cabin", "wood", "rustic"});
    REQUIRE(loaded.categories == std::vector<std::string>{"Architecture/Building", "Style/Rustic"});
    REQUIRE(loaded.settings_version == 2);
    REQUIRE(loaded.subassets.size() == 2);
    REQUIRE(loaded.subassets[1].tombstoned);
}

TEST_CASE("asset manager scans persists moves and loads source generations")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("materials/stone.arcmat", R"({"version":3,"name":"Stone"})");
    project.write("textures/stone.png", "not-a-real-png");

    asset_fixture fixture(project);
    const auto registry = fixture.manager.snapshot();
    REQUIRE(std::filesystem::exists(registry.database_path));
    REQUIRE(std::filesystem::exists(project.assets / "materials/stone.arcmat.arcmeta"));
    REQUIRE(std::filesystem::exists(project.assets / "textures/stone.png.arcmeta"));

    const auto material = fixture.manager.find("assets/materials/stone.arcmat");
    REQUIRE(material);
    REQUIRE(material->type == asset_types::material);
    REQUIRE(material->state == asset_state::stale);
    const auto reference = fixture.manager.resolve("assets/materials/stone.arcmat", asset_types::material);
    REQUIRE(reference.guid == material->guid);

    const auto loaded =
        fixture.manager
            .load<source_asset_data>(
                {.reference = reference, .priority = asset_streaming_priority::high, .residency = asset_residency::cpu})
            .get();
    REQUIRE(loaded.succeeded());
    REQUIRE(loaded.asset->bytes.size() > 10);
    REQUIRE(fixture.manager.find(material->guid)->state == asset_state::ready);
    REQUIRE_FALSE(fixture.manager.find(material->guid)->artifacts.empty());

    const asset_reference reference_before_move{material->guid, asset_types::material, "assets/materials/stone.arcmat"};
    const auto moved = fixture.manager.move(material->guid, "assets/materials/renamed.arcmat");
    REQUIRE(moved.succeeded());
    REQUIRE(std::filesystem::exists(project.assets / "materials/renamed.arcmat"));
    REQUIRE(std::filesystem::exists(project.assets / "materials/renamed.arcmat.arcmeta"));
    REQUIRE(fixture.manager.find("assets/materials/renamed.arcmat")->guid == material->guid);

    // Persisted GUID references survive source moves even when their human-readable
    // path hint still names the previous location.
    const auto resolved_after_move = fixture.manager.find(reference_before_move);
    REQUIRE(resolved_after_move);
    CHECK(resolved_after_move->guid == material->guid);
    CHECK(resolved_after_move->source_path == "assets/materials/renamed.arcmat");
}

TEST_CASE("asset references resolve by GUID without redirecting through stale path hints")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("materials/stone.arcmat", "{}");
    project.write("materials/other.arcmat", "{}");
    asset_fixture fixture(project);

    const auto stone = fixture.manager.find("assets/materials/stone.arcmat");
    const auto other = fixture.manager.find("assets/materials/other.arcmat");
    REQUIRE(stone);
    REQUIRE(other);

    const asset_reference stable{stone->guid, asset_types::material, "assets/materials/other.arcmat"};
    const auto resolved = fixture.manager.find(stable);
    REQUIRE(resolved);
    CHECK(resolved->guid == stone->guid);

    const asset_reference missing{generate_asset_guid(), asset_types::material, "assets/materials/other.arcmat"};
    CHECK_FALSE(fixture.manager.find(missing).has_value());

    const asset_reference legacy{{}, asset_types::material, "assets/materials/other.arcmat"};
    const auto legacy_resolved = fixture.manager.find(legacy);
    REQUIRE(legacy_resolved);
    CHECK(legacy_resolved->guid == other->guid);

    const asset_reference wrong_type{stone->guid, asset_types::texture_2d, "assets/materials/stone.arcmat"};
    CHECK_FALSE(fixture.manager.find(wrong_type).has_value());
}

TEST_CASE("asset dependency cycles are rejected and reverse dependencies become stale")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("a.arcmat", "{}");
    project.write("b.arcmat", "{}");
    asset_fixture fixture(project);
    const auto a = fixture.manager.find("assets/a.arcmat");
    const auto b = fixture.manager.find("assets/b.arcmat");
    REQUIRE(a);
    REQUIRE(b);

    const asset_reference a_reference{a->guid, a->type, "assets/a.arcmat"};
    const asset_reference b_reference{b->guid, b->type, "assets/b.arcmat"};
    REQUIRE(fixture.manager.load<source_asset_data>({.reference = a_reference}).get().succeeded());
    REQUIRE(fixture.manager.load<source_asset_data>({.reference = b_reference}).get().succeeded());

    REQUIRE(fixture.manager.set_dependencies(a->guid, std::span(&b_reference, 1)));
    REQUIRE_FALSE(fixture.manager.set_dependencies(b->guid, std::span(&a_reference, 1)));

    REQUIRE(fixture.manager.mark_stale(b->guid, "test edit"));
    REQUIRE(fixture.manager.find(a->guid)->state == asset_state::stale);
}

TEST_CASE("missing references report repair candidates without changing identity")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("replacement.arcmat", "{}");
    asset_fixture fixture(project);
    const auto replacement = fixture.manager.find("assets/replacement.arcmat");
    REQUIRE(replacement);

    const asset_reference missing{generate_asset_guid(), asset_types::material, "assets/replacement.arcmat"};
    const auto report = fixture.manager.audit_reference(missing, "scene.entity", "material");
    REQUIRE_FALSE(report.reason.empty());
    REQUIRE(report.repair_candidates == std::vector<asset_guid>{replacement->guid});
    REQUIRE(fixture.manager.snapshot().missing_references.size() == 1);
}

TEST_CASE("asset import settings survive restart without falsely marking ready assets stale")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("materials/restart.arcmat", R"({"version":3,"name":"Restart"})");

    asset_guid guid;
    {
        asset_fixture fixture(project);
        const auto asset = fixture.manager.find("assets/materials/restart.arcmat");
        REQUIRE(asset);
        guid = asset->guid;
        const auto loaded = fixture.manager
                                .load<source_asset_data>({.reference = {asset->guid, asset_types::material,
                                                                        "assets/materials/restart.arcmat"}})
                                .get();
        REQUIRE(loaded.succeeded());
        REQUIRE(fixture.manager.find(guid)->state == asset_state::ready);
    }

    {
        asset_fixture fixture(project);
        const auto restored = fixture.manager.find(guid);
        REQUIRE(restored);
        REQUIRE(restored->state == asset_state::ready);
    }

    auto metadata_result = load_asset_metadata(project.assets / "materials/restart.arcmat.arcmeta");
    REQUIRE(metadata_result);
    auto metadata = metadata_result.value();
    metadata.settings_version += 1;
    metadata.canonical_settings = R"({"changed":true})";
    REQUIRE(save_asset_metadata(project.assets / "materials/restart.arcmat.arcmeta", metadata));

    {
        asset_fixture fixture(project);
        const auto changed = fixture.manager.find(guid);
        REQUIRE(changed);
        REQUIRE(changed->state == asset_state::stale);
    }
}

TEST_CASE("asset registry rebuilds from sidecars after database corruption")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("materials/recover.arcmat", "{}");
    asset_guid original_guid;
    {
        asset_fixture fixture(project);
        const auto original = fixture.manager.find("assets/materials/recover.arcmat");
        REQUIRE(original);
        original_guid = original->guid;
    }

    const auto database = project.root / ".arc" / "cache" / "assets.db";
    {
        std::ofstream corrupt(database, std::ios::binary | std::ios::trunc);
        corrupt << "not a sqlite database";
    }
    {
        asset_fixture fixture(project);
        const auto recovered = fixture.manager.find("assets/materials/recover.arcmat");
        REQUIRE(recovered);
        REQUIRE(recovered->guid == original_guid);
        REQUIRE(std::filesystem::exists(database));
    }

    bool preserved_corrupt_registry{};
    for (const auto& entry : std::filesystem::directory_iterator(database.parent_path()))
        preserved_corrupt_registry =
            preserved_corrupt_registry || entry.path().filename().string().starts_with("assets.db.corrupt-");
    REQUIRE(preserved_corrupt_registry);
}

TEST_CASE("first prefab sidecar adopts the authored prefab identity")
{
    using namespace arc::assets;
    temporary_project project;
    const auto authored = generate_asset_guid();
    project.write("prefabs/cabin.arcprefab",
                  std::string(R"({"format":"arc.prefab","formatVersion":1,"prefab":{"id":")") + to_string(authored) +
                      R"(","root":"00000000-0000-4000-8000-000000000001"},"entities":[]})");

    asset_fixture fixture(project);
    const auto prefab = fixture.manager.find("assets/prefabs/cabin.arcprefab");
    REQUIRE(prefab);
    REQUIRE(prefab->guid == authored);
    auto metadata_result = load_asset_metadata(project.assets / "prefabs/cabin.arcprefab.arcmeta");
    REQUIRE(metadata_result);
    const asset_source_metadata& metadata = metadata_result.value();
    REQUIRE(metadata.guid == authored);
}

TEST_CASE("authored dependencies are extracted imported and reverse indexed")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("textures/albedo.png", "texture-bytes");
    project.write("materials/linked.arcmat", R"({"version":3,"textures":{"baseColor":"textures/albedo.png"}})");

    asset_fixture fixture(project);
    const auto material = fixture.manager.find("assets/materials/linked.arcmat");
    const auto texture = fixture.manager.find("assets/textures/albedo.png");
    REQUIRE(material);
    REQUIRE(texture);
    const auto loaded = fixture.manager
                            .load<source_asset_data>({.reference = {material->guid, asset_types::material,
                                                                    "assets/materials/linked.arcmat"}})
                            .get();
    REQUIRE(loaded.succeeded());
    REQUIRE(fixture.manager.dependencies(material->guid) == std::vector<asset_guid>{texture->guid});
    REQUIRE(fixture.manager.reverse_dependencies(texture->guid) == std::vector<asset_guid>{material->guid});
    REQUIRE(fixture.manager.find(texture->guid)->state == asset_state::ready);
}

TEST_CASE("material dependencies honor the configured project asset root")
{
    using namespace arc::assets;
    temporary_project project("Content");
    project.write("Textures/albedo.png", "texture-bytes");
    project.write(
        "Materials/linked.arcmat",
        R"({"version":4,"graph":{"version":1,"nodes":[{"id":"sample","type":"textureSample","values":{"texture":"Content/Textures/albedo.png"}}],"connections":[]}})");

    asset_fixture fixture(project);
    const auto material = fixture.manager.find("Content/Materials/linked.arcmat");
    const auto texture = fixture.manager.find("Content/Textures/albedo.png");
    REQUIRE(material);
    REQUIRE(texture);
    const auto loaded = fixture.manager
                            .load<source_asset_data>({.reference = {material->guid, asset_types::material,
                                                                    "Content/Materials/linked.arcmat"}})
                            .get();
    REQUIRE(loaded.succeeded());
    REQUIRE(fixture.manager.dependencies(material->guid) == std::vector<asset_guid>{texture->guid});
    REQUIRE(fixture.manager.reverse_dependencies(texture->guid) == std::vector<asset_guid>{material->guid});
}

TEST_CASE("dependent imports reuse current generations and refresh stale prerequisites")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("textures/albedo.png", "texture-bytes");
    project.write("materials/first.arcmat", R"({"version":3,"textures":{"baseColor":"textures/albedo.png"}})");
    project.write("materials/second.arcmat", R"({"version":3,"textures":{"baseColor":"textures/albedo.png"}})");
    asset_fixture fixture(project);
    const auto texture = fixture.manager.find("assets/textures/albedo.png");
    const auto first = fixture.manager.find("assets/materials/first.arcmat");
    const auto second = fixture.manager.find("assets/materials/second.arcmat");
    REQUIRE(texture);
    REQUIRE(first);
    REQUIRE(second);

    fixture.manager.reimport(first->guid).wait();
    REQUIRE(fixture.manager.find(first->guid)->state == asset_state::ready);
    const auto original_generation = fixture.manager.find(texture->guid)->generation;
    REQUIRE(original_generation > 0);
    fixture.manager.reimport(second->guid).wait();
    REQUIRE(fixture.manager.find(second->guid)->state == asset_state::ready);
    CHECK(fixture.manager.find(texture->guid)->generation == original_generation);

    project.write("textures/albedo.png", "changed-texture-bytes");
    REQUIRE(fixture.manager.scan().updated > 0);
    REQUIRE(fixture.manager.find(texture->guid)->state == asset_state::stale);
    fixture.manager.reimport(first->guid).wait();
    REQUIRE(fixture.manager.find(first->guid)->state == asset_state::ready);
    REQUIRE(fixture.manager.find(texture->guid)->generation == original_generation + 1);
    fixture.manager.reimport(second->guid).wait();
    REQUIRE(fixture.manager.find(second->guid)->state == asset_state::ready);
    CHECK(fixture.manager.find(texture->guid)->generation == original_generation + 1);

    // An explicit reimport still starts a fresh generation of the requested asset.
    fixture.manager.reimport(texture->guid).wait();
    CHECK(fixture.manager.find(texture->guid)->generation == original_generation + 2);
}

TEST_CASE("cold dependent imports publish without blocking a cooperatively nested import")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("textures/albedo.png", "texture-bytes");
    project.write("materials/linked.arcmat", R"({"version":3,"textures":{"baseColor":"textures/albedo.png"}})");
    asset_fixture fixture(project, 1);
    const auto texture = fixture.manager.find("assets/textures/albedo.png");
    const auto material = fixture.manager.find("assets/materials/linked.arcmat");
    REQUIRE(texture);
    REQUIRE(material);

    std::binary_semaphore io_entered{0};
    std::binary_semaphore release_io{0};
    const auto blocker =
        fixture.jobs.submit({.name = "hold import reads", .affinity = arc::jobs::job_affinity::io_thread},
                            [&]
                            {
                                io_entered.release();
                                release_io.acquire();
                            });
    io_entered.acquire();
    const auto wait_importing = [&](asset_guid guid)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (fixture.manager.find(guid)->state != asset_state::importing)
        {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::yield();
        }
        return true;
    };
    const auto texture_job = fixture.manager.reimport(texture->guid);
    const bool texture_entered = wait_importing(texture->guid);
    const auto material_job = fixture.manager.reimport(material->guid);
    // The only general worker is inside texture's I/O wait. Entering material
    // proves it cooperatively nested the dependent on that worker's stack.
    const bool material_entered = wait_importing(material->guid);
    release_io.release();
    blocker.wait();
    REQUIRE(texture_entered);
    REQUIRE(material_entered);
    material_job.wait();
    texture_job.wait();
    CHECK(fixture.manager.find(texture->guid)->state == asset_state::ready);
    CHECK(fixture.manager.find(material->guid)->state == asset_state::ready);
    CHECK(fixture.manager.dependencies(material->guid) == std::vector<asset_guid>{texture->guid});
    fixture.manager.on_shutdown(fixture.context);
}

TEST_CASE("cold imported dependency cycles fail before publication without hanging")
{
    using namespace arc::assets;
    temporary_project project;
    project.write(
        "a.arcmatfn",
        R"({"kind":"materialFunction","version":1,"graph":{"version":1,"nodes":[{"id":"call","type":"functionCall","values":{"path":"b.arcmatfn"}}],"connections":[]}})");
    project.write(
        "b.arcmatfn",
        R"({"kind":"materialFunction","version":1,"graph":{"version":1,"nodes":[{"id":"call","type":"functionCall","values":{"path":"a.arcmatfn"}}],"connections":[]}})");
    asset_fixture fixture(project, 1);
    const auto a = fixture.manager.find("assets/a.arcmatfn");
    const auto b = fixture.manager.find("assets/b.arcmatfn");
    REQUIRE(a);
    REQUIRE(b);
    fixture.manager.reimport(a->guid).wait();
    CHECK(fixture.manager.find(a->guid)->state == asset_state::failed);
    CHECK(fixture.manager.find(b->guid)->state == asset_state::failed);
    CHECK_FALSE(fixture.manager.find(a->guid)->has_last_good);
    CHECK_FALSE(fixture.manager.find(b->guid)->has_last_good);
}

TEST_CASE("asset handles pins cancellation and pressure eviction preserve residency contracts")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("textures/streamed.png", "streamed-texture-bytes");
    asset_fixture fixture(project);
    const auto asset = fixture.manager.find("assets/textures/streamed.png");
    REQUIRE(asset);
    const asset_reference reference{asset->guid, asset_types::texture_2d, "assets/textures/streamed.png"};

    {
        auto request = fixture.manager.load<source_asset_data>({.reference = reference});
        const auto loaded = request.get();
        REQUIRE(loaded.succeeded());
        auto pin = fixture.manager.pin(asset->guid);
        REQUIRE(pin.valid());
        const auto resident = fixture.manager.find("assets/textures/streamed.png");
        REQUIRE(resident->strong_references >= 1);
        REQUIRE(resident->pins == 1);
        REQUIRE(fixture.manager.evict_unused() == 0);
    }
    REQUIRE(fixture.manager.evict_unused() == 1);
    REQUIRE(fixture.manager.find(asset->guid)->residency == asset_residency::derived);

    arc::jobs::cancellation_source cancelled;
    REQUIRE(cancelled.request_cancel());
    const auto cancelled_result =
        fixture.manager.load<source_asset_data>({.reference = reference, .cancellation = cancelled.token()}).get();
    REQUIRE_FALSE(cancelled_result.succeeded());
    REQUIRE(cancelled_result.error.code == asset_error_code::cancelled);
}

TEST_CASE("cook build keys include processor shader and platform identities")
{
    using namespace arc::assets;
    constexpr std::string_view source_text = "source";
    asset_build_key_descriptor description{
        .source_hash = hash_bytes(std::as_bytes(std::span(source_text.data(), source_text.size()))),
        .importer = importer_ids::shader,
        .importer_version = 3,
        .processor = cook_processor_ids::shader,
        .processor_version = 4,
        .schema = artifact_schemas::shader,
        .schema_version = 2,
        .canonical_settings = R"({"optimize":true})",
        .toolchain_fingerprint = "arc-cook/test",
        .shader_compiler_fingerprint = "compiler/1",
        .shader_entry_point = "main",
        .shader_defines = {"STANDARD=1"},
        .target = windows_vulkan_cook_target()};
    const auto original = make_asset_build_key(description);
    REQUIRE(original == make_asset_build_key(description));
    description.processor_version++;
    REQUIRE(original != make_asset_build_key(description));
    description.processor_version--;
    description.shader_compiler_fingerprint = "compiler/2";
    REQUIRE(original != make_asset_build_key(description));
    description.shader_compiler_fingerprint = "compiler/1";
    description.target = linux_vulkan_cook_target();
    REQUIRE(original != make_asset_build_key(description));
}

TEST_CASE("derived data cache verifies read-through and immutable actions")
{
    using namespace arc::assets;
    temporary_project project;
    const auto local = project.root / "local";
    const auto shared_root = project.root / "shared";
    auto shared = std::make_shared<filesystem_shared_cache>(shared_root);
    derived_data_cache writer({.root = project.root / "writer", .shared = shared});
    constexpr std::string_view text = "content-addressed-artifact";
    const auto bytes = std::as_bytes(std::span(text.data(), text.size()));
    const auto hash = hash_bytes(bytes);
    const auto key = hash_bytes(std::as_bytes(std::span("action-key", 10)));
    cache_error error;
    REQUIRE(writer.put_blob(hash, bytes, error));
    REQUIRE(writer.put_action({.key = key, .artifacts = {hash}, .metadata = "[]"}, error));

    derived_data_cache reader({.root = local, .shared = shared});
    const auto action = reader.get_action(key, error);
    REQUIRE(action);
    REQUIRE(action->artifacts == std::vector<asset_hash>{hash});
    const auto blob = reader.get_blob(hash, error);
    REQUIRE(blob);
    REQUIRE(blob->layer == cache_layer::shared);
    REQUIRE(blob->bytes.size() == bytes.size());
    REQUIRE(reader.statistics().shared_hits == 2);
    REQUIRE(reader.verify() == 1);
}

TEST_CASE("incremental cooker reuses actions and packages mount without source state")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("textures/albedo.png", "texture");
    project.write("materials/cooked.arcmat", R"({"version":3,"textures":{"baseColor":"textures/albedo.png"}})");
    asset_fixture fixture(project);
    const auto material = fixture.manager.find("assets/materials/cooked.arcmat");
    REQUIRE(material);

    derived_data_cache cache({.root = project.root / ".arc" / "cook-cache"});
    const auto runs = std::make_shared<std::size_t>();
    asset_cooker cooker(fixture.manager, cache);
    REQUIRE(cooker.register_processor(std::make_unique<test_cook_processor>(
        asset_types::texture_2d, cook_processor_ids::texture, artifact_schemas::texture, runs)));
    REQUIRE(cooker.register_processor(std::make_unique<test_cook_processor>(
        asset_types::material, cook_processor_ids::material, artifact_schemas::material, runs)));

    const cook_request request{
        .roots = {material->guid}, .target = windows_vulkan_cook_target(), .output = project.root / "cooked"};
    const auto first = cooker.cook(request);
    REQUIRE(first.succeeded());
    REQUIRE(first.cooked == 2);
    REQUIRE(first.cache_hits == 0);
    REQUIRE(*runs == 2);

    const auto second = cooker.cook(request);
    REQUIRE(second.succeeded());
    REQUIRE(second.cooked == 0);
    REQUIRE(second.cache_hits == 2);
    REQUIRE(*runs == 2);
    REQUIRE(second.manifest.artifacts.size() == 2);

    const auto package = build_asset_packages(second.manifest, cache, request.output);
    REQUIRE(package.succeeded());
    REQUIRE(package.chunks.size() == 1);
    asset_package_mount mount;
    REQUIRE(mount.mount(package.manifest_path));
    for (const auto& artifact : mount.manifest().artifacts)
    {
        const auto loaded = mount.read(artifact.asset, artifact.schema);
        REQUIRE(loaded);
        REQUIRE(hash_bytes(loaded.value()) == artifact.hash);

        arc::jobs::job_system jobs({.run_inline = true});
        arc::io::async_file_service files(jobs);
        const auto async_loaded = mount.read_async(artifact.asset, artifact.schema, files).get();
        REQUIRE(async_loaded);
        REQUIRE(hash_bytes(async_loaded.value()) == artifact.hash);
    }

    {
        std::ofstream corrupt(package.chunks.front(), std::ios::binary | std::ios::trunc);
        corrupt << "corrupt";
    }
    const auto repaired = build_asset_packages(second.manifest, cache, request.output);
    REQUIRE(repaired.succeeded());
    REQUIRE(repaired.chunks == package.chunks);
    REQUIRE(std::ranges::any_of(std::filesystem::directory_iterator(request.output), [](const auto& entry)
                                { return entry.path().string().find(".corrupt-") != std::string::npos; }));
    REQUIRE(mount.mount(repaired.manifest_path));
    for (const auto& artifact : mount.manifest().artifacts)
        REQUIRE(mount.read(artifact.asset, artifact.schema));
}

TEST_CASE("WAV source imports cook through the asset manager and retain typed payloads")
{
    using namespace arc::assets;
    temporary_project project;
    const auto wav = test_wav_source();
    project.write("audio/clip.wav", wav);
    asset_fixture fixture(project);
    const auto clip = fixture.manager.find("assets/audio/clip.wav");
    REQUIRE(clip);
    REQUIRE(clip->importer == importer_ids::audio);
    const asset_reference reference{clip->guid, asset_types::audio_clip, "assets/audio/clip.wav"};

    SECTION("cold dependency discovery imports the typed WAV payload")
    {
        REQUIRE(clip->state != asset_state::ready);
    }
    SECTION("a ready WAV payload can cook on a derived data cache miss")
    {
        REQUIRE(fixture.manager.load<wav_source_data>({.reference = reference, .allow_fallback = false}).get());
        REQUIRE(fixture.manager.find(clip->guid)->state == asset_state::ready);
    }

    derived_data_cache cache({.root = project.root / ".arc" / "cook-cache"});
    asset_cooker cooker(fixture.manager, cache);
    REQUIRE(cooker.register_processor(std::make_unique<audio_clip_cook_processor>()));
    const cook_request request{.roots = {clip->guid}, .output = project.root / "cooked"};
    const auto first = cooker.cook(request);
    INFO(first.error.message);
    REQUIRE(first.succeeded());
    CHECK(first.cooked == 1);
    CHECK(first.cache_hits == 0);
    REQUIRE(first.manifest.artifacts.size() == 1);
    CHECK(first.manifest.artifacts.front().schema == artifact_schemas::audio_clip);
    CHECK(first.manifest.artifacts.front().hash == hash_bytes(std::as_bytes(std::span(wav.data(), wav.size()))));

    const auto second = cooker.cook(request);
    REQUIRE(second.succeeded());
    CHECK(second.cooked == 0);
    CHECK(second.cache_hits == 1);
    const auto package = build_asset_packages(second.manifest, cache, request.output);
    REQUIRE(package.succeeded());
    asset_package_mount mount;
    REQUIRE(mount.mount(package.manifest_path));
    const auto packaged = mount.read(clip->guid, artifact_schemas::audio_clip);
    REQUIRE(packaged);
    const auto loaded = fixture.manager.load<wav_source_data>({.reference = reference, .allow_fallback = false}).get();
    REQUIRE(loaded);
    CHECK(loaded.asset->info.frame_count == 1);
    CHECK(packaged.value() == loaded.asset->bytes);
    const auto wrong_type =
        fixture.manager.load<source_asset_data>({.reference = reference, .allow_fallback = false}).get();
    CHECK(wrong_type.error.code == asset_error_code::type_mismatch);
}

TEST_CASE("WAV dependencies use the typed source adapter during a scene cook")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("audio/clip.wav", test_wav_source());
    project.write("scenes/audio.arcscene", R"({"dependencies":["assets/audio/clip.wav"]})");
    asset_fixture fixture(project);
    const auto scene = fixture.manager.find("assets/scenes/audio.arcscene");
    const auto clip = fixture.manager.find("assets/audio/clip.wav");
    REQUIRE(scene);
    REQUIRE(clip);
    derived_data_cache cache({.root = project.root / ".arc" / "cook-cache"});
    asset_cooker cooker(fixture.manager, cache);
    REQUIRE(cooker.register_processor(std::make_unique<audio_clip_cook_processor>()));
    const auto runs = std::make_shared<std::size_t>();
    REQUIRE(cooker.register_processor(std::make_unique<test_cook_processor>(
        asset_types::scene, cook_processor_ids::scene, artifact_schemas::scene, runs)));
    const auto result = cooker.cook({.roots = {scene->guid}, .output = project.root / "cooked"});
    INFO(result.error.message);
    REQUIRE(result.succeeded());
    CHECK(result.cooked == 2);
    CHECK(result.manifest.dependency_closure == std::vector<asset_guid>{clip->guid, scene->guid});
    CHECK(fixture.manager.dependencies(scene->guid) == std::vector<asset_guid>{clip->guid});
}

TEST_CASE("WAV cooking preserves asset manager validation and cancellation")
{
    using namespace arc::assets;
    temporary_project project;
    auto wav = test_wav_source();
    arc::jobs::cancellation_source cancelled;
    asset_error_code expected{};
    SECTION("malformed sources fail the WAV importer")
    {
        wav.resize(20);
        expected = asset_error_code::import_failed;
    }
    SECTION("cancelled requests do not import or cook")
    {
        REQUIRE(cancelled.request_cancel());
        expected = asset_error_code::cancelled;
    }
    project.write("audio/clip.wav", wav);
    asset_fixture fixture(project);
    const auto clip = fixture.manager.find("assets/audio/clip.wav");
    REQUIRE(clip);
    derived_data_cache cache({.root = project.root / ".arc" / "cook-cache"});
    asset_cooker cooker(fixture.manager, cache);
    REQUIRE(cooker.register_processor(std::make_unique<audio_clip_cook_processor>()));
    const auto result =
        cooker.cook({.roots = {clip->guid}, .output = project.root / "cooked", .cancellation = cancelled.token()});
    CHECK_FALSE(result.succeeded());
    CHECK(result.error.code == expected);
    CHECK(result.cooked == 0);
    CHECK(result.manifest.artifacts.empty());
}

TEST_CASE("Live Play L1.3 ephemeral scene cook preserves authored files and scene identity")
{
    using namespace arc::assets;
    temporary_project project;
    const auto scene_guid = generate_asset_guid();
    const auto authored = std::string(R"({"format":"arc.scene","formatVersion":2,"scene":{"id":")") +
                          to_string(scene_guid) + R"(","name":"Level"},"entities":[],"dependencies":[]})";
    const auto modified =
        std::string(R"({"format":"arc.scene","formatVersion":2,"scene":{"id":")") + to_string(scene_guid) +
        R"(","name":"Unsaved"},"entities":[{"id":"22222222-2222-2222-2222-222222222222","components":{"Transform":{"position":[4,5,6]}}}],"dependencies":[]})";
    project.write("scenes/Level.arcscene", authored);
    asset_fixture fixture(project);
    const auto scene = fixture.manager.find("assets/scenes/Level.arcscene");
    REQUIRE(scene);
    // Scene document identity and registry/.arcmeta identity are independent.
    const auto asset_guid = scene->guid;
    REQUIRE(asset_guid.valid());
    CHECK(asset_guid != scene_guid);
    derived_data_cache cache({.root = project.root / ".arc" / "cook-cache"});
    auto count = std::make_shared<std::size_t>(0);
    asset_cooker cooker(fixture.manager, cache);
    REQUIRE(cooker.register_processor(std::make_unique<test_cook_processor>(
        asset_types::scene, cook_processor_ids::scene, artifact_schemas::scene, count)));

    auto dev = windows_vulkan_cook_target();
    dev.configuration = cook_configuration::development;
    const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(modified.data()), modified.size());
    const cook_request request{
        .roots = {asset_guid},
        .target = dev,
        .output = project.root / "ephemeral",
        .ephemeral_scene = ephemeral_scene_cook_source{.asset = asset_guid, .bytes = {bytes.begin(), bytes.end()}}};
    const auto first = cooker.cook(request);
    REQUIRE(first.succeeded());
    CHECK(first.cooked == 1);
    REQUIRE(first.manifest.artifacts.size() == 1);
    CHECK(first.manifest.artifacts.front().asset == asset_guid);
    cache_error read_error;
    const auto cooked = cache.get_blob(first.manifest.artifacts.front().hash, read_error);
    REQUIRE(cooked);
    CHECK(cooked->bytes == request.ephemeral_scene->bytes);
    // Saved source must not reuse a dirty-scene action, or vice versa.
    auto saved = request;
    saved.ephemeral_scene.reset();
    const auto normal = cooker.cook(saved);
    REQUIRE(normal.succeeded());
    CHECK(normal.cooked == 1);
    REQUIRE(normal.manifest.artifacts.size() == 1);
    CHECK(normal.manifest.artifacts.front().hash != first.manifest.artifacts.front().hash);
    const auto second = cooker.cook(request);
    REQUIRE(second.succeeded());
    CHECK(second.cache_hits == 1);
    CHECK(*count == 2);
    // The source and authored database are untouched by the ephemeral cook.
    std::ifstream authored_file(project.assets / "scenes/Level.arcscene", std::ios::binary);
    const std::string original((std::istreambuf_iterator<char>(authored_file)), std::istreambuf_iterator<char>());
    CHECK(original == authored);
    REQUIRE(fixture.manager.find(asset_guid));
    CHECK(fixture.manager.find(asset_guid)->source_hash == scene->source_hash);

    auto shipping = request;
    shipping.target.configuration = cook_configuration::shipping;
    CHECK_FALSE(cooker.cook(shipping).succeeded());
    auto wrong = request;
    wrong.ephemeral_scene->asset = generate_asset_guid();
    CHECK_FALSE(cooker.cook(wrong).succeeded());
    auto unrelated = request;
    unrelated.roots = {generate_asset_guid()};
    CHECK_FALSE(cooker.cook(unrelated).succeeded());
    auto oversized = request;
    oversized.ephemeral_scene->bytes.resize(16u * 1024u * 1024u + 1);
    CHECK_FALSE(cooker.cook(oversized).succeeded());
    auto empty = request;
    empty.ephemeral_scene->bytes.clear();
    CHECK_FALSE(cooker.cook(empty).succeeded());
    auto forged = request;
    const auto wrong_content = std::string(R"({"format":"arc.scene","scene":{"id":")") +
                               to_string(generate_asset_guid()) + R"("},"entities":[]})";
    const auto wrong_bytes = std::as_bytes(std::span(wrong_content.data(), wrong_content.size()));
    forged.ephemeral_scene->bytes.assign(wrong_bytes.begin(), wrong_bytes.end());
    CHECK_FALSE(cooker.cook(forged).succeeded());
    auto swapped_identity = request;
    auto asset_identity_document = std::string(R"({"format":"arc.scene","scene":{"id":")");
    asset_identity_document += to_string(asset_guid);
    asset_identity_document += R"("},"entities":[]})";
    const auto wrong_id_bytes =
        std::as_bytes(std::span(asset_identity_document.data(), asset_identity_document.size()));
    swapped_identity.ephemeral_scene->bytes.assign(wrong_id_bytes.begin(), wrong_id_bytes.end());
    CHECK_FALSE(cooker.cook(swapped_identity).succeeded());
}

TEST_CASE("cache pruning preserves pinned blobs")
{
    using namespace arc::assets;
    temporary_project project;
    derived_data_cache cache({.root = project.root / "cache",
                              .cleanup = {.maximum_bytes = 8, .prune_threshold = 0.5f, .prune_target = 0.25f}});
    const std::array<std::byte, 8> first{};
    const std::array<std::byte, 8> second{std::byte{1}};
    const auto first_hash = hash_bytes(first);
    const auto second_hash = hash_bytes(second);
    cache_error error;
    REQUIRE(cache.put_blob(first_hash, first, error));
    REQUIRE(cache.put_blob(second_hash, second, error));
    REQUIRE(cache.pin(first_hash));
    REQUIRE(cache.prune() == second.size());
    REQUIRE(cache.get_blob(first_hash, error));
    REQUIRE_FALSE(cache.get_blob(second_hash, error));
}

TEST_CASE("HTTP shared cache authenticates and verifies immutable blob responses")
{
    using namespace arc::assets;
    constexpr std::string_view text = "remote-content";
    const std::vector<std::byte> bytes(std::as_bytes(std::span(text.data(), text.size())).begin(),
                                       std::as_bytes(std::span(text.data(), text.size())).end());
    const auto hash = hash_bytes(bytes);
    std::vector<http_cache_request> requests;
    http_shared_cache cache(
        {.endpoint = "https://cache.example/",
         .bearer_token = "test-token",
         .transport = [&](const http_cache_request& request)
         {
             requests.push_back(request);
             if (request.method == http_cache_method::get)
                 return http_cache_response{
                     .status = 200, .headers = {{"etag", std::string("\"") + to_string(hash) + "\""}}, .body = bytes};
             return http_cache_response{.status = 201};
         }});
    cache_error error;
    const auto loaded = cache.get_blob(hash, error);
    REQUIRE(loaded == bytes);
    REQUIRE(requests.front().url == "https://cache.example/v1/blobs/sha256/" + to_string(hash));
    REQUIRE(requests.front().headers ==
            std::vector<std::pair<std::string, std::string>>{{"authorization", "Bearer test-token"}});
    REQUIRE(cache.put_blob(hash, bytes, error));
    REQUIRE(requests.back().method == http_cache_method::put);
    REQUIRE(std::find(requests.back().headers.begin(), requests.back().headers.end(),
                      std::pair<std::string, std::string>{"if-none-match", "*"}) != requests.back().headers.end());

    http_shared_cache corrupt({.endpoint = "https://cache.example", .transport = [&](const http_cache_request&) {
                                   return http_cache_response{
                                       .status = 200, .headers = {{"etag", to_string(hash)}}, .body = {std::byte{42}}};
                               }});
    REQUIRE_FALSE(corrupt.get_blob(hash, error));
    REQUIRE(error);
}

TEST_CASE("GUID references resolve assets from secondary project content roots")
{
    using namespace arc::assets;
    temporary_project project;
    const auto secondary_root = project.root / "DLC";
    std::filesystem::create_directories(secondary_root / "materials");
    const auto source_path = secondary_root / "materials" / "expansion.arcmat";
    {
        std::ofstream output(source_path, std::ios::binary | std::ios::trunc);
        output << R"({"version":4,"name":"Expansion"})";
    }

    arc::memory::memory_system memory;
    arc::jobs::job_system jobs(
        {.worker_count = 2, .io_worker_count = 1, .enable_render_thread = false, .memory = &memory});
    arc::io::async_file_service files(jobs);
    asset_manager manager({.project_root = project.root,
                           .asset_root = project.assets,
                           .additional_source_roots = {secondary_root},
                           .cache_root = project.root / ".arc" / "cache",
                           .enable_source_monitor = false},
                          jobs, files, memory);
    arc::framework::runtime_service_registry services;
    arc::framework::runtime_service_context context(services);
    manager.on_start(context);

    const auto secondary = manager.find("DLC/materials/expansion.arcmat");
    REQUIRE(secondary);
    const asset_reference reference{secondary->guid, asset_types::material, "Content/materials/old-expansion.arcmat"};
    const auto resolved = manager.find(reference);
    REQUIRE(resolved);
    CHECK(resolved->guid == secondary->guid);
    CHECK(resolved->source_path == "DLC/materials/expansion.arcmat");

    manager.on_shutdown(context);
}

TEST_CASE("read-only source roots mount built-in assets without allowing source mutation")
{
    using namespace arc::assets;
    temporary_project project;
    const auto builtin_root = std::filesystem::path(project.root.string() + "-builtin");
    std::filesystem::create_directories(builtin_root / "materials");
    const auto source_path = builtin_root / "materials" / "default_phong.arcmat";
    {
        std::ofstream output(source_path, std::ios::binary | std::ios::trunc);
        output << R"({"version":1,"name":"Default Phong"})";
    }
    const auto guid = generate_asset_guid();
    REQUIRE(save_asset_metadata(metadata_path_for(source_path),
                                {.guid = guid, .type = asset_types::material, .importer = importer_ids::material}));

    arc::memory::memory_system memory;
    arc::jobs::job_system jobs(
        {.worker_count = 2, .io_worker_count = 1, .enable_render_thread = false, .memory = &memory});
    arc::io::async_file_service files(jobs);
    asset_manager manager({.project_root = project.root,
                           .asset_root = project.assets,
                           .read_only_source_roots = {builtin_root},
                           .cache_root = project.root / ".arc" / "cache",
                           .enable_source_monitor = false},
                          jobs, files, memory);
    arc::framework::runtime_service_registry services;
    arc::framework::runtime_service_context context(services);
    manager.on_start(context);

    const auto builtin = manager.find("builtin/materials/default_phong.arcmat");
    REQUIRE(builtin);
    REQUIRE(builtin->guid == guid);
    REQUIRE(builtin->read_only);
    const asset_reference builtin_reference{guid, asset_types::material, "builtin/materials/stale-name.arcmat"};
    const auto resolved_builtin = manager.find(builtin_reference);
    REQUIRE(resolved_builtin);
    CHECK(resolved_builtin->source_path == "builtin/materials/default_phong.arcmat");

    const auto loaded = manager.load<source_asset_data>({.reference = builtin_reference}).get();
    REQUIRE(loaded.succeeded());
    const auto moved = manager.move(guid, "assets/materials/copied.arcmat");
    REQUIRE_FALSE(moved.succeeded());
    REQUIRE(moved.error.code == asset_error_code::invalid_request);
    REQUIRE(moved.error.message == "Built-in assets are read-only");
    REQUIRE(std::filesystem::exists(source_path));

    manager.on_shutdown(context);
    std::error_code cleanup_error;
    std::filesystem::remove_all(builtin_root, cleanup_error);
}

TEST_CASE("typed asset loads wait for their prerequisite before becoming runnable")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("pending.arcmat", R"({"version":4,"name":"Pending"})");
    asset_fixture fixture(project, 1);
    asset_reference reference{generate_asset_guid(), asset_types::material, {}};
    bool missing = true;
    SECTION("Missing asset errors remain available") {}
    SECTION("Cold imports finish before typed conversion")
    {
        const auto asset = fixture.manager.find("assets/pending.arcmat");
        REQUIRE(asset);
        reference.guid = asset->guid;
        missing = false;
    }
    std::binary_semaphore entered{0};
    std::binary_semaphore release{0};
    auto blocker = fixture.jobs.submit(
        [&]
        {
            entered.release();
            release.acquire();
        });
    entered.acquire();
    // The underlying result cannot finish on the blocked worker.
    // Its typed continuation must stay off the runnable queue, not enter a nested wait.
    auto pending = fixture.manager.load<source_asset_data>({.reference = reference, .allow_fallback = false});
    const auto status = pending.status();
    release.release();
    blocker.wait();
    CHECK(status == arc::jobs::job_status::waiting_dependencies);
    const auto result = pending.get();
    CHECK(result.succeeded() == !missing);
    if (missing) CHECK(result.error.code == asset_error_code::not_found);
}

TEST_CASE("shader include paths classify as source dependencies")
{
    using namespace arc::assets;

    const auto include = classify_asset_path("assets/shaders/include/arc_math.glsl");
    REQUIRE(include.has_value());
    CHECK(include->first == asset_types::binary_blob);
    CHECK(include->second == importer_ids::binary);

    const auto inc = classify_asset_path("assets/shaders/common.inc");
    REQUIRE(inc.has_value());
    CHECK(inc->first == asset_types::binary_blob);
    CHECK(inc->second == importer_ids::binary);

    const auto entry = classify_asset_path("assets/shaders/default_phong.frag");
    REQUIRE(entry.has_value());
    CHECK(entry->first == asset_types::shader);
    CHECK(entry->second == importer_ids::shader);
}

TEST_CASE("asset manager refreshes authored tags and categories without reimporting source")
{
    using namespace arc::assets;
    temporary_project project;
    project.write("props/bicycle.obj", "o Bicycle\n");

    asset_fixture fixture(project);
    const auto before = fixture.manager.find("assets/props/bicycle.obj");
    REQUIRE(before);

    const auto metadata_path = project.assets / "props/bicycle.obj.arcmeta";
    auto loaded = load_asset_metadata(metadata_path);
    REQUIRE(loaded);
    auto metadata = loaded.value();
    metadata.tags = {"bicycle", "rustic"};
    metadata.categories = {"Vehicle/Bicycle", "Style/Rustic"};
    REQUIRE(save_asset_metadata(metadata_path, metadata));

    const auto scan = fixture.manager.scan();
    REQUIRE(scan.succeeded());

    const auto after = fixture.manager.find(before->guid);
    REQUIRE(after);
    CHECK(after->tags == metadata.tags);
    CHECK(after->categories == metadata.categories);
    CHECK(after->revision > before->revision);
    CHECK(after->state == before->state);
}

TEST_CASE("Android cook target retains platform identity in manifest serialization")
{
    using namespace arc::assets;
    auto android = windows_vulkan_cook_target();
    android.name = "android-arm64-vulkan";
    android.platform = cook_platform::android;
    android.architecture = cook_architecture::arm64;
    android.textures = cook_texture_family::astc;

    const auto windows = windows_vulkan_cook_target();
    CHECK(canonical_cook_target(android) != canonical_cook_target(windows));

    cook_manifest manifest;
    manifest.build_id = "android-platform-round-trip";
    manifest.target = android;
    const auto path = std::filesystem::temp_directory_path() /
                      ("arc-android-target-" + to_string(generate_asset_guid()) + ".arccookmanifest");
    REQUIRE(save_cook_manifest(path, manifest));
    const auto parsed = load_cook_manifest(path);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    REQUIRE(parsed);
    CHECK(parsed.value().target.platform == cook_platform::android);
    CHECK(parsed.value().target.architecture == cook_architecture::arm64);
    CHECK(parsed.value().target.textures == cook_texture_family::astc);
}
