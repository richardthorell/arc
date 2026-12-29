#include <arc/project/runtime_material_iteration.h>
#include "../src/common/runtime_content_iteration.h"

#include <arc/assets/remote_content_cache.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace
{
namespace assets = arc::assets;
namespace project = arc::project;

assets::content_hash hash(std::string_view value)
{
    return assets::hash_bytes(std::as_bytes(std::span(value.data(), value.size())));
}

assets::cook_manifest material_manifest()
{
    assets::cook_manifest result;
    result.build_id = "saved-material-before";
    result.roots = {{1, 1}};
    result.dependency_closure = {{1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}};
    result.bundle_ids = {"Boot"};
    result.dependency_edges = {{{1, 1}, {{1, 2}, {1, 3}}}, {{1, 2}, {{1, 4}, {1, 5}}}};
    result.artifacts = {{.asset = {1, 1},
                         .type = assets::asset_types::scene,
                         .name = "scene",
                         .schema = assets::artifact_schemas::scene,
                         .hash = hash("scene"),
                         .size = 5},
                        {.asset = {1, 2},
                         .type = assets::asset_types::material,
                         .name = "material",
                         .schema = assets::artifact_schemas::material,
                         .hash = hash("material"),
                         .size = 8},
                        {.asset = {1, 3},
                         .type = assets::asset_types::material_instance,
                         .name = "instance",
                         .schema = assets::artifact_schemas::material_instance,
                         .hash = hash("instance"),
                         .size = 8},
                        {.asset = {1, 4},
                         .type = assets::asset_types::shader,
                         .name = "shader",
                         .schema = assets::artifact_schemas::shader,
                         .hash = hash("shader"),
                         .size = 6},
                        {.asset = {1, 5},
                         .type = assets::asset_types::texture_2d,
                         .name = "texture",
                         .schema = assets::artifact_schemas::texture,
                         .hash = hash("texture"),
                         .size = 7}};
    for (auto& artifact : result.artifacts)
        artifact.schema_version = 1;
    return result;
}
} // namespace

TEST_CASE("TOOLS-1 material iteration accepts saved material metadata and instance value changes")
{
    const auto active = material_manifest();
    CHECK(project::validate_material_iteration(active, active));
    auto candidate = active;
    candidate.build_id = "saved-material-after";
    candidate.artifacts[1].hash = hash("new material numeric values");
    candidate.artifacts[1].size = 27;
    candidate.artifacts[2].hash = hash("new instance numeric values");
    candidate.artifacts[2].size = 27;
    std::reverse(candidate.artifacts.begin(), candidate.artifacts.end());
    CHECK(project::validate_material_iteration(active, candidate));
    // Package layout is an implementation detail of the new verified provider.
    for (auto& artifact : candidate.artifacts)
    {
        artifact.chunk = "repacked";
        artifact.offset += 1024;
        artifact.stored_size += 64;
        artifact.compressed = true;
    }
    CHECK(project::validate_material_iteration(active, candidate));
}

TEST_CASE("TOOLS-1 material iteration rejects shader texture scene and schema replacements")
{
    const auto active = material_manifest();
    for (const auto index : {0u, 3u, 4u})
    {
        INFO("artifact index " << index);
        auto candidate = active;
        candidate.artifacts[index].hash = hash("changed non-material payload");
        CHECK_FALSE(project::validate_material_iteration(active, candidate));
        candidate = active;
        ++candidate.artifacts[index].size;
        CHECK_FALSE(project::validate_material_iteration(active, candidate));
    }
    for (std::size_t index = 0; index < active.artifacts.size(); ++index)
    {
        auto candidate = active;
        ++candidate.artifacts[index].schema_version;
        CHECK_FALSE(project::validate_material_iteration(active, candidate));
        candidate = active;
        candidate.artifacts[index].type = assets::asset_types::audio_clip;
        CHECK_FALSE(project::validate_material_iteration(active, candidate));
    }
}

TEST_CASE("TOOLS-1 material iteration rejects dependency and structural changes before mounting")
{
    const auto active = material_manifest();
    auto candidate = active;
    candidate.artifacts.pop_back();
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    candidate.artifacts.front().name = "renamed";
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    candidate.artifacts.front().asset = {99, 99};
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    candidate.roots.push_back({1, 2});
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    candidate.bundle_ids.push_back("Gameplay");
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    candidate.dependency_closure.push_back({1, 6});
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    candidate.dependency_edges[0].dependencies = {{1, 4}, {1, 5}};
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    ++candidate.version;
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
    candidate = active;
    candidate.target.renderer = assets::cook_renderer::metal;
    CHECK_FALSE(project::validate_material_iteration(active, candidate));
}

TEST_CASE("TOOLS-1 material iteration rejects ambiguous or duplicated artifact identities")
{
    const auto valid = material_manifest();
    auto duplicate = valid;
    duplicate.artifacts[2] = duplicate.artifacts[1];
    CHECK_FALSE(project::validate_material_iteration(valid, duplicate));
    CHECK_FALSE(project::validate_material_iteration(duplicate, valid));
    CHECK_FALSE(project::validate_material_iteration(duplicate, duplicate));
    auto renamed_schema = valid;
    renamed_schema.artifacts[1].schema = assets::artifact_schemas::material_instance;
    CHECK_FALSE(project::validate_material_iteration(valid, renamed_schema));
}

namespace
{
arc::io::file_buffer byte_buffer(std::string_view text)
{
    const auto bytes = std::as_bytes(std::span(text.data(), text.size()));
    return {bytes.begin(), bytes.end()};
}

arc::io::file_buffer read_bytes(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    REQUIRE(stream.good());
    const std::string value{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    return byte_buffer(value);
}

struct iteration_fixture
{
    std::filesystem::path root = std::filesystem::temp_directory_path() /
                                 ("arc-material-iteration-" + assets::to_string(assets::generate_asset_guid()));
    assets::derived_data_cache cache{{.root = root / "cache"}};
    arc::jobs::job_system jobs{
        {.worker_count = 2, .run_inline = false, .io_worker_count = 2, .enable_render_thread = false}};
    arc::io::async_file_service files{jobs};
    arc::io::virtual_file_system vfs{jobs};
    assets::cooked_asset_catalog catalog{vfs, arc::io::virtual_path::parse("artifact://iteration").value()};
    assets::asset_guid asset{77, 88};
    assets::remote_content_expectations expected{.project_guid = "11111111-2222-4333-8444-555555555555",
                                                 .engine_version = "0.1.0",
                                                 .base_build_id = "material-iteration",
                                                 .target = {.platform = "windows",
                                                            .architecture = "x86_64",
                                                            .renderer = "vulkan",
                                                            .cook_profile = "windows-x64-vulkan",
                                                            .texture_family = "bc"}};
    assets::remote_content_release initial;
    assets::cook_manifest initial_manifest;
    std::string provider;
    std::map<std::string, arc::io::file_buffer> objects;
    std::atomic<bool> transport_failure{};
    std::atomic<unsigned> fetches{};

    iteration_fixture()
    {
        initial = publish(1, "original", true);
        auto mounted = assets::remote_content_artifact_provider::create(initial, cache, files);
        REQUIRE(mounted);
        initial_manifest = mounted.value()->manifest();
        REQUIRE(catalog.mount_remote_provider(mounted.value(), 100, &provider));
    }

    ~iteration_fixture()
    {
        // Member services outlive every iteration controller and completed read.
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }

    assets::remote_content_object object(const arc::io::file_buffer& bytes, bool cached)
    {
        const auto digest = assets::hash_bytes(bytes);
        const auto text = assets::to_string(digest);
        assets::remote_content_object result{.path = "objects/sha256/" + text, .sha256 = text, .size = bytes.size()};
        objects[result.path] = bytes;
        if (cached)
        {
            const auto added = assets::ingest_verified_remote_object(
                cache, result,
                {.origin = "https://content.example.org", .object_path = result.path, .object_size = result.size},
                {.status = 200, .content_length = std::to_string(bytes.size()), .body = bytes}, {});
            REQUIRE(added.succeeded());
        }
        return result;
    }

    assets::remote_content_release publish(std::uint64_t generation, std::string_view value, bool cached)
    {
        const auto payload = byte_buffer(value);
        assets::cache_error error;
        REQUIRE(cache.put_blob(assets::hash_bytes(payload), payload, error));
        assets::cook_manifest manifest;
        manifest.build_id = expected.base_build_id;
        manifest.target = assets::windows_vulkan_cook_target();
        manifest.roots = {asset};
        manifest.dependency_closure = {asset};
        manifest.artifacts = {{.asset = asset,
                               .type = assets::asset_types::material,
                               .name = "material",
                               .schema = assets::artifact_schemas::material,
                               .schema_version = 1,
                               .hash = assets::hash_bytes(payload),
                               .size = payload.size(),
                               .chunk = "startup"}};
        const auto built = assets::build_asset_packages(std::move(manifest), cache, root / std::to_string(generation));
        REQUIRE(built.succeeded());
        REQUIRE(built.chunks.size() == 1);
        return {.project_guid = expected.project_guid,
                .engine_version = expected.engine_version,
                .base_build_id = expected.base_build_id,
                .target = expected.target,
                .generation = generation,
                .cook_manifest_name = built.manifest_path.filename().string(),
                .cook_manifest = object(read_bytes(built.manifest_path), cached),
                .chunks = {{.name = built.chunks.front().filename().string(),
                            .object = object(read_bytes(built.chunks.front()), cached)}}};
    }

    std::string descriptor(const assets::remote_content_release& release)
    {
        const auto object_json = [](const assets::remote_content_object& value)
        {
            return "\"path\":\"" + value.path + "\",\"sha256\":\"" + value.sha256 +
                   "\",\"size\":" + std::to_string(value.size);
        };
        std::ostringstream json;
        json << "{\"format\":\"arc.remote-content\",\"formatVersion\":1,\"complete\":true," << "\"projectGuid\":\""
             << expected.project_guid << "\",\"engineVersion\":\"0.1.0\"," << "\"baseBuildId\":\""
             << expected.base_build_id << "\","
             << "\"target\":{\"platform\":\"windows\",\"architecture\":\"x86_64\",\"renderer\":\"vulkan\","
             << "\"cookProfile\":\"windows-x64-vulkan\",\"textureFamily\":\"bc\"},"
             << "\"generation\":" << release.generation << ",\"cookManifestName\":\"" << release.cook_manifest_name
             << "\",\"cookManifest\":{" << object_json(release.cook_manifest) << "},\"chunks\":[{\"name\":\""
             << release.chunks.front().name << "\"," << object_json(release.chunks.front().object) << "}]}";
        return json.str();
    }

    std::unique_ptr<project::runtime_content_iteration> controller(const assets::remote_content_release& candidate)
    {
        auto discover = [json = descriptor(candidate)](arc::jobs::job_system& owner,
                                                       arc::http::content_http_release_request,
                                                       arc::http::content_http_limits, arc::jobs::cancellation_token)
        {
            return owner.submit_future(
                {.name = "iteration.discovery.test", .affinity = arc::jobs::job_affinity::io_thread},
                [json]
                {
                    return arc::http::content_http_fetch_result{
                        .response = arc::http::content_http_response{
                            .status = 200, .content_length = std::to_string(json.size()), .body = byte_buffer(json)}};
                });
        };
        auto transfer = [this](arc::jobs::job_system& owner, arc::http::content_http_request request,
                               arc::http::content_http_limits, arc::jobs::cancellation_token)
        {
            return owner.submit_future(
                {.name = "iteration.transfer.test", .affinity = arc::jobs::job_affinity::io_thread},
                [this, request]
                {
                    ++fetches;
                    if (transport_failure.load())
                        return arc::http::content_http_fetch_result{
                            .validation = {.code = arc::http::content_http_error_code::network_failure,
                                           .message = "Simulated disconnection"}};
                    const auto& body = objects.at(request.object_path);
                    return arc::http::content_http_fetch_result{
                        .response = arc::http::content_http_response{
                            .status = 200, .content_length = std::to_string(body.size()), .body = body}};
                });
        };
        return std::make_unique<project::runtime_content_iteration>(
            jobs, files, cache, catalog, "https://content.example.org", arc::http::content_http_limits{}, expected,
            initial, initial_manifest, provider, std::move(discover), std::move(transfer));
    }

    std::string active_bytes()
    {
        auto resolved = catalog.resolve({asset, assets::artifact_schemas::material, "material"});
        REQUIRE(resolved);
        auto loaded = vfs.read_range(resolved.value(), 0, static_cast<std::size_t>(resolved.value().size())).get();
        REQUIRE(loaded);
        return std::string(reinterpret_cast<const char*>(loaded.value().data()), loaded.value().size());
    }
};

void pump(project::runtime_content_iteration& controller, const std::function<project::project_status()>& apply,
          const std::function<bool()>& complete)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!complete() && std::chrono::steady_clock::now() < deadline)
    {
        controller.tick(apply);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(complete());
}
} // namespace

TEST_CASE("TOOLS-1 content iteration commits a verified candidate only after presenter acceptance")
{
    iteration_fixture fixture;
    const auto candidate = fixture.publish(2, "replacement", true);
    auto controller = fixture.controller(candidate);
    unsigned calls{};
    pump(
        *controller,
        [&]
        {
            ++calls;
            CHECK(fixture.active_bytes() == "replacement");
            CHECK(controller->status().active_generation == 1);
            return project::project_status::success();
        },
        [&] { return controller->status().active_generation == 2; });
    CHECK(calls == 1);
    CHECK(fixture.fetches == 0);
    CHECK(controller->status().rejected_generations == 0);
    CHECK(fixture.active_bytes() == "replacement");
}

TEST_CASE("TOOLS-1 content iteration restores the previous provider on presenter rejection or exception")
{
    for (bool throwing : {false, true})
    {
        iteration_fixture fixture;
        auto controller = fixture.controller(fixture.publish(2, "rejected", true));
        unsigned calls{};
        pump(
            *controller,
            [&]() -> project::project_status
            {
                ++calls;
                CHECK(fixture.active_bytes() == "rejected");
                if (throwing) throw std::runtime_error("Presenter threw while validating");
                return project::project_status::failure({.message = "Presenter rejected candidate"});
            },
            [&] { return controller->status().rejected_generations == 1; });
        CHECK(calls == 1);
        CHECK(controller->status().active_generation == 1);
        CHECK(controller->status().attempted_generation == 2);
        CHECK_FALSE(controller->status().acquiring);
        CHECK(fixture.active_bytes() == "original");
        const auto record = fixture.catalog.database().query(fixture.asset, assets::asset_types::material);
        REQUIRE(record);
        CHECK(record->active_provider == fixture.provider);
    }
}

TEST_CASE("TOOLS-1 interrupted content transfer retains the current provider and retries the saved generation")
{
    iteration_fixture fixture;
    const auto candidate = fixture.publish(2, "recovered", false);
    fixture.transport_failure = true;
    auto controller = fixture.controller(candidate);
    unsigned calls{};
    const auto apply = [&]
    {
        ++calls;
        return project::project_status::success();
    };
    pump(*controller, apply,
         [&]
         {
             return fixture.fetches > 0 && !controller->status().acquiring &&
                    controller->status().message.find("transfer failed") != std::string::npos;
         });
    CHECK(calls == 0);
    CHECK(controller->status().active_generation == 1);
    CHECK(controller->status().attempted_generation == 1);
    CHECK(controller->status().rejected_generations == 0);
    CHECK(fixture.active_bytes() == "original");
    fixture.transport_failure = false;
    pump(*controller, apply, [&] { return controller->status().active_generation == 2; });
    CHECK(calls == 1);
    CHECK(fixture.active_bytes() == "recovered");
}
