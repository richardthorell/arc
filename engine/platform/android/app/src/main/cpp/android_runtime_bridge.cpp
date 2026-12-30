#include "android_runtime_bridge.h"
#include <arc/project/runtime_light_resources.h>
#include "android_apk_provider.h"

#include <arc/diagnostics/log.h>
#include <arc/framework/capabilities.h>
#include <arc/scene/runtime_scene.h>
#include <arc/render/mesh_artifact.h>
#include <arc/render/cooked_material.h>
#include <arc/render/cooked_texture.h>

#include <filesystem>
#include <string>
#include <set>
#include <vector>
#include <utility>

namespace arc::platform::android
{
namespace
{
constexpr auto package_root = "package://runtime";

using decoded_result = arc::core::result<std::vector<decoded_scene_mesh_resources>, std::string>;

/** Pure CPU payload preparation. The session enforces active-provider authority
 * and resolves each GUID through the packaged catalog, never an APK path hint.
 * No ECS handles or renderer resources are modified on a partial failure.
 */
decoded_result decode_scene_resources(arc::project::runtime_catalog_session& catalog,
                                      const arc::scene::cooked_scene_mesh_bindings& bindings)
{
    namespace assets = arc::assets;
    namespace render = arc::render;
    std::vector<decoded_scene_mesh_resources> decoded;
    decoded.reserve(bindings.size());

    for (const auto& binding : bindings)
    {
        const auto owner = assets::to_string(binding.source.guid);
        if (!binding.source.resolved())
            return decoded_result::failure("Scene mesh binding has no authored source GUID");

        auto mesh_bytes = catalog.read_active_artifact(binding.source.guid, binding.source.expected_type,
                                                       assets::artifact_schemas::mesh);
        if (!mesh_bytes) return decoded_result::failure("Mesh " + owner + ": " + mesh_bytes.error().message);
        auto mesh = render::decode_conventional_mesh_artifact(mesh_bytes.value(), binding.subresource);
        if (!mesh) return decoded_result::failure("Mesh " + owner + ": " + mesh.error());

        decoded_scene_mesh_resources resources;
        resources.entity = binding.entity;
        resources.mesh = std::move(mesh).value().mesh;

        if (binding.material.resolved())
        {
            const auto material_guid = binding.material.guid;
            const auto instance_type = binding.material.expected_type == assets::asset_types::material_instance;
            if (!instance_type && binding.material.expected_type != assets::asset_types::material)
                return decoded_result::failure("Unsupported cooked scene material asset type");

            assets::asset_guid shader_guid = material_guid;
            if (instance_type)
            {
                auto instance_bytes = catalog.read_active_artifact(
                    material_guid, assets::asset_types::material_instance, assets::artifact_schemas::material_instance);
                if (!instance_bytes)
                    return decoded_result::failure("Material Instance " + assets::to_string(material_guid) + ": " +
                                                   instance_bytes.error().message);
                auto instance = render::decode_cooked_material_instance_values(instance_bytes.value());
                if (!instance)
                    return decoded_result::failure("Material Instance " + assets::to_string(material_guid) + ": " +
                                                   instance.error());
                shader_guid = instance.value().parent;
                resources.instance = std::move(instance).value();
                resources.material = resources.instance->parent_material;
            }
            else
            {
                auto material_bytes = catalog.read_active_artifact(material_guid, assets::asset_types::material,
                                                                   assets::artifact_schemas::material);
                if (!material_bytes)
                    return decoded_result::failure("Material " + assets::to_string(material_guid) + ": " +
                                                   material_bytes.error().message);
                auto material = render::decode_cooked_material_metadata(material_bytes.value());
                if (!material)
                    return decoded_result::failure("Material " + assets::to_string(material_guid) + ": " +
                                                   material.error());
                resources.material = std::move(material).value();
            }
            resources.material_guid = material_guid;
            resources.shader_material_guid = shader_guid;

            // Parent-reuse instances reference their parent's cooked shader and
            // texture artifacts. The instance GUID remains the renderer's
            // deduplication identity, so distinct value sets never alias.
            auto manifest_bytes = catalog.read_active_artifact(shader_guid, assets::asset_types::material,
                                                               assets::artifact_schemas::material_textures);
            if (!manifest_bytes)
                return decoded_result::failure("Material texture manifest " + assets::to_string(shader_guid) + ": " +
                                               manifest_bytes.error().message);
            auto manifest = render::decode_cooked_material_texture_manifest(manifest_bytes.value());
            if (!manifest)
                return decoded_result::failure("Material texture manifest " + assets::to_string(shader_guid) + ": " +
                                               manifest.error());
            if (manifest.value().material != resources.material->compiled.package)
                return decoded_result::failure("Cooked material texture manifest has a different program identity");
            resources.material_textures = std::move(manifest).value();

            // Material pass shader artifacts are additional representations of
            // the same authored material GUID, not separate shader asset GUIDs.
            const auto material_record = catalog.catalog().database().query(shader_guid, assets::asset_types::material);
            if (!material_record) return decoded_result::failure("Cooked material is missing from the active catalog");
            for (const auto& representation : material_record->representations)
            {
                if (representation.provider_id != material_record->active_provider) continue;
                const auto locator = arc::io::virtual_path::parse(representation.locator_hint);
                if (!locator) continue;
                const auto address = assets::parse_cooked_artifact_virtual_path(locator.value());
                const bool shader_schema =
                    address && address->asset == shader_guid && address->schema == assets::artifact_schemas::shader;
                if (!shader_schema || address->name != representation.name ||
                    representation.name.ends_with(".coat-neutral"))
                    continue;
                auto bytes = catalog.read_active_artifact(shader_guid, assets::asset_types::material,
                                                          assets::artifact_schemas::shader, representation.name);
                if (!bytes)
                    return decoded_result::failure("Material shader " + representation.name + ": " +
                                                   bytes.error().message);
                auto shader = render::deserialize_shader_package(bytes.value());
                if (!shader)
                    return decoded_result::failure("Material shader " + representation.name + ": " +
                                                   shader.error().message);
                render::cooked_material_shader cooked_shader;
                cooked_shader.artifact_name = representation.name;
                cooked_shader.package = std::move(shader).value();
                resources.material_shaders.push_back(std::move(cooked_shader));
            }

            // Load exactly the GUIDs referenced by the stable, compiled slot
            // manifest; the dependency enumeration order is not a texture ABI.
            std::set<assets::asset_guid> visited_textures;
            for (const auto& texture_binding : resources.material_textures->textures)
            {
                const auto dependency = texture_binding.asset;
                if (!dependency.valid() || !visited_textures.insert(dependency).second) continue;
                const auto record = catalog.catalog().database().query(dependency, assets::asset_types::texture_2d);
                if (!record)
                    return decoded_result::failure("Cooked material texture GUID is absent from active catalog");
                auto texture_bytes = catalog.read_active_artifact(dependency, assets::asset_types::texture_2d,
                                                                  assets::artifact_schemas::texture);
                if (!texture_bytes)
                    return decoded_result::failure("Texture " + assets::to_string(dependency) + ": " +
                                                   texture_bytes.error().message);
                auto texture = render::decode_cooked_texture_data(texture_bytes.value());
                if (!texture)
                    return decoded_result::failure("Texture " + assets::to_string(dependency) + ": " + texture.error());
                resources.textures.emplace_back(dependency, std::move(texture).value());
            }
        }
        decoded.push_back(std::move(resources));
    }
    return decoded_result::success(std::move(decoded));
}
} // namespace

android_runtime_bridge::android_runtime_bridge(const package_asset_source& assets, const char* storage_path)
    : assets_(assets), jobs_(arc::jobs::job_system_config{.worker_count = 1, .io_worker_count = 1}), vfs_(jobs_),
      writable_storage_(storage_path ? std::filesystem::path(storage_path).lexically_normal() : std::filesystem::path{})
{
}

android_runtime_bridge::~android_runtime_bridge()
{
    decoded_resources_.clear();
    decoded_light_resources_.clear();
    scene_.reset();
    mesh_bindings_.clear();
    catalog_.reset();
    boot_.reset();
    if (mount_)
    {
        auto result = vfs_.unmount(mount_);
        if (!result) arc::diagnostics::warn("Android", "Could not unmount APK distribution");
    }
    provider_.reset();
    jobs_.shutdown(arc::jobs::job_shutdown_mode::drain);
}

bool android_runtime_bridge::boot(std::string_view project_guid, arc::project::runtime_content_options trusted_content)
{
    if (catalog_) return true;
    if (!assets_.available() || writable_storage_.empty() || !writable_storage_.is_absolute())
    {
        arc::diagnostics::error("Android", "Missing APK asset provider or app-private writable storage");
        return false;
    }

    auto root = arc::io::virtual_path::parse(package_root);
    if (!root)
    {
        arc::diagnostics::error("Android", "Invalid ARC package mount root");
        return false;
    }

    if (!mount_)
    {
        provider_ = std::make_shared<android_apk_provider>(jobs_, assets_);
        auto mounted = vfs_.mount({.root = root.value(), .provider = provider_, .debug_name = "Android APK assets"});
        if (!mounted)
        {
            arc::diagnostics::error("Android", mounted.error().message);
            provider_.reset();
            return false;
        }
        mount_ = mounted.value();
    }

    arc::project::runtime_boot_request request;
    request.role = arc::project::runtime_launch_role::client;
    request.content.trusted_launch = std::move(trusted_content);
    request.host.distribution = {.kind = arc::project::runtime_distribution_location_kind::mounted_vfs,
                                 .files = &vfs_,
                                 .virtual_root = root.value()};
    request.host.writable_storage_root = writable_storage_;
    request.host.capabilities = {.family = arc::framework::platform_family::android,
                                 .form_factor = arc::framework::device_form_factor::handheld,
                                 .window_system = true,
                                 .high_dpi = true,
                                 .dynamic_libraries = true,
                                 .persistent_local_storage = true,
                                 .native_package_assets = true};
    request.expected.engine_version = ARC_ANDROID_ENGINE_VERSION;
    request.expected.sdk_version = ARC_ANDROID_SDK_VERSION;
    request.expected.architecture = "arm64";
    request.expected.renderer = "vulkan";
    request.expected.configuration = ARC_ANDROID_BUILD_CONFIGURATION;
    request.expected.target_id = "android-arm64-vulkan";
    request.expected.project_guid = std::string(project_guid);

    auto discovered = arc::project::discover_runtime_boot(std::move(request));
    if (!discovered)
    {
        const auto& failure = discovered.error();
        arc::diagnostics::error("Android", "Packaged runtime boot failed:");
        arc::diagnostics::error("Android", failure.field);
        arc::diagnostics::error("Android", failure.message);
        return false;
    }
    boot_ = std::make_unique<arc::project::runtime_boot_context>(std::move(discovered).value());
    arc::diagnostics::info("Android", "ARC packaged distribution manifest verified");
    // C9.3 validates selection only. Never claim remote-only content is
    // available by silently materializing a different APK scene.
    if (boot_->content.mode == arc::project::runtime_content_mode::remote)
    {
        arc::diagnostics::error("Android", "Remote-only content startup awaits verified C9.4/6 activation");
        boot_.reset();
        return false;
    }
    arc::diagnostics::info("Android", "ARC content selection: " +
                                          std::string(arc::project::runtime_content_mode_name(boot_->content.mode)) +
                                          " (currently packaged content)");
    auto mounted_catalog = arc::project::bootstrap_runtime_catalog({.boot = *boot_, .files = vfs_});
    if (!mounted_catalog)
    {
        const auto& failure = mounted_catalog.error();
        arc::diagnostics::error("Android", "Packaged cooked catalog bootstrap failed:");
        arc::diagnostics::error("Android", failure.field);
        arc::diagnostics::error("Android", failure.message);
        boot_.reset();
        return false;
    }
    catalog_ = std::move(mounted_catalog).value();
    arc::diagnostics::info("Android", "ARC cooked startup catalog mounted");
    if (catalog_->startup_scenes().empty())
    {
        arc::diagnostics::warn("Android", "Distribution has no startup scene");
        return true;
    }

    const auto guid = catalog_->startup_scenes().front();
    constexpr auto type = arc::assets::asset_types::scene;
    constexpr auto schema = arc::assets::artifact_schemas::scene;
    auto bytes = catalog_->read_active_artifact(guid, type, schema);
    if (!bytes)
    {
        arc::diagnostics::error("Android", "Cannot load active cooked startup scene: " + bytes.error().message);
        catalog_.reset();
        boot_.reset();
        return false;
    }
    auto next = std::make_unique<arc::ecs::world>();
    arc::scene::cooked_scene_mesh_bindings next_bindings;
    const auto failure = arc::scene::materialize_cooked_scene(*next, bytes.value(), &next_bindings);
    if (!failure.empty())
    {
        arc::diagnostics::error("Android", failure);
        catalog_.reset();
        boot_.reset();
        return false;
    }
    auto next_resources = decode_scene_resources(*catalog_, next_bindings);
    if (!next_resources)
    {
        arc::diagnostics::error("Android", "Cooked startup resource decoding failed: " + next_resources.error());
        catalog_.reset();
        boot_.reset();
        return false;
    }
    scene_ = std::move(next);
    auto light_resources = arc::project::decode_cooked_light_assets(*catalog_, *scene_);
    if (!light_resources)
    {
        arc::diagnostics::error("Android", "Cooked light asset decoding failed: " + light_resources.error());
        scene_.reset();
        catalog_.reset();
        boot_.reset();
        return false;
    }
    decoded_light_resources_ = std::move(light_resources).value();
    mesh_bindings_ = std::move(next_bindings);
    decoded_resources_ = std::move(next_resources).value();
    arc::diagnostics::info("Android", "Cooked startup scene materialized into ECS world");
    arc::diagnostics::info("Android", "Cooked startup mesh/material/texture CPU resources decoded");
    return true;
}
} // namespace arc::platform::android
