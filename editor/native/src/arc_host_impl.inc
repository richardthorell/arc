#include <arc/editor/arc_host.h>

#include <arc/diagnostics/diagnostics.h>
#include <arc/editor/editor_defaults.h>
#include <arc/editor/editor_gizmo.h>
#include <arc/editor/editor_history.h>
#include <arc/editor/editor_interaction.h>
#include <arc/editor/editor_state.h>
#include <arc/editor/material_preview.h>
#include <arc/editor/material_preview_realizer.h>
#include <arc/editor/texture_preview_realizer.h>
#include <arc/editor/prefab_document.h>
#include <arc/editor/procedural_mesh.h>
#include <arc/editor/scene_document.h>
#include <arc/editor/terrain_heightmap_io.h>
#include <arc/editor/viewport_render_stats.h>
#include "flow_play_runtime.h"
#include "project_module_loader.h"
#include <arc/editor/world_environment_host.h>
#include <arc/assets/assets.h>
#include <arc/assets/cook.h>
#include <arc/geometric/box.h>
#include <arc/framework/framework.h>
#include <arc/io/virtual_file_system.h>
#include <arc/project/project.h>
#include <arc/render/render.h>
#include <arc/render/primitives.h>
#include <arc/render_tools/render_tools.h>
#include <arc/scene/scene.h>
#include <arc/water/water.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

#if defined(_WIN32)
#define NOMINMAX
#include <Windows.h>
#endif

namespace arc::editor
{
namespace
{
constexpr std::string_view mesh_assignment_prefix = "__arc_mesh__/";
constexpr std::string_view primitive_assignment_prefix = "__arc_primitive__/";
constexpr std::string_view primitive_parameter_prefix = "__arc_primitive_parameter__/";
constexpr std::string_view primitive_mesh_uri_prefix = "arc://primitive/";
constexpr std::string_view material_preview_viewport_prefix = "asset-preview-material-";
constexpr std::string_view shader_preview_viewport_prefix = "asset-preview-shader-";
constexpr std::string_view model_preview_viewport_prefix = "asset-preview-model-";
constexpr std::string_view texture_preview_viewport_prefix = "asset-preview-texture-";

enum class asset_preview_kind : std::uint8_t
{
    none,
    material,
    shader,
    model,
    texture
};

struct asset_preview_identity
{
    asset_preview_kind kind{asset_preview_kind::none};
    assets::asset_guid guid{};
};

std::string primitive_mesh_uri(std::string_view name)
{
    std::string token{name};
    std::transform(token.begin(), token.end(), token.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return std::string{primitive_mesh_uri_prefix} + token;
}

std::string normalized_viewport_id(std::string_view viewport_id)
{
    return viewport_id.empty() ? "viewport-1" : std::string{viewport_id};
}

asset_preview_identity asset_preview_from_viewport_id(std::string_view viewport_id)
{
    asset_preview_identity result;
    std::string_view guid_text;
    if (viewport_id.starts_with(material_preview_viewport_prefix))
    {
        result.kind = asset_preview_kind::material;
        guid_text = viewport_id.substr(material_preview_viewport_prefix.size());
    }
    else if (viewport_id.starts_with(shader_preview_viewport_prefix))
    {
        result.kind = asset_preview_kind::shader;
        guid_text = viewport_id.substr(shader_preview_viewport_prefix.size());
    }
    else if (viewport_id.starts_with(model_preview_viewport_prefix))
    {
        result.kind = asset_preview_kind::model;
        guid_text = viewport_id.substr(model_preview_viewport_prefix.size());
    }
    else if (viewport_id.starts_with(texture_preview_viewport_prefix))
    {
        result.kind = asset_preview_kind::texture;
        guid_text = viewport_id.substr(texture_preview_viewport_prefix.size());
    }
    else
    {
        return result;
    }

    if (const auto instance = guid_text.find('~'); instance != std::string_view::npos)
        guid_text = guid_text.substr(0, instance);
    if (const auto guid = assets::parse_asset_guid(guid_text)) result.guid = *guid;
    return result;
}

const char* asset_preview_kind_name(asset_preview_kind kind) noexcept
{
    switch (kind)
    {
        case asset_preview_kind::material:
            return "material";
        case asset_preview_kind::shader:
            return "shader";
        case asset_preview_kind::model:
            return "model";
        case asset_preview_kind::texture:
            return "texture";
        case asset_preview_kind::none:
            break;
    }
    return "none";
}
} // namespace

struct viewport_surface_registry
{
    struct surface_state
    {
        host_viewport_request options;
        std::chrono::steady_clock::time_point last_request_time{};
        double fps{};
        double frame_time_ms{};
        std::uint32_t draw_calls{};
        std::uint64_t local_frame_index{};
        bool submitted{};

        asset_preview_kind preview_kind{asset_preview_kind::none};
        assets::asset_guid preview_guid{};
        std::unique_ptr<editor_scene_state> preview_scene;
        editor_camera_controller preview_camera;
        ecs::entity preview_entity{};
        render::mesh_handle preview_mesh{};
        render::material_handle preview_material{};
        render::texture_handle preview_texture{};
        render::texture_handle preview_checker_texture{};
        std::uint32_t preview_texture_mip{};
        bool preview_texture_channel_r{true};
        bool preview_texture_channel_g{true};
        bool preview_texture_channel_b{true};
        bool preview_texture_channel_a{true};
        float preview_texture_exposure{};
        float preview_texture_zoom{1.0f};
        bool preview_texture_nearest{};
        std::uint64_t preview_material_generation{};
        std::uint64_t preview_live_material_generation{};
        std::uint64_t preview_asset_generation{};
        editor_primitive_type preview_primitive_type{editor_primitive_type::sphere};
        bool preview_auto_rotate{true};
        float preview_rotation_radians{};
        std::chrono::steady_clock::time_point preview_rotation_time{};
        bool preview_material_ready{};
        bool preview_ready{};
        std::string preview_error;
    };

    struct live_material_preview
    {
        material_preview_descriptor_result realized;
        std::uint64_t generation{};
    };

    viewport_surface_registry()
    {
        (void)ensure("viewport-1");
    }

    surface_state* find(std::string_view viewport_id)
    {
        const auto found = surfaces.find(normalized_viewport_id(viewport_id));
        return found == surfaces.end() ? nullptr : &found->second;
    }

    const surface_state* find(std::string_view viewport_id) const
    {
        const auto found = surfaces.find(normalized_viewport_id(viewport_id));
        return found == surfaces.end() ? nullptr : &found->second;
    }

    surface_state& ensure(std::string_view viewport_id)
    {
        const auto id = normalized_viewport_id(viewport_id);
        auto [found, inserted] = surfaces.try_emplace(id);
        if (inserted)
        {
            auto& surface = found->second;
            surface.options.viewport_id = id;
            const auto preview = asset_preview_from_viewport_id(id);
            surface.preview_kind = preview.kind;
            surface.preview_guid = preview.guid;
            if (surface.preview_kind != asset_preview_kind::none)
            {
                surface.options.overlay = host_overlay_mode::none;
                surface.options.grid = false;
                surface.options.shadows = surface.preview_kind != asset_preview_kind::texture;
                surface.options.realtime = true;
                surface.options.environment.sky = surface.preview_kind != asset_preview_kind::texture;
                surface.options.environment.fog = false;
                surface.options.environment.terrain = false;
                surface.options.environment.water = false;
                surface.options.environment.vegetation = false;
                surface.options.environment.decals = false;
            }
        }
        return found->second;
    }

    surface_state& primary()
    {
        return ensure("viewport-1");
    }

    std::unordered_map<std::string, surface_state> surfaces;
    std::unordered_map<assets::asset_guid, live_material_preview, assets::asset_guid_hash> live_material_previews;
    std::optional<std::string> pending_pick_surface;
    std::uint64_t next_renderer_frame_index{};
    std::uint64_t next_live_material_generation{};
};

namespace
{
template <class Variant> std::optional<std::string> viewport_id_from(const Variant& payload)
{
    return std::visit(
        [](const auto& value) -> std::optional<std::string>
        {
            if constexpr (requires { value.viewport_id; })
                return normalized_viewport_id(value.viewport_id);
            else
                return std::nullopt;
        },
        payload);
}

bool creates_viewport_surface(const host_command_payload& payload)
{
    return std::holds_alternative<host_viewport_attach_command>(payload) ||
           std::holds_alternative<host_viewport_create_command>(payload);
}

template <class HostState>
void activate_viewport_surface(HostState& host, const viewport_surface_registry::surface_state& surface)
{
    host.active_viewport_id = surface.options.viewport_id;
    host.viewport_options = surface.options;
    host.viewport_fps = surface.fps;
    host.viewport_frame_ms = surface.frame_time_ms;
    host.viewport_draw_calls = surface.draw_calls;
    host.viewport_submitted = surface.submitted;
}

template <class HostState>
void capture_viewport_surface(const HostState& host, viewport_surface_registry::surface_state& surface)
{
    const auto id = surface.options.viewport_id;
    surface.options = host.viewport_options;
    surface.options.viewport_id = id;
    surface.frame_time_ms = host.viewport_frame_ms;
    surface.draw_calls = host.viewport_draw_calls;
    surface.submitted = host.viewport_submitted;
}
} // namespace
} // namespace arc::editor

// Keep the existing host implementation intact while adding narrow editor-only
// mesh assignment and viewport telemetry paths. Base entry points are renamed
// so public wrappers can extend the protocol without duplicating host logic.
#define execute execute_base
#define open_project open_project_base
#define query(...) query_base(__VA_ARGS__)
#define request_viewport request_viewport_base
#define has_material                                                                                                   \
    has_material = mesh_renderer.material.valid();                                                                     \
    snapshot.has_mesh = mesh_renderer.mesh.valid();                                                                    \
    if (const auto* arc_mesh_binding = find_asset_binding(state, entity_guid_of(state, entity)); arc_mesh_binding)     \
    {                                                                                                                  \
        if (arc_mesh_binding->source_kind == "primitive" && !arc_mesh_binding->subresource.empty())                    \
        {                                                                                                              \
            snapshot.asset_backed_mesh = false;                                                                        \
            snapshot.mesh_name = arc_mesh_binding->subresource;                                                        \
            snapshot.mesh_path = arc::editor::primitive_mesh_uri(arc_mesh_binding->subresource);                       \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            snapshot.asset_backed_mesh =                                                                               \
                arc_mesh_binding->source.guid.valid() || !arc_mesh_binding->source.path_hint.empty();                  \
            if (!arc_mesh_binding->source.path_hint.empty())                                                           \
            {                                                                                                          \
                auto arc_mesh_path = std::filesystem::path{arc_mesh_binding->source.path_hint};                        \
                if (arc_mesh_path.is_absolute()) arc_mesh_path = arc_mesh_path.lexically_relative(project_root);       \
                snapshot.mesh_path = arc::assets::normalize_asset_path(arc_mesh_path);                                 \
            }                                                                                                          \
            snapshot.mesh_name = !arc_mesh_binding->subresource.empty()                                                \
                                     ? arc_mesh_binding->subresource                                                   \
                                     : std::filesystem::path{snapshot.mesh_path}.stem().string();                      \
        }                                                                                                              \
    }                                                                                                                  \
    snapshot.has_material
#include "arc_host_base.inc"
#undef has_material
#undef request_viewport
#undef query
#undef open_project
#undef execute

namespace arc::editor
{
namespace
{
struct primitive_parameter_assignment
{
    std::string parameter;
    double value{};
};

std::optional<std::filesystem::path> mesh_assignment_path(const host_set_entity_material_command& command)
{
    const std::string encoded = command.path.generic_string();
    if (!encoded.starts_with(mesh_assignment_prefix)) return std::nullopt;
    const std::string reference = encoded.substr(mesh_assignment_prefix.size());
    return reference.empty() ? std::nullopt : std::optional<std::filesystem::path>{reference};
}

std::optional<editor_primitive_type> primitive_assignment_type(const host_set_entity_material_command& command)
{
    const std::string encoded = command.path.generic_string();
    if (!encoded.starts_with(primitive_assignment_prefix)) return std::nullopt;
    return procedural_mesh_type_from_token(encoded.substr(primitive_assignment_prefix.size()));
}

std::optional<primitive_parameter_assignment>
primitive_parameter_assignment_from(const host_set_entity_material_command& command)
{
    const std::string encoded = command.path.generic_string();
    if (!encoded.starts_with(primitive_parameter_prefix)) return std::nullopt;
    const std::string_view payload{encoded.data() + primitive_parameter_prefix.size(),
                                   encoded.size() - primitive_parameter_prefix.size()};
    const auto separator = payload.find('/');
    if (separator == std::string_view::npos || separator == 0 || separator + 1 >= payload.size()) return std::nullopt;

    try
    {
        std::size_t consumed{};
        const std::string value_text{payload.substr(separator + 1)};
        const double value = std::stod(value_text, &consumed);
        if (consumed != value_text.size() || !std::isfinite(value)) return std::nullopt;
        return primitive_parameter_assignment{std::string{payload.substr(0, separator)}, value};
    }
    catch (...)
    {
        return std::nullopt;
    }
}

bool primitive_create_command(const host_command_payload& payload)
{
    const auto* create = std::get_if<host_create_entity_command>(&payload);
    if (!create) return false;
    switch (create->kind)
    {
        case host_create_entity_kind::plane:
        case host_create_entity_kind::cube:
        case host_create_entity_kind::sphere:
        case host_create_entity_kind::cylinder:
        case host_create_entity_kind::cone:
        case host_create_entity_kind::capsule:
            return true;
        default:
            return false;
    }
}

bool should_synchronize_procedural_meshes(const host_command_payload& payload)
{
    return primitive_create_command(payload) || std::holds_alternative<host_open_project_command>(payload) ||
           std::holds_alternative<host_open_scene_command>(payload) ||
           std::holds_alternative<host_open_recovery_scene_command>(payload) ||
           std::holds_alternative<host_duplicate_entity_command>(payload) ||
           std::holds_alternative<host_instantiate_prefab_command>(payload) ||
           std::holds_alternative<host_revert_prefab_command>(payload) ||
           std::holds_alternative<host_history_undo_command>(payload) ||
           std::holds_alternative<host_history_redo_command>(payload) ||
           std::holds_alternative<host_history_cancel_transaction_command>(payload) ||
           std::holds_alternative<host_runtime_restore_snapshot_command>(payload);
}

geometric::box3f assigned_mesh_bounds(const render::mesh_data& mesh)
{
    if (mesh.vertices.empty())
        return geometric::box3f{geometric::point3f{-0.5f, -0.5f, -0.5f}, geometric::point3f{0.5f, 0.5f, 0.5f}};

    math::vector3f minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                           std::numeric_limits<float>::max()};
    math::vector3f maximum{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                           std::numeric_limits<float>::lowest()};
    for (const auto& vertex : mesh.vertices)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            minimum[axis] = std::min(minimum[axis], vertex.position[axis]);
            maximum[axis] = std::max(maximum[axis], vertex.position[axis]);
        }
    }
    return geometric::box3f{geometric::point3f{minimum}, geometric::point3f{maximum}};
}

std::optional<editor_primitive_type> material_preview_primitive_type(std::string_view token)
{
    if (token == "sphere") return editor_primitive_type::sphere;
    if (token == "cube") return editor_primitive_type::cube;
    if (token == "pill" || token == "capsule") return editor_primitive_type::capsule;
    return std::nullopt;
}

std::string_view material_preview_primitive_token(editor_primitive_type type) noexcept
{
    switch (type)
    {
        case editor_primitive_type::cube:
            return "cube";
        case editor_primitive_type::capsule:
            return "pill";
        default:
            return "sphere";
    }
}

render::mesh_data make_material_preview_mesh(editor_primitive_type type)
{
    switch (type)
    {
        case editor_primitive_type::cube:
            return render::make_cube_mesh(1.0f);
        case editor_primitive_type::capsule:
            return render::make_capsule_mesh(0.5f, 1.0f, 32, 8);
        default:
            return render::make_uv_sphere_mesh(0.5f, 32, 16);
    }
}

bool replace_material_preview_mesh(viewport_surface_registry::surface_state& surface, render::renderer& renderer,
                                   editor_primitive_type type)
{
    if (!surface.preview_scene || !surface.preview_scene->scene.alive(surface.preview_entity)) return false;
    auto* mesh_renderer = surface.preview_scene->scene.try_get<scene::mesh_renderer_component>(surface.preview_entity);
    auto* bounds = surface.preview_scene->scene.try_get<scene::bounds_component>(surface.preview_entity);
    if (!mesh_renderer || !bounds) return false;

    auto mesh = make_material_preview_mesh(type);
    const auto local_bounds = assigned_mesh_bounds(mesh);
    const auto replacement = renderer.create_mesh(mesh);
    if (!replacement.valid()) return false;

    const auto previous = mesh_renderer->mesh;
    mesh_renderer->mesh = replacement;
    bounds->local_bounds = local_bounds;
    bounds->world_bounds = local_bounds;
    bounds->dirty = true;
    if (auto* name = surface.preview_scene->scene.try_get<scene::name_component>(surface.preview_entity))
        name->value = "Asset Preview " + std::string{primitive_type_name(type)};

    surface.preview_mesh = replacement;
    surface.preview_primitive_type = type;
    if (previous.valid()) (void)renderer.destroy_mesh(previous);
    return true;
}

template <class HostState>
bool refresh_asset_preview_material(HostState& host, viewport_surface_registry::surface_state& surface)
{
    if (surface.preview_kind != asset_preview_kind::material || !surface.preview_scene) return true;
    if (!surface.preview_guid.valid())
    {
        surface.preview_error = "Material preview viewport has an invalid asset GUID";
        return false;
    }
    if (!host.asset_registry)
    {
        surface.preview_error = "Material preview is waiting for the project asset registry";
        return false;
    }
    if (!host.renderer)
    {
        surface.preview_error = "Material preview renderer is unavailable";
        return false;
    }

    const auto asset = host.asset_registry->find(surface.preview_guid);
    if (!asset)
    {
        surface.preview_error = "Material preview asset is not registered";
        return false;
    }
    if (asset->type != assets::asset_types::material)
    {
        surface.preview_error = "Material preview GUID does not reference a material asset";
        return false;
    }

    const auto generation = asset->generation;
    if (surface.preview_material.valid() && generation == surface.preview_material_generation) return true;

    const host_asset_reference reference{.guid = assets::to_string(asset->guid),
                                         .expected_type = assets::to_string(asset->type),
                                         .path_hint = assets::normalize_asset_path(asset->source_path)};
    const auto resolved =
        resolve_editor_asset(host.assets, host.asset_registry.get(), host.project.root, reference);
    if (!resolved || !is_material_asset_path(resolved->path))
    {
        surface.preview_error =
            "Material preview source path could not be resolved: " + asset->source_path.generic_string();
        return false;
    }

    arc::diagnostics::info(
        "editor.materials",
        "[material-flow] realizing material preview guid=" + assets::to_string(surface.preview_guid) +
            " generation=" + std::to_string(generation) + " path=" + resolved->path.generic_string());
    auto realized = load_material_preview_descriptor(resolved->path);
    if (realized.succeeded && host.renderer)
        resolve_material_runtime_textures(host.scene.material_library, *host.renderer, resolved->asset_root,
                                          resolved->path, realized.texture_sources, realized.material);
    if (!realized.succeeded)
    {
        surface.preview_error = realized.message.empty() ? "Material preview realization failed" : realized.message;
        arc::diagnostics::warn("editor.materials", "[material-flow] material preview realization failed guid=" +
                                                       assets::to_string(surface.preview_guid) +
                                                       " error=" + surface.preview_error);
        return false;
    }

    bool uploaded{};
    if (surface.preview_material.valid())
        uploaded = host.renderer->update_material(surface.preview_material, std::move(realized.material));
    if (!uploaded)
    {
        surface.preview_material = host.renderer->create_material(std::move(realized.material));
        uploaded = surface.preview_material.valid();
    }
    if (!uploaded)
    {
        surface.preview_error = "Renderer could not realize the material preview resource";
        return false;
    }

    auto* mesh_renderer = surface.preview_scene->scene.try_get<scene::mesh_renderer_component>(surface.preview_entity);
    if (!mesh_renderer)
    {
        surface.preview_error = "Material preview mesh has no mesh renderer";
        return false;
    }
    mesh_renderer->material = surface.preview_material;
    surface.preview_material_generation = generation;
    surface.preview_material_ready = true;
    surface.preview_ready = false;
    surface.preview_error.clear();

    arc::diagnostics::info("editor.materials",
                           "[material-flow] material preview realized guid=" + assets::to_string(surface.preview_guid) +
                               " generation=" + std::to_string(generation) +
                               " handle=" + std::to_string(surface.preview_material.index) + ':' +
                               std::to_string(surface.preview_material.generation));
    for (const auto& diagnostic : realized.diagnostics)
        arc::diagnostics::info("editor.materials", "[material-flow] preview note: " + diagnostic);
    return true;
}

template <class HostState>
bool apply_live_asset_preview_material(HostState& host, viewport_surface_registry::surface_state& surface,
                                       const material_preview_descriptor_result& compiled)
{
    if (surface.preview_kind != asset_preview_kind::material || !surface.preview_scene) return false;
    if (!host.asset_registry || !host.renderer || !surface.preview_guid.valid()) return false;

    const auto asset = host.asset_registry->find(surface.preview_guid);
    if (!asset || asset->type != assets::asset_types::material) return false;
    const host_asset_reference reference{.guid = assets::to_string(asset->guid),
                                         .expected_type = assets::to_string(asset->type),
                                         .path_hint = assets::normalize_asset_path(asset->source_path)};
    const auto resolved = resolve_editor_asset(host.assets, host.asset_registry.get(), host.project.root, reference);
    if (!resolved || !is_material_asset_path(resolved->path)) return false;

    // Copy the descriptor for texture realization; immutable compiled programs are shared.
    // Reusing compilation also preserves the registered function expansion used for the label.
    auto realized = compiled;
    if (!realized.succeeded)
    {
        surface.preview_error =
            realized.message.empty() ? "Live material preview realization failed" : realized.message;
        return false;
    }
    resolve_material_runtime_textures(host.scene.material_library, *host.renderer, resolved->asset_root, resolved->path,
                                      realized.texture_sources, realized.material);

    bool uploaded{};
    if (surface.preview_material.valid())
        uploaded = host.renderer->update_material(surface.preview_material, std::move(realized.material));
    if (!uploaded)
    {
        surface.preview_material = host.renderer->create_material(std::move(realized.material));
        uploaded = surface.preview_material.valid();
    }
    if (!uploaded)
    {
        surface.preview_error = "Renderer could not publish the live material preview";
        return false;
    }

    auto* mesh_renderer = surface.preview_scene->scene.try_get<scene::mesh_renderer_component>(surface.preview_entity);
    if (!mesh_renderer)
    {
        surface.preview_error = "Material preview mesh has no mesh renderer";
        return false;
    }

    mesh_renderer->material = surface.preview_material;
    // Mark this as current for the asset generation so the per-frame saved-asset
    // refresh does not immediately overwrite the in-memory editor material.
    surface.preview_material_generation = asset->generation;
    surface.preview_material_ready = true;
    surface.preview_ready = false;
    surface.preview_error.clear();
    arc::diagnostics::info("editor.materials", "[material-flow] live material preview applied guid=" +
                                                   assets::to_string(surface.preview_guid) +
                                                   " generation=" + std::to_string(asset->generation));
    for (const auto& diagnostic : realized.diagnostics)
        arc::diagnostics::info("editor.materials", "[material-flow] live preview note: " + diagnostic);
    return true;
}

template <class HostState>
bool refresh_asset_preview_texture(HostState& host, viewport_surface_registry::surface_state& surface)
{
    if (surface.preview_kind != asset_preview_kind::texture || !surface.preview_scene) return true;
    if (!surface.preview_guid.valid())
    {
        surface.preview_error = "Texture preview viewport has an invalid asset GUID";
        return false;
    }
    if (!host.asset_registry || !host.renderer)
    {
        surface.preview_error = "Texture preview is waiting for renderer asset services";
        return false;
    }

    const auto asset = host.asset_registry->find(surface.preview_guid);
    if (!asset || asset->type != assets::asset_types::texture_2d)
    {
        surface.preview_error = "Texture preview GUID does not reference a 2D texture asset";
        return false;
    }

    if (surface.preview_texture.valid() && surface.preview_material.valid() &&
        surface.preview_asset_generation == asset->generation)
        return true;

    const host_asset_reference reference{.guid = assets::to_string(asset->guid),
                                         .expected_type = assets::to_string(asset->type),
                                         .path_hint = assets::normalize_asset_path(asset->source_path)};
    const auto resolved =
        resolve_editor_asset(host.assets, host.asset_registry.get(), host.project.root, reference);
    if (!resolved || !render::is_supported_texture_asset(resolved->path))
    {
        surface.preview_error =
            "Texture preview source path could not be resolved: " + asset->source_path.generic_string();
        return false;
    }

    auto loaded = render::load_texture_asset(resolved->path);
    if (!loaded.succeeded() || loaded.texture.dimension != render::texture_dimension::texture_2d)
    {
        surface.preview_error =
            loaded.message.empty() ? "Texture preview source could not be loaded" : std::move(loaded.message);
        return false;
    }

    render::tools::texture_import_settings settings;
    const auto metadata = assets::load_asset_metadata(assets::metadata_path_for(resolved->path));
    if (metadata)
    {
        const auto parsed = render::tools::parse_texture_import_settings(metadata.value().canonical_settings,
                                                                         metadata.value().settings_version);
        if (parsed) settings = parsed.value();
    }

#if defined(_WIN32)
    const auto cook_target = assets::windows_vulkan_cook_target();
#else
    const auto cook_target = assets::linux_vulkan_cook_target();
#endif
    auto processed = render::tools::preprocess_texture_for_cook(std::move(loaded.texture), settings, cook_target);
    if (!processed)
    {
        surface.preview_error = "Texture preview preprocessing failed: " + processed.error();
        return false;
    }

    const auto available_mips = static_cast<std::uint32_t>(processed.value().texture.mips.size());
    if (available_mips == 0u)
    {
        surface.preview_error = "Texture preview has no mip payload";
        return false;
    }
    const auto mip = std::min(surface.preview_texture_mip, available_mips - 1u);
    auto preview_texture = select_texture_preview_mip(std::move(processed).value().texture, mip);
    if (!preview_texture.has_pixels() && !preview_texture.has_encoded_mips())
    {
        surface.preview_error = "Texture preview mip payload is invalid";
        return false;
    }

    const auto preview_width = preview_texture.width;
    const auto preview_height = preview_texture.height;
    bool texture_uploaded{};
    if (surface.preview_texture.valid())
        texture_uploaded = host.renderer->update_texture(surface.preview_texture, preview_texture);
    if (!texture_uploaded)
    {
        surface.preview_texture = host.renderer->create_texture(std::move(preview_texture));
        texture_uploaded = surface.preview_texture.valid();
    }
    if (!texture_uploaded)
    {
        surface.preview_error = "Renderer could not upload the texture preview mip";
        return false;
    }

    if (!surface.preview_checker_texture.valid())
        surface.preview_checker_texture = host.renderer->create_texture(make_texture_preview_checker());
    if (!surface.preview_checker_texture.valid())
    {
        surface.preview_error = "Renderer could not create the texture preview checker";
        return false;
    }

    auto realized = realize_texture_preview_material(preview_width, preview_height,
                                                     {.red = surface.preview_texture_channel_r,
                                                      .green = surface.preview_texture_channel_g,
                                                      .blue = surface.preview_texture_channel_b,
                                                      .alpha = surface.preview_texture_channel_a,
                                                      .exposure = surface.preview_texture_exposure,
                                                      .nearest = surface.preview_texture_nearest});
    if (!realized.succeeded)
    {
        surface.preview_error =
            realized.message.empty() ? "Texture preview shader realization failed" : realized.message;
        return false;
    }

    realized.material.runtime_textures.resize(realized.texture_sources.size());
    for (std::size_t index = 0; index < realized.texture_sources.size(); ++index)
    {
        if (realized.texture_sources[index] == "__arc_texture_preview_target__")
            realized.material.runtime_textures[index] = surface.preview_texture;
        else if (realized.texture_sources[index] == "__arc_texture_preview_checker__")
            realized.material.runtime_textures[index] = surface.preview_checker_texture;
    }

    apply_texture_preview_fallback(realized.material, surface.preview_texture,
                                   {.red = surface.preview_texture_channel_r,
                                    .green = surface.preview_texture_channel_g,
                                    .blue = surface.preview_texture_channel_b,
                                    .alpha = surface.preview_texture_channel_a,
                                    .exposure = surface.preview_texture_exposure,
                                    .nearest = surface.preview_texture_nearest});

    bool material_uploaded{};
    if (surface.preview_material.valid())
        material_uploaded = host.renderer->update_material(surface.preview_material, realized.material);
    if (!material_uploaded)
    {
        surface.preview_material = host.renderer->create_material(std::move(realized.material));
        material_uploaded = surface.preview_material.valid();
    }
    if (!material_uploaded)
    {
        surface.preview_error = "Renderer could not upload the texture preview material";
        return false;
    }

    auto* mesh_renderer = surface.preview_scene->scene.try_get<scene::mesh_renderer_component>(surface.preview_entity);
    auto* transform = surface.preview_scene->scene.try_get<scene::transform_component>(surface.preview_entity);
    if (!mesh_renderer || !transform)
    {
        surface.preview_error = "Texture preview plane is missing render components";
        return false;
    }
    mesh_renderer->material = surface.preview_material;
    mesh_renderer->casts_shadows = false;
    mesh_renderer->receives_shadows = false;

    const float aspect =
        static_cast<float>(std::max(1u, preview_width)) / static_cast<float>(std::max(1u, preview_height));
    if (aspect >= 1.0f)
        transform->set_scale({1.0f, 1.0f, 1.0f / aspect});
    else
        transform->set_scale({aspect, 1.0f, 1.0f});

    if (auto* camera =
            surface.preview_scene->scene.try_get<scene::camera_component>(surface.preview_scene->camera_entity))
        camera->orthographic_height = 1.2f / std::clamp(surface.preview_texture_zoom, 0.05f, 16.0f);

    surface.preview_asset_generation = asset->generation;
    surface.preview_material_ready = true;
    surface.preview_ready = false;
    surface.preview_error.clear();
    return true;
}

template <class HostState>
bool refresh_asset_preview_model(HostState& host, viewport_surface_registry::surface_state& surface)
{
    if (surface.preview_kind != asset_preview_kind::model) return true;
    if (!surface.preview_guid.valid())
    {
        surface.preview_error = "Model preview viewport has an invalid asset GUID";
        return false;
    }
    if (!host.asset_registry)
    {
        surface.preview_error = "Model preview is waiting for the project asset registry";
        return false;
    }
    if (!host.renderer)
    {
        surface.preview_error = "Model preview renderer is unavailable";
        return false;
    }

    const auto asset = host.asset_registry->find(surface.preview_guid);
    if (!asset)
    {
        surface.preview_error = "Model preview asset is not registered";
        return false;
    }
    const auto generation = asset->generation;
    if (surface.preview_scene && generation == surface.preview_asset_generation &&
        !surface.preview_scene->imported_scene_entities.empty())
        return true;

    const host_asset_reference reference{.guid = assets::to_string(asset->guid),
                                         .expected_type = assets::to_string(asset->type),
                                         .path_hint = assets::normalize_asset_path(asset->source_path)};
    const auto resolved =
        resolve_editor_asset(host.assets, host.asset_registry.get(), host.project.root, reference);
    if (!resolved)
    {
        surface.preview_error =
            "Model preview source path could not be resolved: " + asset->source_path.generic_string();
        return false;
    }

    auto preview = std::make_unique<editor_scene_state>(create_blank_scene(*host.renderer, false, nullptr));
    preview->scene_name = "Asset Preview: model";
    preview->primitive_material =
        host.scene.primitive_material.valid() ? host.scene.primitive_material : host.scene.default_material;
    const auto opened = open_scene_asset_in_editor(*preview, *host.renderer, resolved->asset_root, resolved->path,
                                                   editor_scene_open_mode::replace);
    if (!opened.succeeded)
    {
        surface.preview_error = opened.message.empty() ? "Model preview import failed" : opened.message;
        return false;
    }

    surface.preview_camera = {};
    if (!arc_model_preview_focus(preview->scene, preview->selected_entity, surface.preview_camera))
        (void)surface.preview_camera.place({2.5f, 1.5f, 2.5f}, {0.0f, 0.0f, 0.0f});
    if (auto* camera_transform = preview->scene.template try_get<scene::transform_component>(preview->camera_entity))
        surface.preview_camera.apply_to(*camera_transform);
    clear_selection(preview->scene, preview->selected_entity);

    if (surface.preview_scene) arc_clear_preview_imported_content(*surface.preview_scene, *host.renderer);
    surface.preview_scene = std::move(preview);
    surface.preview_entity = {};
    surface.preview_mesh = {};
    surface.preview_asset_generation = generation;
    surface.preview_error.clear();
    return true;
}

template <class HostState>
bool ensure_asset_preview_scene(HostState& host, viewport_surface_registry::surface_state& surface)
{
    if (surface.preview_kind == asset_preview_kind::none) return true;
    if (surface.preview_kind == asset_preview_kind::model) return refresh_asset_preview_model(host, surface);
    if (surface.preview_scene)
        return surface.preview_kind == asset_preview_kind::texture ? refresh_asset_preview_texture(host, surface)
                                                                   : refresh_asset_preview_material(host, surface);
    if (!host.renderer)
    {
        surface.preview_error = "Asset preview renderer is unavailable";
        return false;
    }

    auto preview = std::make_unique<editor_scene_state>(create_blank_scene(*host.renderer, false, nullptr));
    preview->scene_name = std::string{"Asset Preview: "} + asset_preview_kind_name(surface.preview_kind);
    preview->primitive_material =
        host.scene.primitive_material.valid() ? host.scene.primitive_material : host.scene.default_material;
    const auto preview_type = surface.preview_kind == asset_preview_kind::material  ? surface.preview_primitive_type
                              : surface.preview_kind == asset_preview_kind::texture ? editor_primitive_type::plane
                                                                                    : editor_primitive_type::sphere;
    const auto preview_entity =
        surface.preview_kind == asset_preview_kind::material
            ? arc_material_preview_add_primitive(*preview, *host.renderer, preview_type, host.assets)
            : add_primitive_to_scene(*preview, *host.renderer, preview_type);
    if (!preview->scene.alive(preview_entity))
    {
        surface.preview_error = "Renderer could not create the asset preview mesh";
        return false;
    }
    if (auto* name = preview->scene.template try_get<scene::name_component>(preview_entity))
        name->value = "Asset Preview " + std::string{primitive_type_name(preview_type)};
    clear_selection(preview->scene, preview->selected_entity);

    surface.preview_camera = {};
    if (surface.preview_kind == asset_preview_kind::texture)
        (void)surface.preview_camera.place({0.0f, 2.0f, 0.001f}, {0.0f, 0.0f, 0.0f});
    else
        (void)surface.preview_camera.place({1.65f, 0.55f, 2.25f}, {0.0f, 0.0f, 0.0f});
    if (auto* camera_transform = preview->scene.template try_get<scene::transform_component>(preview->camera_entity))
        surface.preview_camera.apply_to(*camera_transform);
    if (surface.preview_kind == asset_preview_kind::texture)
    {
        if (auto* camera = preview->scene.template try_get<scene::camera_component>(preview->camera_entity))
        {
            camera->projection = scene::camera_projection::orthographic;
            camera->orthographic_height = 1.2f;
            camera->clear_color = {0.055f, 0.06f, 0.07f, 1.0f};
            camera->exposure.mode = render::exposure_mode::manual;
            camera->exposure.manual_ev100 = 0.0f;
            camera->anti_aliasing = render::camera_anti_aliasing_override::disabled;
        }
        disable_texture_preview_scene_lighting(preview->scene, preview->sun_entity, preview->world_environment_entity);
    }

    surface.preview_entity = preview_entity;
    if (const auto* mesh_renderer =
            std::as_const(preview->scene).template try_get<scene::mesh_renderer_component>(preview_entity))
        surface.preview_mesh = mesh_renderer->mesh;
    surface.preview_scene = std::move(preview);

    if (surface.preview_kind == asset_preview_kind::texture) return refresh_asset_preview_texture(host, surface);

    if (surface.preview_kind == asset_preview_kind::shader)
    {
        if (!surface.preview_guid.valid())
            surface.preview_error = "Shader preview viewport has an invalid asset GUID";
        else if (host.asset_registry)
        {
            const auto shader = host.asset_registry->find(surface.preview_guid);
            if (!shader || shader->type != assets::asset_types::shader)
                surface.preview_error = "Shader preview asset is not registered as a shader";
            else
                surface.preview_error.clear();
        }
        return true;
    }
    return refresh_asset_preview_material(host, surface);
}

template <class HostState> class asset_preview_scene_scope
{
public:
    asset_preview_scene_scope(HostState& host, viewport_surface_registry::surface_state& surface)
        : host_(host), surface_(surface)
    {
        if (!surface_.preview_scene) return;
        std::swap(host_.scene, *surface_.preview_scene);
        host_.terrain_rebuilds_suspended = !host_.terrain_rebuilds_suspended;
        std::swap(host_.camera_controller, surface_.preview_camera);
        active_ = true;
    }

    ~asset_preview_scene_scope()
    {
        if (!active_) return;
        std::swap(host_.camera_controller, surface_.preview_camera);
        std::swap(host_.scene, *surface_.preview_scene);
        host_.terrain_rebuilds_suspended = !host_.terrain_rebuilds_suspended;
    }

    asset_preview_scene_scope(const asset_preview_scene_scope&) = delete;
    asset_preview_scene_scope& operator=(const asset_preview_scene_scope&) = delete;

private:
    HostState& host_;
    viewport_surface_registry::surface_state& surface_;
    bool active_{};
};

void cleanup_asset_preview_surface(viewport_surface_registry::surface_state& surface, render::renderer& renderer)
{
    if (!surface.preview_scene) return;
    arc_clear_preview_imported_content(*surface.preview_scene, renderer);
    surface.preview_scene->terrain_render_proxies.clear(renderer);
    if (surface.preview_mesh.valid()) (void)renderer.destroy_mesh(surface.preview_mesh);
    if (surface.preview_kind == asset_preview_kind::texture)
    {
        if (surface.preview_texture.valid()) (void)renderer.destroy_texture(surface.preview_texture);
        if (surface.preview_checker_texture.valid()) (void)renderer.destroy_texture(surface.preview_checker_texture);
    }
    if (surface.preview_scene->environment_lighting_resource.valid())
        (void)renderer.destroy_environment(surface.preview_scene->environment_lighting_resource);
    surface.preview_scene.reset();
    surface.preview_entity = {};
    surface.preview_mesh = {};
    surface.preview_material = {};
    surface.preview_texture = {};
    surface.preview_checker_texture = {};
    surface.preview_material_generation = 0;
    surface.preview_live_material_generation = 0;
    surface.preview_asset_generation = 0;
    surface.preview_rotation_radians = 0.0f;
    surface.preview_rotation_time = {};
    surface.preview_material_ready = false;
    surface.preview_ready = false;
}

void reset_asset_preview_scenes(viewport_surface_registry& surfaces, render::renderer& renderer)
{
    for (auto& [_, surface] : surfaces.surfaces)
    {
        if (surface.preview_kind != asset_preview_kind::none) cleanup_asset_preview_surface(surface, renderer);
    }
}

template <class HostState>
void refresh_reimported_world_material(HostState& host, const host_asset_reimport_command& command)
{
    if (!host.asset_registry || !host.renderer) return;
    const auto guid = assets::parse_asset_guid(command.guid);
    if (!guid) return;
    const auto asset = host.asset_registry->find(*guid);
    if (!asset || asset->type != assets::asset_types::material) return;

    const host_asset_reference reference{.guid = assets::to_string(asset->guid),
                                         .expected_type = assets::to_string(asset->type),
                                         .path_hint = assets::normalize_asset_path(asset->source_path)};
    const auto resolved =
        resolve_editor_asset(host.assets, host.asset_registry.get(), host.project.root, reference);
    if (!resolved || !is_material_asset_path(resolved->path)) return;

    auto realized = load_material_preview_descriptor(resolved->path);
    if (realized.succeeded && host.renderer)
        resolve_material_runtime_textures(host.scene.material_library, *host.renderer, resolved->asset_root,
                                          resolved->path, realized.texture_sources, realized.material);
    if (!realized.succeeded)
    {
        arc::diagnostics::warn("editor.materials", "[material-flow] assigned material refresh failed guid=" +
                                                       command.guid + " error=" + realized.message);
        return;
    }

    bool refreshed{};
    for (auto& record : host.scene.material_library.materials)
    {
        std::error_code equivalent_error;
        const bool same_path = record.path.lexically_normal() == resolved->path.lexically_normal() ||
                               std::filesystem::equivalent(record.path, resolved->path, equivalent_error);
        if (!same_path || !record.material.valid()) continue;
        if (!host.renderer->update_material(record.material, realized.material))
        {
            arc::diagnostics::warn("editor.materials",
                                   "[material-flow] renderer could not refresh assigned material guid=" + command.guid);
            continue;
        }
        record.asset.material = realized.material;
        refreshed = true;
    }

    if (refreshed)
        arc::diagnostics::info("editor.materials", "[material-flow] refreshed assigned material guid=" + command.guid +
                                                       " path=" + resolved->path.generic_string());
}

template <class HostState> bool ensure_terrain_asset_importer(HostState& host)
{
    if (!host.asset_registry) return false;
    const auto importers = host.asset_registry->importers();
    if (std::any_of(importers.begin(), importers.end(),
                    [](const auto& importer) { return importer.id == assets::importer_ids::terrain; }))
        return true;
    return scene::register_terrain_asset_importer(*host.asset_registry);
}

template <class HostState> bool ensure_water_asset_importer(HostState& host)
{
    if (!host.asset_registry) return false;
    const auto importers = host.asset_registry->importers();
    if (std::any_of(importers.begin(), importers.end(),
                    [](const auto& importer) { return importer.id == assets::importer_ids::water_preset; }))
        return true;
    return ::arc::water::register_water_asset_importer(*host.asset_registry);
}

template <class HostState> bool ensure_photometric_profile_importer(HostState& host)
{
    if (!host.asset_registry) return false;
    const auto importers = host.asset_registry->importers();
    if (std::any_of(importers.begin(), importers.end(),
                    [](const auto& importer) { return importer.id == assets::importer_ids::photometric_profile &&
                        importer.name != "IES Source"; }))
        return true;
    return scene::register_photometric_profile_importer(*host.asset_registry);
}

template <class HostState> void refresh_scene_light_assets(HostState& host, bool force = false)
{
    if (!host.renderer) return;
    if (!host.asset_registry || !host.project_open)
    {
        scene::release_cooked_scene_textures(*host.renderer, host.light_textures);
        host.light_asset_revisions.clear();
        host.light_asset_error.clear();
        scene::bind_scene_light_assets(host.scene.scene, {});
        return;
    }
    (void)ensure_photometric_profile_importer(host);
    resolve_editor_asset_bindings(host.scene, *host.asset_registry, host.project.root);
    const auto revisions = [&]()
    {
        std::vector<std::pair<assets::asset_guid, std::uint64_t>> result;
        const auto append = [&](const assets::asset_reference& reference)
        {
            if (!reference.guid.valid() && reference.path_hint.empty()) return;
            const auto snapshot = host.asset_registry->find(reference.guid);
            if (!snapshot || snapshot->source_missing) force = true;
            result.emplace_back(reference.guid, snapshot ? snapshot->revision : 0);
        };
        for (const auto entity : host.scene.scene.entities())
        {
            if (const auto* light = host.scene.scene.template try_get<scene::directional_light_component>(entity)) append(light->cookie_asset);
            if (const auto* light = host.scene.scene.template try_get<scene::point_light_component>(entity)) append(light->ies_profile);
            if (const auto* light = host.scene.scene.template try_get<scene::spot_light_component>(entity))
            {
                append(light->cookie_asset);
                append(light->ies_profile);
            }
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    };
    const auto current = revisions();
    if (!force && current == host.light_asset_revisions &&
        std::all_of(host.light_textures.begin(), host.light_textures.end(),
                    [&](const auto& resident) { return host.renderer->texture_alive(resident.handle); }))
    {
        scene::bind_scene_light_assets(host.scene.scene, host.light_textures);
        return;
    }
    scene::release_cooked_scene_textures(*host.renderer, host.light_textures);
    scene::bind_scene_light_assets(host.scene.scene, {});
    host.light_asset_revisions.clear();
    auto uploads = scene::decode_scene_light_assets(host.scene.scene,
        [&](assets::asset_reference& reference) -> scene::light_texture_result
        {
            const assets::asset_load_request request{.reference = reference,
                .priority = assets::asset_streaming_priority::high,
                .residency = assets::asset_residency::cpu, .allow_fallback = false};
            if (reference.expected_type == assets::asset_types::photometric_profile)
            {
                auto loaded = host.asset_registry->template load<render::photometric_profile>(request).get();
                if (!loaded || !loaded.asset.get()) return scene::light_texture_result::failure(loaded.error.message);
                return render::make_photometric_texture(*loaded.asset.get());
            }
            auto loaded = host.asset_registry->template load<assets::source_asset_data>(request).get();
            if (!loaded || !loaded.asset.get()) return scene::light_texture_result::failure(loaded.error.message);
            auto decoded = render::load_texture_asset_bytes(loaded.asset->bytes, loaded.asset->source_path);
            if (!decoded.succeeded()) return scene::light_texture_result::failure(decoded.message);
            return scene::light_texture_result::success(std::move(decoded.texture));
        });
    const auto error = uploads ? scene::hydrate_cooked_scene_textures(*host.renderer, uploads.value(), host.light_textures)
                               : uploads.error();
    if (!error.empty()) arc::diagnostics::warn("editor.lighting", "Light shaping refresh failed: " + error);
    else host.light_asset_revisions = revisions();
    host.light_asset_error = error;
    scene::bind_scene_light_assets(host.scene.scene, host.light_textures);
}

template <class HostState> bool ensure_irradiance_probe_volume_importer(HostState& host)
{
    if (!host.asset_registry) return false;
    const auto importers = host.asset_registry->importers();
    if (std::any_of(importers.begin(), importers.end(), [](const auto& importer)
                    { return importer.id == assets::importer_ids::irradiance_probe_volume; }))
        return true;
    return scene::register_irradiance_probe_volume_importer(*host.asset_registry);
}

template <class HostState> void refresh_scene_irradiance_probe_volumes(HostState& host)
{
    if (!host.asset_registry) return;
    for (const auto entity : host.scene.scene.entities())
    {
        auto* probe = host.scene.scene.template try_get<scene::irradiance_probe_volume_component>(entity);
        if (!probe || (!probe->asset.guid.valid() && probe->asset.path_hint.empty())) continue;
        const auto binding = scene::refresh_irradiance_probe_volume_binding(*probe, *host.asset_registry);
        if (!binding.succeeded)
            arc::diagnostics::warn("editor.lighting", "Irradiance probe-volume refresh failed: " + binding.message);
    }
}

template <class HostState> void refresh_scene_terrain_assets(HostState& host)
{
    if (!host.asset_registry) return;
    for (const auto entity : host.scene.scene.entities())
    {
        auto* terrain = host.scene.scene.template try_get<scene::terrain_component>(entity);
        if (!terrain || (!terrain->asset.guid.valid() && terrain->asset.path_hint.empty())) continue;
        const auto binding = scene::refresh_terrain_asset_binding(*terrain, *host.asset_registry);
        if (!binding.succeeded)
            arc::diagnostics::warn("editor.terrain", "Terrain asset refresh failed: " + binding.message);
        else if (binding.bound)
        {
            auto pending = host.asset_registry->template load<scene::terrain_asset>(
                {.reference = terrain->asset,
                 .priority = assets::asset_streaming_priority::high,
                 .residency = assets::asset_residency::cpu,
                 .allow_fallback = false});
            auto loaded = pending.get();
            if (loaded && loaded.asset.get()) host.rebuild_terrain(entity, *loaded.asset.get(), true);
        }
    }
}

template <class HostState> void refresh_scene_water_assets(HostState& host)
{
    if (!host.asset_registry) return;
    for (const auto entity : host.scene.scene.entities())
    {
        auto* water = host.scene.scene.template try_get<scene::water_component>(entity);
        if (!water) continue;
        if (water->preset.guid.valid() || !water->preset.path_hint.empty())
        {
            const auto binding = scene::refresh_water_preset_binding(*water, *host.asset_registry);
            if (!binding.succeeded)
                arc::diagnostics::warn("editor.water", "Water preset refresh failed: " + binding.message);
        }
        if (!synchronize_water_render_material(host.scene, *host.renderer, entity))
            arc::diagnostics::warn("editor.water", "Water material refresh failed");
    }
}
} // namespace

host_response arc_host::open_project(const host_open_project_command& command, const editor_asset_state& assets,
                                     std::uint64_t request_id)
{
    auto response = open_project_base(command, assets, request_id);
    if (response.succeeded && ensure_terrain_asset_importer(*state_)) refresh_scene_terrain_assets(*state_);
    if (response.succeeded && ensure_water_asset_importer(*state_)) refresh_scene_water_assets(*state_);
    if (response.succeeded) refresh_scene_light_assets(*state_, true);
    if (response.succeeded && ensure_irradiance_probe_volume_importer(*state_))
        refresh_scene_irradiance_probe_volumes(*state_);
    return response;
}

host_response arc_host::execute(host_command_payload command)
{
    return execute(host_command_envelope{.command_type = command_type(command), .payload = std::move(command)});
}

host_response arc_host::execute(const host_command_envelope& command)
{
    if (!viewport_surfaces_) viewport_surfaces_ = std::make_unique<viewport_surface_registry>();
    auto& surfaces = *viewport_surfaces_;
    const auto viewport_id = viewport_id_from(command.payload);
    viewport_surface_registry::surface_state* viewport_surface{};
    if (viewport_id)
    {
        viewport_surface =
            creates_viewport_surface(command.payload) ? &surfaces.ensure(*viewport_id) : surfaces.find(*viewport_id);
        if (!viewport_surface)
        {
            host_response response{
                .request_id = command.request_id, .succeeded = false, .error = "Viewport is not attached"};
            response.scene_revision = state_->scene_revision;
            response.world_epoch = state_->world_epoch;
            response.frame_revision = state_->viewport_frame_index;
            return response;
        }
    }
    else
    {
        viewport_surface = &surfaces.primary();
    }
    if (viewport_surface->preview_kind != asset_preview_kind::none)
        (void)ensure_asset_preview_scene(*state_, *viewport_surface);
    activate_viewport_surface(*state_, *viewport_surface);

    if (const auto* options = std::get_if<host_viewport_set_render_options_command>(&command.payload);
        options && viewport_surface->preview_kind == asset_preview_kind::material)
    {
        const auto preview_type = material_preview_primitive_type(options->material_preview_mesh);
        if (!preview_type)
        {
            host_response response{.request_id = command.request_id,
                                   .succeeded = false,
                                   .error = "Unsupported material preview mesh: " + options->material_preview_mesh};
            response.scene_revision = state_->scene_revision;
            response.world_epoch = state_->world_epoch;
            response.frame_revision = state_->viewport_frame_index;
            return response;
        }

        if (*preview_type != viewport_surface->preview_primitive_type)
        {
            if (!state_->renderer ||
                !replace_material_preview_mesh(*viewport_surface, *state_->renderer, *preview_type))
            {
                host_response response{.request_id = command.request_id,
                                       .succeeded = false,
                                       .error = "Renderer could not replace the material preview mesh"};
                response.scene_revision = state_->scene_revision;
                response.world_epoch = state_->world_epoch;
                response.frame_revision = state_->viewport_frame_index;
                return response;
            }
        }

        if (viewport_surface->preview_auto_rotate != options->material_preview_auto_rotate)
            viewport_surface->preview_rotation_time = {};
        viewport_surface->preview_auto_rotate = options->material_preview_auto_rotate;
    }

    if (const auto* options = std::get_if<host_viewport_set_render_options_command>(&command.payload);
        options && viewport_surface->preview_kind == asset_preview_kind::texture)
    {
        const bool nearest = options->texture_preview_sampling == "nearest";
        const bool content_changed =
            viewport_surface->preview_texture_mip != options->texture_preview_mip ||
            viewport_surface->preview_texture_channel_r != options->texture_preview_channel_r ||
            viewport_surface->preview_texture_channel_g != options->texture_preview_channel_g ||
            viewport_surface->preview_texture_channel_b != options->texture_preview_channel_b ||
            viewport_surface->preview_texture_channel_a != options->texture_preview_channel_a ||
            viewport_surface->preview_texture_exposure != options->texture_preview_exposure ||
            viewport_surface->preview_texture_nearest != nearest;
        const bool zoom_changed = viewport_surface->preview_texture_zoom != options->texture_preview_zoom;
        viewport_surface->preview_texture_mip = options->texture_preview_mip;
        viewport_surface->preview_texture_channel_r = options->texture_preview_channel_r;
        viewport_surface->preview_texture_channel_g = options->texture_preview_channel_g;
        viewport_surface->preview_texture_channel_b = options->texture_preview_channel_b;
        viewport_surface->preview_texture_channel_a = options->texture_preview_channel_a;
        viewport_surface->preview_texture_exposure = options->texture_preview_exposure;
        viewport_surface->preview_texture_zoom = options->texture_preview_zoom;
        viewport_surface->preview_texture_nearest = nearest;
        // Camera-only navigation must not re-import the texture or compile its material graph.
        if (zoom_changed && viewport_surface->preview_scene)
            if (auto* camera = viewport_surface->preview_scene->scene.try_get<scene::camera_component>(
                    viewport_surface->preview_scene->camera_entity))
                camera->orthographic_height = 1.2f / std::clamp(viewport_surface->preview_texture_zoom, 0.05f, 16.0f);
        if (content_changed)
        {
            viewport_surface->preview_asset_generation = 0;
            viewport_surface->preview_ready = false;
            if (!refresh_asset_preview_texture(*state_, *viewport_surface))
            {
                host_response response{.request_id = command.request_id,
                                       .succeeded = false,
                                       .error = viewport_surface->preview_error.empty()
                                                    ? "Texture preview options could not be applied"
                                                    : viewport_surface->preview_error};
                response.scene_revision = state_->scene_revision;
                response.world_epoch = state_->world_epoch;
                response.frame_revision = state_->viewport_frame_index;
                return response;
            }
        }
    }

    if (const auto* pick = std::get_if<host_viewport_pick_command>(&command.payload);
        pick && viewport_surface->preview_kind == asset_preview_kind::none &&
        state_->scene.scene.alive(state_->scene.selected_entity))
    {
        if (const auto* skeleton = find_imported_skeleton(state_->scene, state_->scene.selected_entity))
        {
            editor_gizmo_context context;
            context.viewport_width = viewport_surface->options.width;
            context.viewport_height = viewport_surface->options.height;
            const auto joint = hit_test_editor_skeleton_joint(state_->scene.scene, state_->scene.selected_entity,
                                                              *skeleton, state_->scene.camera_entity, context,
                                                              static_cast<float>(pick->x), static_cast<float>(pick->y));
            if (joint != render::skeleton_asset::invalid_joint)
            {
                state_->viewport_options.selected_skeleton_joint = joint;
                viewport_surface->options.selected_skeleton_joint = joint;
                push_event(state_->events, state_->event_sequence, host_event_type::entity_selected,
                           "Skeleton bone selected", state_->scene.selected_entity);
                host_response response{.request_id = command.request_id,
                                       .succeeded = true,
                                       .payload_json = "{\\\"jointIndex\\\":" + std::to_string(joint) + '}'};
                response.scene_revision = state_->scene_revision;
                response.world_epoch = state_->world_epoch;
                response.frame_revision = state_->viewport_frame_index;
                return response;
            }
        }
    }

    if (const auto* bake = std::get_if<host_bake_irradiance_probe_volume_command>(&command.payload))
    {
        const auto finish = [this](host_response response)
        {
            response.scene_revision = state_->scene_revision;
            response.world_epoch = state_->world_epoch;
            response.frame_revision = state_->viewport_frame_index;
            return response;
        };
        const auto fail_bake = [this, &command, &finish](std::string message, ecs::entity entity = {})
        {
            arc::diagnostics::warn("editor.lighting", message);
            push_event(state_->events, state_->event_sequence, host_event_type::command_failed, message, entity);
            return finish({.request_id = command.request_id, .succeeded = false, .error = std::move(message)});
        };

        if (!state_->project_open) return fail_bake("Cannot bake irradiance probes before a project is open");
        if (state_->project_read_only) return fail_bake("Cannot bake irradiance probes in a read-only project");
        if (!state_->renderer || !state_->asset_registry)
            return fail_bake("Irradiance probe baking requires renderer and asset services");
        if (!ensure_irradiance_probe_volume_importer(*state_))
            return fail_bake("Could not register the irradiance probe-volume importer");

        const auto entity = to_scene_entity(bake->entity);
        if (!state_->scene.scene.alive(entity) ||
            !state_->scene.scene.has<scene::irradiance_probe_volume_component>(entity))
            return fail_bake("Irradiance probe bake target is missing its probe-volume component", entity);

        std::filesystem::path output_path = bake->output_path;
        if (output_path.empty())
        {
            const auto guid = entity_guid_of(state_->scene, entity);
            output_path = std::filesystem::path{"Content/Lighting/ProbeVolumes"} /
                          (ecs::to_string(guid) + ".arcprobe");
        }

        auto before = state_->scene;
        scene::scene_irradiance_probe_bake_request request{
            .volume_entity = entity,
            .output_path = output_path};
        if (bake->samples != 0u) request.options.samples_per_probe = bake->samples;

        auto baked = scene::bake_scene_irradiance_probe_volume(
            state_->scene.scene, *state_->renderer, *state_->asset_registry, request);
        if (!baked.succeeded)
        {
            state_->scene = std::move(before);
            return fail_bake(baked.error.empty() ? "Irradiance probe bake failed" : baked.error, entity);
        }

        ++state_->scene_revision;
        state_->history.record("Bake Irradiance Probe Volume", std::move(before), state_->scene);
        push_event(state_->events, state_->event_sequence, host_event_type::component_changed,
                   "Irradiance probe volume baked", entity);
        for (const auto& diagnostic : baked.diagnostics)
            arc::diagnostics::info("editor.lighting", diagnostic);

        nlohmann::json payload{
            {"assetPath", baked.asset.path_hint},
            {"probeCount", baked.statistics.probe_count},
            {"primaryRays", baked.statistics.primary_rays},
            {"shadowRays", baked.statistics.shadow_rays},
            {"geometryHits", baked.statistics.geometry_hits},
            {"invalidProbes", baked.statistics.invalid_probes},
            {"staticMeshes", baked.static_meshes},
            {"staticTriangles", baked.static_triangles},
            {"staticDirectionalLights", baked.static_directional_lights}};
        return finish({.request_id = command.request_id, .succeeded = true, .payload_json = payload.dump()});
    }

    const auto* material_command = std::get_if<host_set_entity_material_command>(&command.payload);
    const auto mesh_reference = material_command ? mesh_assignment_path(*material_command) : std::nullopt;
    const auto primitive_type = material_command ? primitive_assignment_type(*material_command) : std::nullopt;
    const auto parameter_assignment =
        material_command ? primitive_parameter_assignment_from(*material_command) : std::nullopt;
    if (!material_command || (!mesh_reference && !primitive_type && !parameter_assignment))
    {
        const auto previous_scene_revision = state_->scene_revision;
        const auto previous_world_epoch = state_->world_epoch;
        host_response response;
        {
            asset_preview_scene_scope preview_scope(*state_, *viewport_surface);
            response = execute_base(command);
        }
        auto compiled_preview = std::exchange(state_->compiled_material_preview, std::nullopt);
        if (response.succeeded)
        {
            if (const auto* compile = std::get_if<host_shader_compile_command>(&command.payload);
                compile && compile->domain == "materialGraph" && !compile->preview_guid.empty() &&
                !compile->preview_source.empty())
            {
                const auto compile_result = nlohmann::json::parse(response.payload_json, nullptr, false);
                const auto preview_guid = assets::parse_asset_guid(compile->preview_guid);
                if (!compile_result.is_discarded() && compile_result.value("succeeded", false) && preview_guid &&
                    compiled_preview && compiled_preview->succeeded)
                {
                    const auto live_generation = ++surfaces.next_live_material_generation;
                    surfaces.live_material_previews[*preview_guid] = {
                        .realized = std::move(*compiled_preview),
                        .generation = live_generation,
                    };
                    for (auto& [_, preview_surface] : surfaces.surfaces)
                    {
                        if (preview_surface.preview_kind != asset_preview_kind::material ||
                            preview_surface.preview_guid != *preview_guid)
                            continue;
                        if (!preview_surface.preview_scene) (void)ensure_asset_preview_scene(*state_, preview_surface);
                        if (apply_live_asset_preview_material(
                                *state_, preview_surface, surfaces.live_material_previews.at(*preview_guid).realized))
                            preview_surface.preview_live_material_generation = live_generation;
                    }
                }
            }
            if (const auto* reimport = std::get_if<host_asset_reimport_command>(&command.payload))
            {
                refresh_reimported_world_material(*state_, *reimport);
                if (ensure_terrain_asset_importer(*state_)) refresh_scene_terrain_assets(*state_);
                if (ensure_water_asset_importer(*state_)) refresh_scene_water_assets(*state_);
                (void)ensure_photometric_profile_importer(*state_);
                if (ensure_irradiance_probe_volume_importer(*state_))
                    refresh_scene_irradiance_probe_volumes(*state_);
            }
            if (std::holds_alternative<host_open_project_command>(command.payload) ||
                std::holds_alternative<host_open_scene_command>(command.payload) ||
                std::holds_alternative<host_open_recovery_scene_command>(command.payload))
            {
                state_->terrain_rebuilds.clear();
                state_->terrain_preview_dirty.clear();
                if (ensure_terrain_asset_importer(*state_)) refresh_scene_terrain_assets(*state_);
                if (ensure_water_asset_importer(*state_)) refresh_scene_water_assets(*state_);
                if (ensure_irradiance_probe_volume_importer(*state_))
                    refresh_scene_irradiance_probe_volumes(*state_);
            }
        }
        if (response.succeeded &&
            (state_->scene_revision != previous_scene_revision || state_->world_epoch != previous_world_epoch ||
             std::holds_alternative<host_open_project_command>(command.payload) ||
             std::holds_alternative<host_close_project_command>(command.payload) ||
             std::holds_alternative<host_open_scene_command>(command.payload) ||
             std::holds_alternative<host_open_recovery_scene_command>(command.payload) ||
             std::holds_alternative<host_set_light_command>(command.payload) ||
             std::holds_alternative<host_asset_reimport_command>(command.payload) ||
             std::holds_alternative<host_history_undo_command>(command.payload) ||
             std::holds_alternative<host_history_redo_command>(command.payload) ||
             std::holds_alternative<host_history_cancel_transaction_command>(command.payload) ||
             std::holds_alternative<host_delete_entity_command>(command.payload)))
            refresh_scene_light_assets(*state_, std::holds_alternative<host_open_project_command>(command.payload) ||
                std::holds_alternative<host_asset_reimport_command>(command.payload));
        capture_viewport_surface(*state_, *viewport_surface);
        if (response.succeeded && std::holds_alternative<host_viewport_pick_command>(command.payload))
            surfaces.pending_pick_surface = viewport_surface->options.viewport_id;
        if (std::holds_alternative<host_viewport_detach_command>(command.payload) &&
            surfaces.pending_pick_surface == viewport_surface->options.viewport_id)
            surfaces.pending_pick_surface.reset();
        if (response.succeeded && state_->project_open && should_synchronize_procedural_meshes(command.payload))
        {
            synchronize_procedural_mesh_components(state_->scene, *state_->renderer);
            if (primitive_create_command(command.payload) && state_->scene.scene.alive(state_->scene.selected_entity))
                persist_procedural_mesh_component(state_->scene, state_->scene.selected_entity);
        }
        if (response.succeeded && (std::holds_alternative<host_open_project_command>(command.payload) ||
                                   std::holds_alternative<host_close_project_command>(command.payload)))
        {
            reset_asset_preview_scenes(surfaces, *state_->renderer);
            surfaces.live_material_previews.clear();
            surfaces.next_live_material_generation = 0;
        }
        if (response.succeeded && std::holds_alternative<host_viewport_detach_command>(command.payload) &&
            viewport_surface->preview_kind != asset_preview_kind::none)
        {
            const auto detached_id = viewport_surface->options.viewport_id;
            cleanup_asset_preview_surface(*viewport_surface, *state_->renderer);
            surfaces.surfaces.erase(detached_id);
        }
        return response;
    }

    const auto response_with_revisions = [this](host_response response)
    {
        response.scene_revision = state_->scene_revision;
        response.world_epoch = state_->world_epoch;
        response.frame_revision = state_->viewport_frame_index;
        return response;
    };
    const auto fail = [this, &command, &response_with_revisions](std::string message, ecs::entity entity = {})
    {
        arc::diagnostics::warn("editor.host", message);
        push_event(state_->events, state_->event_sequence, host_event_type::command_failed, message, entity);
        return response_with_revisions(
            {.request_id = command.request_id, .succeeded = false, .error = std::move(message)});
    };

    if (state_->project_read_only) return fail("The project is open read-only");
    if (!state_->project_open) return fail("Cannot assign a mesh before a project is open");
    if (command.expected_scene_revision && *command.expected_scene_revision != state_->scene_revision)
        return fail("Scene revision is stale");

    const auto entity = to_scene_entity(material_command->entity);
    const auto targets = edit_targets(state_->scene.scene, entity, material_command->apply_to_selection);
    if (targets.empty()) return fail("Cannot edit a missing or unselected mesh renderer", entity);
    if (std::any_of(targets.begin(), targets.end(), [&](ecs::entity target)
                    { return !state_->scene.scene.has<scene::mesh_renderer_component>(target); }))
        return fail("Every selected entity must have an editable mesh renderer component", entity);

    if (parameter_assignment)
    {
        for (const auto target : targets)
        {
            auto* component = ensure_procedural_mesh_component(state_->scene, target);
            if (!component) return fail("Procedural mesh parameters are only available for procedural meshes", target);
            auto validation = *component;
            if (!set_procedural_mesh_parameter(validation, parameter_assignment->parameter,
                                               parameter_assignment->value))
                return fail("The selected procedural mesh does not support parameter '" +
                                parameter_assignment->parameter + "'",
                            target);
        }

        if (command.edit && command.edit->phase == host_edit_phase::cancel)
        {
            if (!state_->history.cancel(command.edit->id, state_->scene))
                return fail("Edit transaction is not active", entity);
            synchronize_procedural_mesh_components(state_->scene, *state_->renderer);
            ++state_->scene_revision;
            return response_with_revisions({.request_id = command.request_id, .succeeded = true});
        }

        std::optional<editor_scene_state> before;
        if (!command.edit)
            before = state_->scene;
        else if (command.edit->phase == host_edit_phase::begin &&
                 !state_->history.begin(command.edit->id,
                                        command.edit->label.empty() ? "Edit Procedural Mesh" : command.edit->label,
                                        state_->scene))
            return fail("Could not begin procedural mesh edit transaction", entity);
        else if (command.edit->phase != host_edit_phase::begin &&
                 !state_->history.transaction_matches(command.edit->id))
            return fail("Edit transaction is not active", entity);

        for (const auto target : targets)
        {
            auto* component = ensure_procedural_mesh_component(state_->scene, target);
            if (!component ||
                !set_procedural_mesh_parameter(*component, parameter_assignment->parameter,
                                               parameter_assignment->value) ||
                !regenerate_procedural_mesh(state_->scene, *state_->renderer, target))
            {
                if (command.edit)
                {
                    (void)state_->history.cancel(command.edit->id, state_->scene);
                    synchronize_procedural_mesh_components(state_->scene, *state_->renderer);
                }
                else if (before)
                {
                    state_->scene = std::move(*before);
                }
                const auto& material_error = last_material_instance_bridge_error();
                return fail(material_error.empty() ? "Renderer could not update the procedural mesh" : material_error,
                            target);
            }
            persist_procedural_mesh_component(state_->scene, target);
        }

        if (!command.edit)
            state_->history.record("Edit Procedural Mesh", std::move(*before), state_->scene);
        else if (command.edit->phase == host_edit_phase::commit &&
                 !state_->history.commit(command.edit->id, state_->scene))
            return fail("Could not commit procedural mesh edit transaction", entity);

        ++state_->scene_revision;
        push_event(state_->events, state_->event_sequence, host_event_type::component_changed,
                   "Procedural mesh parameters updated", entity);
        return response_with_revisions({.request_id = command.request_id,
                                        .succeeded = true,
                                        .payload_json = "{\"entity\":" + to_json(material_command->entity) + '}'});
    }

    if (command.edit) return fail("Mesh assignment does not use a continuous edit transaction");

    if (primitive_type)
    {
        auto before = state_->scene;
        ensure_scene_authoring_metadata(state_->scene);
        for (const auto target : targets)
        {
            state_->scene.scene.emplace<procedural_mesh_component>(
                target, procedural_mesh_component{default_procedural_mesh_parameters(*primitive_type)});
            if (!regenerate_procedural_mesh(state_->scene, *state_->renderer, target))
            {
                state_->scene = std::move(before);
                return fail("Renderer could not create the procedural mesh", target);
            }

            const auto guid = entity_guid_of(state_->scene, target);
            auto* binding = find_asset_binding(state_->scene, guid);
            if (!binding)
            {
                state_->scene.asset_bindings.push_back({.entity = guid});
                binding = &state_->scene.asset_bindings.back();
            }
            binding->source_kind = "primitive";
            binding->source = {};
            binding->subresource = primitive_type_name(*primitive_type);
            persist_procedural_mesh_component(state_->scene, target);
        }

        ++state_->scene_revision;
        state_->history.record("Assign Procedural Mesh", std::move(before), state_->scene);
        push_event(state_->events, state_->event_sequence, host_event_type::component_changed,
                   "Procedural mesh assigned", entity);
        return response_with_revisions({.request_id = command.request_id,
                                        .succeeded = true,
                                        .payload_json = "{\"entity\":" + to_json(material_command->entity) + '}'});
    }

    const auto resolved =
        material_command->asset
            ? resolve_editor_asset(state_->assets, state_->asset_registry.get(), state_->project.root,
                                   *material_command->asset)
            : resolve_editor_asset(state_->assets, state_->asset_registry.get(), state_->project.root,
                                   *mesh_reference);
    if (!resolved) return fail("Mesh must reference a project or built-in scene asset", entity);

    render::scene_import_options options;
    options.asset_root = resolved->asset_root;
    options.copy_assets = false;
    auto imported = render::load_scene_asset(resolved->path, options);
    if (!imported.succeeded())
        return fail(imported.message.empty() ? "Failed to load mesh asset" : imported.message, entity);

    std::size_t mesh_index = std::numeric_limits<std::size_t>::max();
    for (const auto& node : imported.nodes)
    {
        if (node.mesh_index < imported.meshes.size())
        {
            mesh_index = node.mesh_index;
            break;
        }
    }
    if (mesh_index == std::numeric_limits<std::size_t>::max() && !imported.meshes.empty()) mesh_index = 0;
    if (mesh_index >= imported.meshes.size()) return fail("Mesh asset contains no renderable geometry", entity);

    const auto& selected_mesh = imported.meshes[mesh_index];
    const auto mesh_handle = state_->renderer->create_mesh(selected_mesh);
    if (!mesh_handle.valid()) return fail("Renderer could not create the selected mesh", entity);
    const auto local_bounds = assigned_mesh_bounds(selected_mesh);

    auto before = state_->scene;
    ensure_scene_authoring_metadata(state_->scene);

    arc::assets::asset_reference source_reference;
    if (material_command->asset)
    {
        const auto parsed = parse_host_asset_reference(*material_command->asset);
        if (!parsed) return fail("Mesh asset reference is invalid", entity);
        source_reference = *parsed;
        if (!source_reference.expected_type.valid())
            source_reference.expected_type = arc::assets::asset_types::imported_scene;
    }
    else
    {
        std::filesystem::path binding_path = *mesh_reference;
        if (binding_path.is_absolute()) binding_path = binding_path.lexically_relative(state_->project.root);
        const auto normalized_path = arc::assets::normalize_asset_path(binding_path);
        source_reference = {
            .expected_type = arc::assets::asset_types::imported_scene,
            .path_hint = normalized_path,
        };
        if (state_->asset_registry)
        {
            auto resolved_reference =
                state_->asset_registry->resolve(normalized_path, arc::assets::asset_types::imported_scene);
            if (resolved_reference.guid.valid() || !resolved_reference.path_hint.empty())
                source_reference = std::move(resolved_reference);
        }
    }

    for (const auto target : targets)
    {
        auto& renderer = state_->scene.scene.get<scene::mesh_renderer_component>(target);
        renderer.mesh = mesh_handle;

        if (auto* bounds = state_->scene.scene.try_get<scene::bounds_component>(target))
        {
            bounds->local_bounds = local_bounds;
            bounds->dirty = true;
        }
        else
        {
            state_->scene.scene.emplace<scene::bounds_component>(target, local_bounds, local_bounds, true);
        }

        clear_procedural_mesh_component(state_->scene, target);
        const auto guid = entity_guid_of(state_->scene, target);
        auto* binding = find_asset_binding(state_->scene, guid);
        if (!binding)
        {
            state_->scene.asset_bindings.push_back({.entity = guid});
            binding = &state_->scene.asset_bindings.back();
        }
        binding->source_kind = "imported";
        binding->source = source_reference;
        binding->subresource = selected_mesh.name.empty() ? resolved->path.stem().string() : selected_mesh.name;
    }

    ++state_->scene_revision;
    state_->history.record("Assign Mesh", std::move(before), state_->scene);
    push_event(state_->events, state_->event_sequence, host_event_type::component_changed, "Mesh asset assigned",
               entity);
    return response_with_revisions({.request_id = command.request_id,
                                    .succeeded = true,
                                    .payload_json = "{\"entity\":" + to_json(material_command->entity) + '}'});
}

host_response arc_host::query(const host_query_envelope& query) const
{
    if (!viewport_surfaces_) viewport_surfaces_ = std::make_unique<viewport_surface_registry>();
    auto& surfaces = *viewport_surfaces_;
    const auto viewport_id = viewport_id_from(query.payload);
    viewport_surface_registry::surface_state* viewport_surface =
        viewport_id ? surfaces.find(*viewport_id) : &surfaces.primary();
    if (!viewport_surface)
    {
        host_response response{.request_id = query.request_id, .succeeded = false, .error = "Viewport is not attached"};
        response.scene_revision = state_->scene_revision;
        response.world_epoch = state_->world_epoch;
        response.frame_revision = state_->viewport_frame_index;
        return response;
    }
    if (viewport_surface->preview_kind != asset_preview_kind::none)
        (void)ensure_asset_preview_scene(*state_, *viewport_surface);
    activate_viewport_surface(*state_, *viewport_surface);

    host_response response;
    {
        asset_preview_scene_scope preview_scope(*state_, *viewport_surface);
        response = query_base(query);
    }
    if (!response.succeeded) return response;

    if (std::holds_alternative<host_selected_entity_query>(query.payload))
    {
        auto payload = nlohmann::json::parse(response.payload_json, nullptr, false);
        if (!payload.is_discarded() && payload.is_object())
        {
            const auto& query_scene =
                viewport_surface->preview_scene ? *viewport_surface->preview_scene : state_->scene;
            const auto entity = query_scene.selected_entity;
            if (query_scene.scene.alive(entity))
            {
                const auto& const_query_scene = std::as_const(query_scene.scene);
                if (const auto* procedural = const_query_scene.try_get<procedural_mesh_component>(entity))
                {
                    auto procedural_json =
                        nlohmann::json::parse(procedural_mesh_snapshot_json(*procedural), nullptr, false);
                    if (!procedural_json.is_discarded()) payload["proceduralMesh"] = std::move(procedural_json);
                }
                if (const auto* skeleton = find_imported_skeleton(query_scene, entity))
                {
                    nlohmann::json skeleton_json;
                    skeleton_json["name"] = skeleton->name.empty() ? "Imported Skeleton" : skeleton->name;
                    skeleton_json["selectedJoint"] = viewport_surface->options.selected_skeleton_joint;
                    skeleton_json["joints"] = nlohmann::json::array();
                    for (std::size_t index = 0; index < skeleton->joints.size(); ++index)
                    {
                        const auto& joint = skeleton->joints[index];
                        skeleton_json["joints"].push_back(
                            {{"index", index},
                             {"name", joint.name.empty() ? "Joint " + std::to_string(index) : joint.name},
                             {"parent", joint.parent},
                             {"bindPosition", {joint.bind_position[0], joint.bind_position[1], joint.bind_position[2]}},
                             {"bindRotation",
                              {joint.bind_rotation[0], joint.bind_rotation[1], joint.bind_rotation[2],
                               joint.bind_rotation[3]}},
                             {"bindScale", {joint.bind_scale[0], joint.bind_scale[1], joint.bind_scale[2]}}});
                    }
                    payload["skeleton"] = std::move(skeleton_json);
                }
            }
            response.payload_json = payload.dump();
        }
        return response;
    }

    if (!std::holds_alternative<host_viewport_state_query>(query.payload)) return response;

    auto payload = nlohmann::json::parse(response.payload_json, nullptr, false);
    if (payload.is_discarded() || !payload.is_object()) return response;

    payload["viewportId"] = viewport_surface->options.viewport_id;
    payload["width"] = viewport_surface->options.width;
    payload["height"] = viewport_surface->options.height;
    payload["fps"] = viewport_surface->fps;
    payload["frameTimeMs"] = viewport_surface->frame_time_ms;
    payload["drawCalls"] = viewport_surface->draw_calls;
    payload["frameIndex"] = viewport_surface->local_frame_index;
    payload["submitted"] = viewport_surface->submitted;
    if (viewport_surface->preview_kind != asset_preview_kind::none)
    {
        payload["assetPreviewKind"] = asset_preview_kind_name(viewport_surface->preview_kind);
        payload["assetPreviewGuid"] = assets::to_string(viewport_surface->preview_guid);
        payload["assetPreviewReady"] = (viewport_surface->preview_kind != asset_preview_kind::material &&
                                        viewport_surface->preview_kind != asset_preview_kind::texture) ||
                                       viewport_surface->preview_ready;
        if (viewport_surface->preview_kind == asset_preview_kind::material)
        {
            payload["assetPreviewMesh"] = material_preview_primitive_token(viewport_surface->preview_primitive_type);
            payload["assetPreviewAutoRotate"] = viewport_surface->preview_auto_rotate;
        }
        if (!viewport_surface->preview_error.empty()) payload["assetPreviewError"] = viewport_surface->preview_error;
    }

    const auto& telemetry_scene = viewport_surface->preview_scene ? *viewport_surface->preview_scene : state_->scene;
    const auto stats = arc_model_preview_render_stats(telemetry_scene, *state_->renderer);
    if (viewport_surface->preview_kind == asset_preview_kind::model && viewport_surface->preview_scene)
        arc_append_model_preview_metadata(payload, *viewport_surface->preview_scene);
    payload["viewportTelemetryVersion"] = viewport_render_stats_schema_version;
    payload["triangles"] = stats.triangles;
    payload["verticesComplete"] = stats.vertices_complete;
    if (stats.vertices_complete) payload["vertices"] = stats.vertices;
    if (stats.gpu_memory_available) payload["gpuMemoryBytes"] = stats.gpu_memory_used_bytes;
    if (stats.gpu_memory_budget_bytes != 0) payload["gpuMemoryBudgetBytes"] = stats.gpu_memory_budget_bytes;

    const double fps = payload.value("fps", 0.0);
    payload["frameIntervalMs"] = fps > 0.0 ? 1000.0 / fps : 0.0;
    payload["cpuRenderTimeMs"] = payload.value("frameTimeMs", 0.0);
    response.payload_json = payload.dump();
    return response;
}

host_viewport_frame arc_host::request_viewport(const host_viewport_request& request)
{
    if (!viewport_surfaces_) viewport_surfaces_ = std::make_unique<viewport_surface_registry>();
    auto& surfaces = *viewport_surfaces_;
    const auto viewport_id = normalized_viewport_id(request.viewport_id);
    auto* viewport_surface = surfaces.find(viewport_id);
    if (!viewport_surface) return {.message = "Viewport render skipped: viewport is not attached"};

    if (viewport_surface->preview_kind != asset_preview_kind::none &&
        !ensure_asset_preview_scene(*state_, *viewport_surface) && !viewport_surface->preview_scene)
        return {.message = viewport_surface->preview_error.empty() ? "Asset preview scene is unavailable"
                                                                   : viewport_surface->preview_error};

    if (viewport_surface->preview_kind == asset_preview_kind::material && viewport_surface->preview_scene)
    {
        if (const auto live = surfaces.live_material_previews.find(viewport_surface->preview_guid);
            live != surfaces.live_material_previews.end() &&
            live->second.generation != viewport_surface->preview_live_material_generation)
        {
            if (apply_live_asset_preview_material(*state_, *viewport_surface, live->second.realized))
                viewport_surface->preview_live_material_generation = live->second.generation;
        }
    }

    activate_viewport_surface(*state_, *viewport_surface);
    host_viewport_request routed_request = request;
    routed_request.viewport_id = viewport_id;
    routed_request.frame_index = surfaces.next_renderer_frame_index++;

    std::optional<state::pending_viewport_pick> suspended_pick;
    if (state_->pending_pick && surfaces.pending_pick_surface && *surfaces.pending_pick_surface != viewport_id)
    {
        suspended_pick = std::move(state_->pending_pick);
        state_->pending_pick.reset();
    }

    const auto request_time = std::chrono::steady_clock::now();
    if (viewport_surface->preview_kind == asset_preview_kind::material && viewport_surface->preview_scene)
    {
        if (viewport_surface->preview_auto_rotate)
        {
            if (auto* transform = viewport_surface->preview_scene->scene.try_get<scene::transform_component>(
                    viewport_surface->preview_entity))
            {
                if (viewport_surface->preview_rotation_time.time_since_epoch().count() != 0)
                {
                    const float delta_seconds = std::clamp(
                        std::chrono::duration<float>(request_time - viewport_surface->preview_rotation_time).count(),
                        0.0f, 0.1f);
                    viewport_surface->preview_rotation_radians =
                        std::fmod(viewport_surface->preview_rotation_radians + delta_seconds * 0.35f, math::tau<float>);
                    transform->set_rotation(math::from_axis_angle(math::vector3f{0.0f, 1.0f, 0.0f},
                                                                  viewport_surface->preview_rotation_radians));
                }
                viewport_surface->preview_rotation_time = request_time;
            }
        }
        else
        {
            viewport_surface->preview_rotation_time = {};
        }
    }

    host_viewport_frame response;
    {
        asset_preview_scene_scope preview_scope(*state_, *viewport_surface);
        response = request_viewport_base(routed_request);
    }
    if ((viewport_surface->preview_kind == asset_preview_kind::material ||
         viewport_surface->preview_kind == asset_preview_kind::texture) &&
        viewport_surface->preview_material_ready && response.submitted)
        viewport_surface->preview_ready = true;

    if (suspended_pick)
        state_->pending_pick = std::move(suspended_pick);
    else if (!state_->pending_pick && surfaces.pending_pick_surface == viewport_id)
        surfaces.pending_pick_surface.reset();

    capture_viewport_surface(*state_, *viewport_surface);
    viewport_surface->local_frame_index = request.frame_index;
    viewport_surface->options.frame_index = request.frame_index;
    if (viewport_surface->last_request_time.time_since_epoch().count() != 0)
    {
        const double interval =
            std::chrono::duration<double>(request_time - viewport_surface->last_request_time).count();
        if (interval > 0.0) viewport_surface->fps = 1.0 / interval;
    }
    viewport_surface->last_request_time = request_time;
    return response;
}

host_response in_process_host_session::execute(const host_command_envelope& command)
{
    return host_->execute(command);
}

host_response in_process_host_session::query(const host_query_envelope& query)
{
    return host_->query(query);
}

host_viewport_frame in_process_host_session::request_viewport(const host_viewport_request& request)
{
    return host_->request_viewport(request);
}

} // namespace arc::editor
