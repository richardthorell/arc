#include <arc/editor/procedural_mesh.h>

#include <arc/editor/editor_state.h>
#include <arc/editor/material_library.h>
#include <arc/editor/material_preview_realizer.h>
#include <arc/editor/entity_material_service.h>
#include <arc/diagnostics/diagnostics.h>
#include <arc/render/texture.h>
#include <arc/scene/scene.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace arc::editor
{
namespace
{
using json = nlohmann::json;

constexpr std::string_view material_parameter_prefix = "__arc_material_parameter__";
constexpr std::string_view material_function_prefix = "__arc_material_function__";
constexpr std::string_view instance_name_marker = "__arc_instance_overrides__";
constexpr std::string_view mesh_renderer_component_name = "MeshRenderer";
constexpr std::string_view persisted_override_field = "materialParameterOverrides";

enum class material_parameter_edit_kind : std::uint8_t
{
    scalar,
    vector,
    color,
    texture
};

struct material_parameter_edit
{
    std::uint64_t parameter_id{};
    std::string slot_id;
    std::string name;
    render::shader_parameter_type type{render::shader_parameter_type::float32};
    material_parameter_edit_kind kind{material_parameter_edit_kind::scalar};
    std::vector<float> value;
    std::string texture;
    std::optional<assets::asset_reference> texture_reference;
    bool reset{};
};

struct material_function_edit
{
    std::string slot_id;
    assets::asset_reference function;
    bool reset{};
};

struct pending_parameter_edit
{
    editor_scene_state* scene{};
    ecs::entity entity{};
    procedural_mesh_component dummy{};
    std::optional<material_parameter_edit> material;
    std::optional<material_function_edit> function;
};

struct runtime_material_instance
{
    editor_scene_state* scene{};
    ecs::entity_guid entity{};
    render::material_handle parent{};
    render::material_handle instance{};
};

thread_local pending_parameter_edit pending_edit;
thread_local std::vector<runtime_material_instance> runtime_instances;
thread_local std::string pending_material_edit_error;

void set_material_edit_error(std::string message)
{
    pending_material_edit_error = std::move(message);
    arc::diagnostics::warn("editor.materials", pending_material_edit_error);
}

std::optional<std::string> decode_hex(std::string_view hex)
{
    if (hex.empty() || (hex.size() % 2u) != 0u) return std::nullopt;
    const auto nibble = [](char value) -> int
    {
        if (value >= '0' && value <= '9') return value - '0';
        value = static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
        if (value >= 'a' && value <= 'f') return value - 'a' + 10;
        return -1;
    };

    std::string result;
    result.reserve(hex.size() / 2u);
    for (std::size_t offset = 0; offset < hex.size(); offset += 2u)
    {
        const int high = nibble(hex[offset]);
        const int low = nibble(hex[offset + 1u]);
        if (high < 0 || low < 0) return std::nullopt;
        result.push_back(static_cast<char>((high << 4) | low));
    }
    return result;
}

std::string encode_hex(std::string_view text)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.resize(text.size() * 2u);
    for (std::size_t index = 0; index < text.size(); ++index)
    {
        const auto value = static_cast<unsigned char>(text[index]);
        result[index * 2u] = digits[(value >> 4u) & 0xfu];
        result[index * 2u + 1u] = digits[value & 0xfu];
    }
    return result;
}

std::optional<assets::asset_reference> asset_reference_from_json(const json& value)
{
    if (!value.is_object()) return std::nullopt;
    assets::asset_reference reference;
    const auto guid_text = value.value("guid", std::string{});
    if (!guid_text.empty())
    {
        const auto guid = assets::parse_asset_guid(guid_text);
        if (!guid) return std::nullopt;
        reference.guid = *guid;
    }
    const auto type_text = value.value("expectedType", std::string{});
    if (!type_text.empty())
    {
        const auto type = assets::parse_asset_type_id(type_text);
        if (!type) return std::nullopt;
        reference.expected_type = *type;
    }
    reference.path_hint = value.value("pathHint", std::string{});
    if (!reference.guid.valid() && reference.path_hint.empty()) return std::nullopt;
    return reference;
}

json asset_reference_json(const assets::asset_reference& reference)
{
    json value = {{"guid", reference.guid.valid() ? assets::to_string(reference.guid) : std::string{}},
                  {"pathHint", reference.path_hint}};
    if (reference.expected_type.valid()) value["expectedType"] = assets::to_string(reference.expected_type);
    return value;
}

std::optional<render::shader_parameter_type> material_parameter_type_from_string(std::string_view value) noexcept
{
    if (value == "float") return render::shader_parameter_type::float32;
    if (value == "vec2") return render::shader_parameter_type::float2;
    if (value == "vec3") return render::shader_parameter_type::float3;
    if (value == "vec4") return render::shader_parameter_type::float4;
    if (value == "texture2d") return render::shader_parameter_type::texture_2d;
    return std::nullopt;
}

std::string_view material_parameter_type_name(render::shader_parameter_type type) noexcept
{
    switch (type)
    {
        case render::shader_parameter_type::float32:
            return "float";
        case render::shader_parameter_type::float2:
            return "vec2";
        case render::shader_parameter_type::float3:
            return "vec3";
        case render::shader_parameter_type::float4:
            return "vec4";
        case render::shader_parameter_type::texture_2d:
            return "texture2d";
        default:
            return {};
    }
}

std::optional<material_parameter_edit_kind> material_parameter_kind_from_string(std::string_view value) noexcept
{
    if (value == "scalar") return material_parameter_edit_kind::scalar;
    if (value == "vector") return material_parameter_edit_kind::vector;
    if (value == "color") return material_parameter_edit_kind::color;
    if (value == "texture") return material_parameter_edit_kind::texture;
    return std::nullopt;
}

std::string_view material_parameter_kind_name(material_parameter_edit_kind kind) noexcept
{
    switch (kind)
    {
        case material_parameter_edit_kind::scalar:
            return "scalar";
        case material_parameter_edit_kind::vector:
            return "vector";
        case material_parameter_edit_kind::color:
            return "color";
        case material_parameter_edit_kind::texture:
            return "texture";
    }
    return {};
}

bool material_parameter_edit_metadata_matches(render::shader_parameter_type type,
                                              material_parameter_edit_kind kind) noexcept
{
    switch (kind)
    {
        case material_parameter_edit_kind::scalar:
            return type == render::shader_parameter_type::float32;
        case material_parameter_edit_kind::vector:
            return type == render::shader_parameter_type::float2 || type == render::shader_parameter_type::float3 ||
                   type == render::shader_parameter_type::float4;
        case material_parameter_edit_kind::color:
            return type == render::shader_parameter_type::float3 || type == render::shader_parameter_type::float4;
        case material_parameter_edit_kind::texture:
            return type == render::shader_parameter_type::texture_2d;
    }
    return false;
}

std::optional<material_parameter_edit> parse_material_parameter(std::string_view parameter)
{
    if (!parameter.starts_with(material_parameter_prefix)) return std::nullopt;
    const auto decoded = decode_hex(parameter.substr(material_parameter_prefix.size()));
    if (!decoded) return std::nullopt;
    const auto payload = json::parse(*decoded, nullptr, false);
    if (!payload.is_object() || !payload.contains("name") || !payload["name"].is_string()) return std::nullopt;

    const auto type_found = payload.find("type");
    const auto kind_found = payload.find("kind");
    if (type_found == payload.end() || !type_found->is_string() || kind_found == payload.end() ||
        !kind_found->is_string())
        return std::nullopt;

    const auto type = material_parameter_type_from_string(type_found->get<std::string>());
    if (!type.has_value()) return std::nullopt;
    const auto kind = material_parameter_kind_from_string(kind_found->get<std::string>());
    if (!kind.has_value()) return std::nullopt;

    const auto typed_type = type.value();
    const auto typed_kind = kind.value();
    if (!material_parameter_edit_metadata_matches(typed_type, typed_kind)) return std::nullopt;

    material_parameter_edit edit;
    if (const auto found = payload.find("parameterId"); found != payload.end() && found->is_string())
    {
        try
        {
            edit.parameter_id = std::stoull(found->get<std::string>());
        }
        catch (...)
        {
            return std::nullopt;
        }
    }
    edit.slot_id = payload.value("slotId", std::string{});
    edit.name = payload["name"].get<std::string>();
    edit.type = typed_type;
    edit.kind = typed_kind;
    edit.texture = payload.value("texture", std::string{});
    if (const auto found = payload.find("textureReference"); found != payload.end())
    {
        edit.texture_reference = asset_reference_from_json(*found);
        if (!edit.texture_reference) return std::nullopt;
    }
    edit.reset = payload.value("reset", false);
    if (const auto found = payload.find("value"); found != payload.end())
    {
        if (!found->is_array() || found->size() > 4u) return std::nullopt;
        for (const auto& channel : *found)
        {
            if (!channel.is_number()) return std::nullopt;
            const float value = channel.get<float>();
            if (!std::isfinite(value)) return std::nullopt;
            edit.value.push_back(value);
        }
    }
    return edit.name.empty() ? std::nullopt : std::optional<material_parameter_edit>{std::move(edit)};
}

std::optional<material_function_edit> parse_material_function(std::string_view parameter)
{
    if (!parameter.starts_with(material_function_prefix)) return std::nullopt;
    const auto decoded = decode_hex(parameter.substr(material_function_prefix.size()));
    if (!decoded) return std::nullopt;
    const auto payload = json::parse(*decoded, nullptr, false);
    if (!payload.is_object()) return std::nullopt;

    material_function_edit edit;
    edit.slot_id = payload.value("slotId", std::string{});
    edit.reset = payload.value("reset", false);
    if (const auto found = payload.find("function"); found != payload.end())
    {
        const auto reference = asset_reference_from_json(*found);
        if (reference) edit.function = *reference;
    }
    if (edit.slot_id.empty()) return std::nullopt;
    if (!edit.reset && !edit.function.guid.valid() && edit.function.path_hint.empty()) return std::nullopt;
    return edit;
}

std::string read_text_file(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    std::ostringstream output;
    output << stream.rdbuf();
    return output.str();
}

bool collect_function_paths(const json& graph, std::vector<std::string>& paths)
{
    if (!graph.is_object() || !graph.contains("nodes") || !graph["nodes"].is_array()) return false;
    for (const auto& node : graph["nodes"])
    {
        if (!node.is_object()) continue;
        const auto type = node.value("type", std::string{});
        if (type != "functionCall" && type != "functionSlot") continue;
        const auto values = node.value("values", json::object());
        const auto path = values.value("path", std::string{});
        if (!path.empty()) paths.push_back(path);
        const auto authored_functions = values.find("functions");
        if (authored_functions != values.end() && authored_functions->is_array())
        {
            for (const auto& reference : *authored_functions)
            {
                if (!reference.is_object()) continue;
                const auto referenced_path = reference.value("path", std::string{});
                if (!referenced_path.empty()) paths.push_back(referenced_path);
            }
        }
    }
    return true;
}

json persisted_overrides(const editor_scene_state& scene, ecs::entity_guid entity)
{
    for (const auto& preserved : scene.preserved_component_records)
    {
        if (preserved.entity != entity || preserved.component_name != mesh_renderer_component_name) continue;
        const auto component = json::parse(preserved.json, nullptr, false);
        if (!component.is_object()) break;
        const auto found = component.find(std::string(persisted_override_field));
        return found != component.end() && found->is_array() ? *found : json::array();
    }
    return json::array();
}

void store_persisted_overrides(editor_scene_state& scene, ecs::entity_guid entity, const json& overrides)
{
    for (auto& preserved : scene.preserved_component_records)
    {
        if (preserved.entity != entity || preserved.component_name != mesh_renderer_component_name) continue;
        auto component = json::parse(preserved.json, nullptr, false);
        if (!component.is_object()) component = json::object();
        component[std::string(persisted_override_field)] = overrides;
        preserved.json = component.dump();
        return;
    }

    json component = {{"version", 4}, {std::string(persisted_override_field), overrides}};
    scene.preserved_component_records.push_back(
        {.entity = entity, .component_name = std::string(mesh_renderer_component_name), .json = component.dump()});
}

json edit_to_json(const material_parameter_edit& edit)
{
    json value = {{"name", edit.name},
                  {"type", std::string(material_parameter_type_name(edit.type))},
                  {"kind", std::string(material_parameter_kind_name(edit.kind))}};
    if (edit.parameter_id != 0u) value["parameterId"] = std::to_string(edit.parameter_id);
    if (!edit.slot_id.empty()) value["slotId"] = edit.slot_id;
    if (!edit.value.empty()) value["value"] = edit.value;
    if (edit.kind == material_parameter_edit_kind::texture)
    {
        value["texture"] = edit.texture;
        if (edit.texture_reference) value["textureReference"] = asset_reference_json(*edit.texture_reference);
    }
    return value;
}

json apply_edit(json overrides, const material_parameter_edit& edit)
{
    if (!overrides.is_array()) overrides = json::array();
    overrides.erase(std::remove_if(overrides.begin(), overrides.end(),
                                   [&](const json& entry)
                                   {
                                       if (!entry.is_object() || entry.value("kind", std::string{}) == "function")
                                           return false;
                                       if (edit.parameter_id != 0u)
                                           return entry.value("parameterId", std::string{}) ==
                                                  std::to_string(edit.parameter_id);
                                       return entry.value("name", std::string{}) == edit.name;
                                   }),
                    overrides.end());
    if (!edit.reset) overrides.push_back(edit_to_json(edit));
    return overrides;
}

json apply_function_edit(json overrides, const material_function_edit& edit)
{
    if (!overrides.is_array()) overrides = json::array();
    overrides.erase(std::remove_if(overrides.begin(), overrides.end(),
                                   [&](const json& entry)
                                   {
                                       if (!entry.is_object() || entry.value("slotId", std::string{}) != edit.slot_id)
                                           return false;
                                       return entry.value("kind", std::string{}) == "function" ||
                                              !entry.value("parameterId", std::string{}).empty();
                                   }),
                    overrides.end());
    if (!edit.reset)
        overrides.push_back(
            {{"kind", "function"}, {"slotId", edit.slot_id}, {"function", asset_reference_json(edit.function)}});
    return overrides;
}

bool same_path_suffix(const std::filesystem::path& candidate, std::string_view hint)
{
    if (hint.empty()) return false;
    auto candidate_text = candidate.lexically_normal().generic_string();
    auto hint_text = std::filesystem::path{hint}.lexically_normal().generic_string();
    std::transform(candidate_text.begin(), candidate_text.end(), candidate_text.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    std::transform(hint_text.begin(), hint_text.end(), hint_text.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return candidate_text == hint_text ||
           (candidate_text.size() > hint_text.size() && candidate_text.ends_with("/" + hint_text));
}

runtime_material_instance* runtime_for(editor_scene_state& scene, ecs::entity_guid entity)
{
    const auto found = std::ranges::find_if(runtime_instances, [&](const runtime_material_instance& value)
                                            { return value.scene == &scene && value.entity == entity; });
    return found == runtime_instances.end() ? nullptr : &*found;
}

const editor_material_record* base_material_record(editor_scene_state& scene, ecs::entity entity)
{
    const auto guid = entity_guid_of(scene, entity);
    const auto* runtime = runtime_for(scene, guid);
    const auto* component = scene.scene.try_get<scene::mesh_renderer_component>(entity);
    if (!component) return nullptr;

    if (runtime)
    {
        const auto found =
            std::ranges::find(scene.material_library.materials, runtime->parent, &editor_material_record::material);
        if (found != scene.material_library.materials.end()) return &*found;
    }

    for (const auto& record : scene.material_library.materials)
    {
        if (record.asset.name.find(instance_name_marker) != std::string::npos) continue;
        if (record.material == component->material) return &record;
    }

    // Runtime instance tracking is intentionally rebuilt during scene synchronization. During that window the
    // component can still reference the previous instance handle, so recover its parent from the synthetic instance
    // record. Synthetic records retain the base material path, which gives us a stable identity even without an asset
    // binding (for example, immediately after history restore or scene reload).
    const auto instance_record =
        std::ranges::find(scene.material_library.materials, component->material, &editor_material_record::material);
    if (instance_record != scene.material_library.materials.end() &&
        instance_record->asset.name.find(instance_name_marker) != std::string::npos)
    {
        const auto base =
            std::ranges::find_if(scene.material_library.materials,
                                 [&](const editor_material_record& value)
                                 {
                                     return value.asset.name.find(instance_name_marker) == std::string::npos &&
                                            value.path.lexically_normal() == instance_record->path.lexically_normal();
                                 });
        if (base != scene.material_library.materials.end()) return &*base;
    }

    if (const auto* binding = find_asset_binding(scene, guid); binding && !binding->material.path_hint.empty())
    {
        for (const auto& record : scene.material_library.materials)
        {
            if (record.asset.name.find(instance_name_marker) != std::string::npos) continue;
            if (same_path_suffix(record.path, binding->material.path_hint)) return &record;
        }
    }
    return nullptr;
}

std::filesystem::path resolve_texture_path(const editor_scene_state& scene, const editor_material_record& material,
                                           std::string_view path)
{
    if (path.empty()) return {};
    std::filesystem::path authored{path};
    if (authored.is_absolute()) return authored.lexically_normal();

    auto authored_text = authored.generic_string();
    if (authored_text.starts_with("builtin/"))
    {
        authored = std::filesystem::path{authored_text.substr(std::string_view{"builtin/"}.size())};
    }
    else
    {
        if (!scene.project_root.empty())
        {
            const auto candidate = (scene.project_root / authored).lexically_normal();
            std::error_code ec;
            if (std::filesystem::exists(candidate, ec) && !ec) return candidate;
        }
        for (const auto& root : scene.project_asset_roots)
        {
            const auto candidate = (root / authored).lexically_normal();
            std::error_code ec;
            if (std::filesystem::exists(candidate, ec) && !ec) return candidate;

            const auto root_name = root.filename().generic_string();
            if (!root_name.empty() && authored.begin() != authored.end() &&
                (*authored.begin()).generic_string() == root_name)
            {
                auto relative = authored.lexically_relative(std::filesystem::path{root_name});
                const auto rooted_candidate = (root / relative).lexically_normal();
                ec.clear();
                if (std::filesystem::exists(rooted_candidate, ec) && !ec) return rooted_candidate;
            }
        }
    }

    auto directory = material.path.parent_path();
    for (auto current = directory; !current.empty(); current = current.parent_path())
    {
        const auto candidate = (current / authored).lexically_normal();
        std::error_code ec;
        if (std::filesystem::exists(candidate, ec) && !ec) return candidate;
        const auto parent = current.parent_path();
        if (parent == current) break;
    }
    return (directory / authored).lexically_normal();
}

std::filesystem::path resolve_asset_reference_path(const editor_scene_state& scene,
                                                   const editor_material_record& material,
                                                   const assets::asset_reference& reference)
{
    if (reference.guid.valid())
    {
        if (!scene.asset_registry) return {};
        const auto asset = scene.asset_registry->find(reference);
        if (!asset) return {};

        auto source = std::filesystem::path{asset->source_path};
        const auto normalized = assets::normalize_asset_path(source);
        if (asset->read_only)
        {
            auto relative = source;
            if (normalized == "builtin") return {};
            if (normalized.starts_with("builtin/"))
                relative = std::filesystem::path{normalized}.lexically_relative("builtin");
            // Resolve against the registry that supplied this GUID, not a scene's
            // potentially older copy of the editor's built-in mount list.
            for (const auto& root : scene.asset_registry->config().read_only_source_roots)
            {
                const auto candidate = (root / relative).lexically_normal();
                std::error_code ec;
                if (std::filesystem::is_regular_file(candidate, ec) && !ec) return candidate;
            }
            return {};
        }
        // A registered source is project-relative (or absolute for an external
        // root). Do not guess a different file relative to the material when it
        // is missing: the GUID, not a similarly named path, owns the binding.
        return (scene.asset_registry->config().project_root / source).lexically_normal();
    }

    return reference.path_hint.empty() ? std::filesystem::path{}
                                       : resolve_texture_path(scene, material, reference.path_hint);
}

render::texture_handle ensure_override_texture(editor_scene_state& scene, render::renderer& renderer,
                                               const editor_material_record& material,
                                               const assets::asset_reference& reference,
                                               render::texture_semantic semantic, std::string* error = nullptr)
{
    auto resolved = resolve_asset_reference_path(scene, material, reference);
    const auto asset = scene.asset_registry ? scene.asset_registry->find(reference) : std::nullopt;
    const auto identity =
        assets::to_string(reference.guid) + (asset ? " ('" + asset->source_path.generic_string() + "')" : "");
    if (resolved.empty())
    {
        if (error)
            *error = "Texture " + identity +
                     " has no available source in its registered content roots; restore or reimport the asset";
        return {};
    }
    std::error_code ec;
    auto key = std::filesystem::absolute(resolved, ec).lexically_normal();
    if (ec) key = resolved.lexically_normal();
    key += "#material-parameter-" + std::to_string(static_cast<unsigned>(semantic));
    for (const auto& [texture_path, handle] : scene.material_library.textures)
        if (texture_path == key) return handle;

    auto loaded = render::load_texture_asset(resolved);
    if (!loaded.succeeded())
    {
        if (error) *error = "Texture " + identity + " could not be loaded: " + loaded.message;
        arc::diagnostics::warn("editor.materials", "Material instance texture could not be loaded: " +
                                                       resolved.generic_string() + " (" + loaded.message + ")");
        return {};
    }
    loaded.texture.semantic = semantic;
    loaded.texture.color_space = render::required_color_space(loaded.texture.semantic);
    const auto handle = renderer.create_texture(std::move(loaded.texture));
    if (handle.valid())
        scene.material_library.textures.push_back({std::move(key), handle});
    else if (error)
        *error = "Texture " + identity + " could not be published to the renderer";
    return handle;
}

render::texture_handle ensure_override_texture(editor_scene_state& scene, render::renderer& renderer,
                                               const editor_material_record& material, std::string_view path,
                                               render::texture_semantic semantic)
{
    if (path.empty()) return {};
    auto resolved = resolve_texture_path(scene, material, path);
    std::error_code ec;
    auto key = std::filesystem::absolute(resolved, ec).lexically_normal();
    if (ec) key = resolved.lexically_normal();
    key += "#material-parameter-" + std::to_string(static_cast<unsigned>(semantic));
    for (const auto& [texture_path, handle] : scene.material_library.textures)
        if (texture_path == key) return handle;

    auto loaded = render::load_texture_asset(resolved);
    if (!loaded.succeeded())
    {
        arc::diagnostics::warn("editor.materials", "Material instance texture could not be loaded: " +
                                                       resolved.generic_string() + " (" + loaded.message + ")");
        return {};
    }
    loaded.texture.semantic = semantic;
    loaded.texture.color_space = render::required_color_space(loaded.texture.semantic);
    const auto handle = renderer.create_texture(std::move(loaded.texture));
    if (handle.valid()) scene.material_library.textures.push_back({std::move(key), handle});
    return handle;
}

render::texture_semantic parameter_texture_semantic(const render::material_descriptor& material,
                                                    render::shader_parameter_id parameter)
{
    if (material.runtime_program)
    {
        const auto& bindings = material.runtime_program->texture_bindings;
        const auto binding =
            std::ranges::find(bindings, parameter, &render::material_runtime_texture_binding::parameter_id);
        if (binding != bindings.end()) return binding->semantic;
    }
    return render::texture_semantic::generic_color;
}

std::optional<render::material_parameter_value> override_value(editor_scene_state& scene, render::renderer& renderer,
                                                               const editor_material_record& base,
                                                               const render::shader_parameter_descriptor& parameter,
                                                               const json& authored,
                                                               const render::material_descriptor& material)
{
    const auto values = authored.value("value", std::vector<float>{});
    const auto finite = [](const std::vector<float>& source, std::size_t count)
    { return source.size() == count && std::ranges::all_of(source, [](float value) { return std::isfinite(value); }); };

    switch (parameter.type)
    {
        case render::shader_parameter_type::float32:
            if (finite(values, 1u)) return values[0];
            break;
        case render::shader_parameter_type::float2:
            if (finite(values, 2u)) return math::vector2f{values[0], values[1]};
            break;
        case render::shader_parameter_type::float3:
            if (finite(values, 3u)) return math::vector3f{values[0], values[1], values[2]};
            break;
        case render::shader_parameter_type::float4:
            if (finite(values, 4u)) return math::vector4f{values[0], values[1], values[2], values[3]};
            break;
        case render::shader_parameter_type::texture_2d:
        {
            if (const auto found = authored.find("textureReference"); found != authored.end())
            {
                const auto reference = asset_reference_from_json(*found);
                if (!reference) return std::nullopt;
                return render::resource_handle{ensure_override_texture(
                    scene, renderer, base, *reference, parameter_texture_semantic(material, parameter.id))};
            }
            return render::resource_handle{ensure_override_texture(scene, renderer, base,
                                                                   authored.value("texture", std::string{}),
                                                                   parameter_texture_semantic(material, parameter.id))};
        }
        default:
            break;
    }
    return std::nullopt;
}

std::optional<render::material_parameter_value>
authored_instance_value(editor_scene_state& scene, render::renderer& renderer, const editor_material_record& base,
                        const render::shader_parameter_descriptor& parameter, const json& value,
                        const render::material_descriptor& material)
{
    const auto number_array = [&](std::size_t count) -> std::optional<std::vector<float>>
    {
        if (!value.is_array() || value.size() != count) return std::nullopt;
        std::vector<float> result;
        result.reserve(count);
        for (const auto& component : value)
        {
            if (!component.is_number()) return std::nullopt;
            const auto number = component.get<float>();
            if (!std::isfinite(number)) return std::nullopt;
            result.push_back(number);
        }
        return result;
    };

    switch (parameter.type)
    {
        case render::shader_parameter_type::float32:
            if (value.is_number()) return value.get<float>();
            break;
        case render::shader_parameter_type::float2:
            if (const auto values = number_array(2u)) return math::vector2f{(*values)[0], (*values)[1]};
            break;
        case render::shader_parameter_type::float3:
            if (const auto values = number_array(3u)) return math::vector3f{(*values)[0], (*values)[1], (*values)[2]};
            break;
        case render::shader_parameter_type::float4:
            if (const auto values = number_array(4u))
                return math::vector4f{(*values)[0], (*values)[1], (*values)[2], (*values)[3]};
            break;
        case render::shader_parameter_type::texture_2d:
            if (value.is_object())
            {
                auto reference = asset_reference_from_json(value);
                if (!reference ||
                    (reference->expected_type.valid() && reference->expected_type != assets::asset_types::texture_2d))
                    return std::nullopt;
                reference->expected_type = assets::asset_types::texture_2d;
                return render::resource_handle{ensure_override_texture(
                    scene, renderer, base, *reference, parameter_texture_semantic(material, parameter.id))};
            }
            if (value.is_string())
                return render::resource_handle{
                    ensure_override_texture(scene, renderer, base, value.get<std::string>(),
                                            parameter_texture_semantic(material, parameter.id))};
            break;
        default:
            break;
    }
    return std::nullopt;
}

std::optional<material_preview_descriptor_result> realize_function_specialization(editor_scene_state& scene,
                                                                                  render::renderer& renderer,
                                                                                  const editor_material_record& base,
                                                                                  const json& overrides)
{
    struct selected_function
    {
        std::string guid;
        std::string path;
    };

    std::map<std::string, selected_function> selections;
    for (const auto& entry : overrides)
    {
        if (!entry.is_object() || entry.value("kind", std::string{}) != "function") continue;
        const auto slot_id = entry.value("slotId", std::string{});
        const auto function = entry.value("function", json::object());
        const auto reference = asset_reference_from_json(function);
        if (slot_id.empty() || !reference)
            return material_preview_descriptor_result{.message = "Invalid entity Material Function reference"};
        const auto source_path = resolve_asset_reference_path(scene, base, *reference);
        if (source_path.empty())
            return material_preview_descriptor_result{.message = "Selected Material Function source is unavailable"};
        selections[slot_id] = {
            .guid = reference->guid.valid() ? assets::to_string(reference->guid) : source_path.generic_string(),
            .path = source_path.generic_string(),
        };
    }
    if (selections.empty()) return std::nullopt;

    editor_material_record source_base = base;
    auto source = read_text_file(base.path);
    auto document = json::parse(source, nullptr, false);

    auto extension = base.path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (extension == ".arcmatinst")
    {
        const auto instance = document;
        if (source.empty() || instance.is_discarded() || !instance.is_object())
            return material_preview_descriptor_result{.message = "Material Instance source is unavailable"};

        const auto parent = instance.value("parent", json::object());
        const auto parent_reference = asset_reference_from_json(parent);
        if (!parent_reference)
            return material_preview_descriptor_result{.message = "Material Instance parent reference is unavailable"};
        source_base.path = resolve_asset_reference_path(scene, base, *parent_reference);
        source = read_text_file(source_base.path);
        document = json::parse(source, nullptr, false);
        if (source.empty() || document.is_discarded() || !document.is_object() || !document.contains("graph"))
            return material_preview_descriptor_result{.message = "Material Instance parent source is unavailable"};

        const auto authored_functions = instance.value("functionOverrides", json::array());
        if (authored_functions.is_array())
        {
            for (const auto& authored : authored_functions)
            {
                if (!authored.is_object()) continue;
                const auto slot_id = authored.value("slotId", std::string{});
                const auto function = authored.value("function", json::object());
                const auto reference = asset_reference_from_json(function);
                if (slot_id.empty() || !reference) continue;
                const auto source_path = resolve_asset_reference_path(scene, source_base, *reference);
                if (source_path.empty()) continue;
                if (!selections.contains(slot_id))
                    selections[slot_id] = {
                        .guid =
                            reference->guid.valid() ? assets::to_string(reference->guid) : source_path.generic_string(),
                        .path = source_path.generic_string(),
                    };
            }
        }
    }

    if (source.empty() || document.is_discarded() || !document.is_object() || !document.contains("graph"))
        return material_preview_descriptor_result{.message =
                                                      "Material source is unavailable for Function specialization"};

    std::vector<std::string> pending;
    if (!collect_function_paths(document["graph"], pending))
        return material_preview_descriptor_result{.message = "Material graph is malformed while resolving Functions"};

    std::vector<render::tools::material_function_slot_override> slot_overrides;
    std::vector<selected_function> selected;
    slot_overrides.reserve(selections.size());
    selected.reserve(selections.size());
    for (const auto& [slot_id, function] : selections)
    {
        slot_overrides.push_back({.slot_id = slot_id, .function_path = function.path});
        selected.push_back(function);
        pending.push_back(function.path);
    }

    std::vector<render::tools::material_function_source> functions;
    std::set<std::string> visited;
    for (std::size_t index = 0; index < pending.size(); ++index)
    {
        const auto source_path = resolve_texture_path(scene, source_base, pending[index]);
        auto key = source_path.lexically_normal().generic_string();
        std::transform(key.begin(), key.end(), key.begin(),
                       [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
        if (!visited.insert(key).second) continue;

        const auto function_source = read_text_file(source_path);
        const auto function_document = json::parse(function_source, nullptr, false);
        if (function_source.empty() || function_document.is_discarded() || !function_document.is_object())
            return material_preview_descriptor_result{.message = "Material Function could not be loaded: " + key};

        std::string identity = key;
        if (const auto metadata = assets::load_asset_metadata(assets::metadata_path_for(source_path)); metadata)
            identity = assets::to_string(metadata.value().guid);
        for (const auto& replacement : selected)
            if (same_path_suffix(source_path, replacement.path))
            {
                identity = replacement.guid;
                break;
            }

        functions.push_back(
            {.path = source_path.generic_string(), .identity = std::move(identity), .source = function_source});
        if (function_document.contains("graph")) collect_function_paths(function_document["graph"], pending);
    }

    auto realized =
        realize_material_preview_descriptor(source, base.asset.name + " Instance", functions, slot_overrides);
    if (realized.succeeded)
    {
        const auto asset_root = source_base.path.parent_path().parent_path();
        resolve_material_runtime_textures(scene.material_library, renderer, asset_root, source_base.path,
                                          realized.texture_sources, realized.material);
    }
    return realized;
}

bool realize_overrides(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity, const json& overrides,
                       const material_parameter_edit* requested = nullptr)
{
    auto* component = scene.scene.try_get<scene::mesh_renderer_component>(entity);
    if (!component)
    {
        set_material_edit_error("Material override target has no mesh renderer");
        return false;
    }
    const auto guid = entity_guid_of(scene, entity);
    const auto* base_pointer = base_material_record(scene, entity);
    if (!base_pointer)
    {
        set_material_edit_error("Could not resolve the entity's authored base material");
        return false;
    }
    const editor_material_record base = *base_pointer;

    if (!overrides.is_array() || overrides.empty())
    {
        component->material = base.material;
        runtime_instances.erase(std::remove_if(runtime_instances.begin(), runtime_instances.end(),
                                               [&](const runtime_material_instance& value)
                                               { return value.scene == &scene && value.entity == guid; }),
                                runtime_instances.end());
        return true;
    }

    render::material_descriptor specialized_material = base.asset.material;
    bool function_specialized = false;
    if (const auto specialized = realize_function_specialization(scene, renderer, base, overrides))
    {
        if (!specialized->succeeded)
        {
            set_material_edit_error("Material Function specialization failed: " + specialized->message);
            return false;
        }
        specialized_material = specialized->material;
        function_specialized = true;
    }

    if (!specialized_material.runtime_program)
    {
        set_material_edit_error("Material instance requires a compiled parameter layout for '" + base.asset.name + "'");
        return false;
    }

    auto parameter_layout = specialized_material.runtime_program->parameters;
    for (const auto& binding : specialized_material.runtime_program->texture_bindings)
    {
        if (!binding.parameter_id.valid()) continue;
        if (std::ranges::find(parameter_layout, binding.parameter_id, &render::shader_parameter_descriptor::id) !=
            parameter_layout.end())
            continue;
        parameter_layout.push_back({.id = binding.parameter_id, .name = "Texture", .type = binding.type, .size = 0});
    }

    // Recovery may skip stale entries loaded from old scenes, but an explicit new edit must
    // never succeed by being silently ignored. Validate it before replacing any runtime binding.
    if (requested)
    {
        const auto parameter =
            requested->parameter_id != 0
                ? std::ranges::find(parameter_layout, render::shader_parameter_id{requested->parameter_id},
                                    &render::shader_parameter_descriptor::id)
                : std::ranges::find(parameter_layout, requested->name, &render::shader_parameter_descriptor::name);
        if (parameter == parameter_layout.end() || parameter->type != requested->type ||
            (!requested->reset &&
             !override_value(scene, renderer, base, *parameter, edit_to_json(*requested), specialized_material)))
        {
            set_material_edit_error("Requested material parameter is missing or has an incompatible value");
            return false;
        }
    }

    render::material_instance_descriptor instance;
    instance.parent = base.material;
    instance.name = base.asset.name + " Instance";

    auto base_extension = base.path.extension().string();
    std::transform(base_extension.begin(), base_extension.end(), base_extension.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (function_specialized && base_extension == ".arcmatinst")
    {
        const auto authored_instance = json::parse(read_text_file(base.path), nullptr, false);
        if (authored_instance.is_object())
        {
            const auto parameter_overrides = authored_instance.value("parameterOverrides", json::array());
            if (parameter_overrides.is_array())
            {
                for (const auto& authored : parameter_overrides)
                {
                    if (!authored.is_object() || !authored.contains("parameterId") || !authored.contains("value"))
                        continue;
                    std::uint64_t parameter_id{};
                    try
                    {
                        parameter_id = std::stoull(authored["parameterId"].get<std::string>());
                    }
                    catch (...)
                    {
                        continue;
                    }
                    const auto layout = std::ranges::find(parameter_layout, render::shader_parameter_id{parameter_id},
                                                          &render::shader_parameter_descriptor::id);
                    if (layout == parameter_layout.end()) continue;
                    const auto value = authored_instance_value(scene, renderer, base, *layout, authored["value"],
                                                               specialized_material);
                    if (!value) continue;
                    instance.overrides.push_back({.id = layout->id, .name = layout->name, .value = *value});
                }
            }
        }
    }

    for (const auto& authored : overrides)
    {
        if (!authored.is_object() || authored.value("kind", std::string{}) == "function") continue;
        const auto name = authored.value("name", std::string{});
        const auto parameter_id_text = authored.value("parameterId", std::string{});
        std::uint64_t parameter_id{};
        if (!parameter_id_text.empty())
        {
            try
            {
                parameter_id = std::stoull(parameter_id_text);
            }
            catch (...)
            {
                parameter_id = 0u;
            }
        }
        const auto layout = parameter_id != 0u
                                ? std::ranges::find(parameter_layout, render::shader_parameter_id{parameter_id},
                                                    &render::shader_parameter_descriptor::id)
                                : std::ranges::find(parameter_layout, name, &render::shader_parameter_descriptor::name);
        if (layout == parameter_layout.end())
        {
            arc::diagnostics::warn("editor.materials", "Ignoring stale material instance parameter '" + name + "'");
            continue;
        }
        const auto value = override_value(scene, renderer, base, *layout, authored, specialized_material);
        if (!value)
        {
            arc::diagnostics::warn("editor.materials",
                                   "Ignoring incompatible material instance parameter '" + name + "'");
            continue;
        }
        instance.overrides.push_back({.id = layout->id, .name = name, .value = *value});
    }

    render::material_definition_descriptor definition;
    definition.material = specialized_material;
    definition.parameter_layout = parameter_layout;
    auto resolved = render::resolve_material_instance(definition, instance);
    if (!resolved)
    {
        set_material_edit_error("Material instance could not be resolved: " + resolved.error().message);
        return false;
    }
    const auto resolved_descriptor = resolved.value();

    auto* runtime = runtime_for(scene, guid);
    render::material_handle instance_handle{};
    if (runtime && renderer.material_alive(runtime->instance))
    {
        instance_handle = runtime->instance;
        if (!renderer.update_material(instance_handle, std::move(resolved).value()))
        {
            set_material_edit_error("Renderer rejected the updated material instance");
            return false;
        }
        runtime->parent = base.material;
    }
    else
    {
        instance_handle = renderer.create_material(std::move(resolved).value());
        if (!instance_handle.valid())
        {
            set_material_edit_error("Renderer could not create the material instance");
            return false;
        }
        runtime_instances.push_back(
            {.scene = &scene, .entity = guid, .parent = base.material, .instance = instance_handle});
    }
    component->material = instance_handle;

    const std::string encoded = encode_hex(overrides.dump());
    const std::string instance_asset_name = base.asset.name + std::string(instance_name_marker) + encoded;
    auto record =
        std::ranges::find(scene.material_library.materials, instance_handle, &editor_material_record::material);
    if (record == scene.material_library.materials.end())
    {
        auto asset = base.asset;
        asset.name = instance_asset_name;
        asset.material = resolved_descriptor;
        scene.material_library.materials.push_back({base.path, std::move(asset), instance_handle});
    }
    else
    {
        record->path = base.path;
        record->asset = base.asset;
        record->asset.name = instance_asset_name;
        record->asset.material = resolved_descriptor;
    }
    return true;
}

bool apply_material_edit(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity,
                         const material_parameter_edit& edit)
{
    pending_material_edit_error.clear();
    const auto guid = entity_guid_of(scene, entity);
    if (!guid.valid()) return false;
    auto overrides = apply_edit(persisted_overrides(scene, guid), edit);
    if (!realize_overrides(scene, renderer, entity, overrides, &edit)) return false;
    store_persisted_overrides(scene, guid, overrides);
    return true;
}

bool apply_function_edit(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity,
                         const material_function_edit& edit)
{
    pending_material_edit_error.clear();
    const auto guid = entity_guid_of(scene, entity);
    if (!guid.valid()) return false;
    auto overrides = apply_function_edit(persisted_overrides(scene, guid), edit);
    if (!realize_overrides(scene, renderer, entity, overrides)) return false;
    store_persisted_overrides(scene, guid, overrides);
    return true;
}

} // namespace

bool set_entity_material_parameter(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity,
                                   render::shader_parameter_id parameter, std::span<const float> values,
                                   const assets::asset_reference* texture, bool reset, std::string& error,
                                   std::string slot_id, bool clear_texture)
{
    error.clear();
    if (clear_texture && (reset || texture || !values.empty()))
    {
        error = "Clear texture cannot include a value or reset inheritance";
        return false;
    }
    if (!parameter.valid())
    {
        error = "A stable material parameter ID is required";
        return false;
    }
    const auto* component = scene.scene.try_get<scene::mesh_renderer_component>(entity);
    if (!component)
    {
        error = "Material override target has no mesh renderer";
        return false;
    }
    const auto record =
        std::ranges::find(scene.material_library.materials, component->material, &editor_material_record::material);
    if (record == scene.material_library.materials.end() || !record->asset.material.runtime_program)
    {
        error = "The entity has no inspectable realized material generation";
        return false;
    }
    // Textures live in resource bindings, not the numeric parameter block.
    // Validate both kinds using the same stable compiler identity.
    auto layout = record->asset.material.runtime_program->parameters;
    for (const auto& binding : record->asset.material.runtime_program->texture_bindings)
        if (binding.parameter_id.valid() &&
            std::ranges::find(layout, binding.parameter_id, &render::shader_parameter_descriptor::id) == layout.end())
            layout.push_back({.id = binding.parameter_id, .name = "Texture", .type = binding.type});
    const auto found = std::ranges::find(layout, parameter, &render::shader_parameter_descriptor::id);
    if (found == layout.end())
    {
        error = "Parameter ID is not exposed by this material generation";
        return false;
    }
    material_parameter_edit edit{.parameter_id = parameter.representation(),
                                 .name = found->name,
                                 .type = found->type,
                                 .value = std::vector<float>(values.begin(), values.end()),
                                 .reset = reset};
    edit.slot_id = std::move(slot_id);
    if (found->type == render::shader_parameter_type::texture_2d)
    {
        edit.kind = material_parameter_edit_kind::texture;
        if (!values.empty() || (!reset && !clear_texture && (!texture || !texture->guid.valid())))
        {
            error = "Texture parameters require a GUID-backed texture reference";
            return false;
        }
        if (!reset && !clear_texture)
        {
            auto reference = *texture;
            reference.expected_type = assets::asset_types::texture_2d;
            if (!scene.asset_registry || !scene.asset_registry->find(reference))
            {
                error = "Texture GUID does not resolve to a Texture2D asset";
                return false;
            }
            const auto* base = base_material_record(scene, entity);
            std::string texture_error;
            if (!base ||
                !ensure_override_texture(scene, renderer, *base, reference,
                                         parameter_texture_semantic(record->asset.material, parameter), &texture_error)
                     .valid())
            {
                error =
                    (base ? texture_error : "Material parent is unavailable") + "; previous material override retained";
                return false;
            }
            edit.texture_reference = std::move(reference);
        }
    }
    else
    {
        const std::size_t count = found->type == render::shader_parameter_type::float32  ? 1
                                  : found->type == render::shader_parameter_type::float2 ? 2
                                  : found->type == render::shader_parameter_type::float3 ? 3
                                  : found->type == render::shader_parameter_type::float4 ? 4
                                                                                         : 0;
        if (clear_texture || !count || texture || (!reset && values.size() != count) ||
            std::ranges::any_of(values, [](float value) { return !std::isfinite(value); }))
        {
            error = "Parameter value shape is unsupported or does not match compiler metadata";
            return false;
        }
        edit.kind = count == 1 ? material_parameter_edit_kind::scalar : material_parameter_edit_kind::vector;
        if (!reset && found->has_range &&
            std::ranges::any_of(values, [&](float value) { return value < found->minimum || value > found->maximum; }))
        {
            error = "Parameter value is outside the declared range";
            return false;
        }
    }
    if (!apply_material_edit(scene, renderer, entity, edit))
    {
        error = pending_material_edit_error;
        return false;
    }
    return true;
}

bool select_entity_material_function(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity,
                                     const std::string& slot, const assets::asset_reference& function,
                                     std::string& error)
{
    auto reference = function;
    reference.expected_type = assets::asset_types::material_function;
    if (slot.empty() || !reference.guid.valid() || !scene.asset_registry || !scene.asset_registry->find(reference))
    {
        error = "Function selection requires a registered Material Function GUID and slot ID";
        return false;
    }
    if (!apply_function_edit(scene, renderer, entity, {.slot_id = slot, .function = reference}))
    {
        error = pending_material_edit_error;
        return false;
    }
    return true;
}

bool reset_entity_material_function(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity,
                                    const std::string& slot, std::string& error)
{
    error.clear();
    if (slot.empty() || !scene.scene.has<scene::mesh_renderer_component>(entity))
    {
        error = "Function reset requires an editable material and slot ID";
        return false;
    }
    if (!apply_function_edit(scene, renderer, entity, {.slot_id = slot, .reset = true}))
    {
        error = pending_material_edit_error;
        return false;
    }
    return true;
}

void clear_entity_material_overrides(editor_scene_state& scene, ecs::entity entity)
{
    const auto guid = entity_guid_of(scene, entity);
    store_persisted_overrides(scene, guid, json::array());
    std::erase_if(runtime_instances, [&](const auto& entry) { return entry.scene == &scene && entry.entity == guid; });
}

std::string entity_material_overrides_json(const editor_scene_state& scene, ecs::entity entity)
{
    return persisted_overrides(scene, entity_guid_of(scene, entity)).dump();
}

procedural_mesh_component* ensure_procedural_or_material_parameter_component(editor_scene_state& scene,
                                                                             ecs::entity entity)
{
    pending_edit = {};
    if (!scene.scene.has<scene::mesh_renderer_component>(entity)) return nullptr;
    pending_edit.scene = &scene;
    pending_edit.entity = entity;
    if (auto* procedural = ensure_procedural_mesh_component(scene, entity)) return procedural;
    return &pending_edit.dummy;
}

bool set_procedural_or_material_parameter(procedural_mesh_component& component, std::string_view parameter,
                                          double value)
{
    if (pending_edit.scene && parameter.starts_with(material_parameter_prefix))
    {
        pending_edit.material = parse_material_parameter(parameter);
        return pending_edit.material.has_value();
    }
    if (pending_edit.scene && parameter.starts_with(material_function_prefix))
    {
        pending_edit.function = parse_material_function(parameter);
        return pending_edit.function.has_value();
    }
    return set_procedural_mesh_parameter(component, parameter, value);
}

bool regenerate_procedural_or_material_parameter(editor_scene_state& scene, render::renderer& renderer,
                                                 ecs::entity entity)
{
    if (pending_edit.scene == &scene && pending_edit.entity == entity && pending_edit.material)
    {
        const auto edit = std::move(*pending_edit.material);
        pending_edit = {};
        return apply_material_edit(scene, renderer, entity, edit);
    }
    if (pending_edit.scene == &scene && pending_edit.entity == entity && pending_edit.function)
    {
        const auto edit = std::move(*pending_edit.function);
        pending_edit = {};
        return apply_function_edit(scene, renderer, entity, edit);
    }
    pending_edit = {};
    return regenerate_procedural_mesh(scene, renderer, entity);
}

const std::string& last_material_instance_bridge_error() noexcept
{
    return pending_material_edit_error;
}

void synchronize_procedural_and_material_instances(editor_scene_state& scene, render::renderer& renderer)
{
    synchronize_procedural_mesh_components(scene, renderer);
    runtime_instances.erase(std::remove_if(runtime_instances.begin(), runtime_instances.end(),
                                           [&](const runtime_material_instance& value)
                                           { return value.scene == &scene; }),
                            runtime_instances.end());

    for (const auto& preserved : scene.preserved_component_records)
    {
        if (preserved.component_name != mesh_renderer_component_name) continue;
        const auto entity = find_entity_by_guid(scene, preserved.entity);
        if (!scene.scene.alive(entity) || !scene.scene.has<scene::mesh_renderer_component>(entity)) continue;
        const auto component = json::parse(preserved.json, nullptr, false);
        if (!component.is_object()) continue;
        const auto found = component.find(std::string(persisted_override_field));
        if (found == component.end() || !found->is_array() || found->empty()) continue;
        (void)realize_overrides(scene, renderer, entity, *found);
    }
}

} // namespace arc::editor
