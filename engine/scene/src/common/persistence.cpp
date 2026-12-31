#include <arc/scene/persistence.h>

#include <arc/ecs/partition.h>
#include <arc/ecs/prefab.h>
#include <arc/scene/components.h>
#include <arc/scene/environment.h>
#include <arc/scene/terrain.h>

#include <array>
#include <algorithm>
#include <iterator>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace arc::scene
{
namespace
{

constexpr std::pair<std::string_view, std::string_view> mesh_field_aliases[]{
    {"castsShadows", "casts_shadows"},
    {"receivesShadows", "receives_shadows"},
    {"shadowLodBias", "shadow_lod_bias"},
    {"maximumShadowDistance", "maximum_shadow_distance"},
    {"representationPolicy", "representation"},
    {"affectsIndirectLighting", "affects_indirect_lighting"},
    {"surfaceCardDensityBias", "surface_card_density_bias"},
    {"distanceFieldResolutionBias", "distance_field_resolution_bias"},
    {"visibleInHardwareTracing", "visible_in_hardware_tracing"},
    {"motionVectors", "motion_vectors"},
    {"receiveDecals", "receive_decals"},
    {"occlusionCulling", "occlusion_culling"},
    {"boundsScale", "bounds_scale"},
    {"minimumDrawDistance", "minimum_draw_distance"},
    {"maximumDrawDistance", "maximum_draw_distance"},
    {"forcedLod", "forced_lod"},
    {"lodBias", "lod_bias"},
};

template <class Component>
bool register_component(persistence::component_persistence_registry& registry,
                        std::initializer_list<std::string> names = {})
{
    return registry.register_component({&ecs::component_metadata<Component>(), std::vector<std::string>(names)});
}

persistence::archive_value mesh_bool(bool value)
{
    persistence::archive_value result;
    result.kind = persistence::archive_value_kind::boolean;
    result.boolean = value;
    return result;
}

persistence::archive_value mesh_float(float value)
{
    persistence::archive_value result;
    result.kind = persistence::archive_value_kind::floating_point;
    result.floating_point = value;
    return result;
}

persistence::archive_value mesh_int(std::int32_t value)
{
    persistence::archive_value result;
    result.kind = persistence::archive_value_kind::signed_integer;
    result.signed_integer = value;
    return result;
}

bool read_mesh_bool(const persistence::archive_value& value, bool& result)
{
    if (value.kind != persistence::archive_value_kind::boolean) return false;
    result = value.boolean;
    return true;
}

bool read_mesh_float(const persistence::archive_value& value, float& result)
{
    double number{};
    switch (value.kind)
    {
        case persistence::archive_value_kind::floating_point:
            number = value.floating_point;
            break;
        case persistence::archive_value_kind::signed_integer:
            number = static_cast<double>(value.signed_integer);
            break;
        case persistence::archive_value_kind::unsigned_integer:
            number = static_cast<double>(value.unsigned_integer);
            break;
        default:
            return false;
    }
    if (!std::isfinite(number) || number < -std::numeric_limits<float>::max() ||
        number > std::numeric_limits<float>::max())
        return false;
    result = static_cast<float>(number);
    return true;
}

bool read_mesh_int(const persistence::archive_value& value, std::int32_t& result)
{
    if (value.kind == persistence::archive_value_kind::signed_integer &&
        value.signed_integer >= std::numeric_limits<std::int32_t>::min() &&
        value.signed_integer <= std::numeric_limits<std::int32_t>::max())
    {
        result = static_cast<std::int32_t>(value.signed_integer);
        return true;
    }
    if (value.kind == persistence::archive_value_kind::unsigned_integer &&
        value.unsigned_integer <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
    {
        result = static_cast<std::int32_t>(value.unsigned_integer);
        return true;
    }
    return false;
}

template <class Enum>
bool read_mesh_enum(const persistence::archive_value& value, Enum& result, std::int32_t maximum = 2)
{
    std::int32_t number{};
    if (!read_mesh_int(value, number) || number < 0 || number > maximum) return false;
    result = static_cast<Enum>(number);
    return true;
}

void put_mesh_field(persistence::archive_component_record& record, ecs::component_field_id id, std::string_view name,
                    persistence::archive_value value)
{
    record.fields.push_back({id, std::string(name), std::move(value), true});
}

persistence::archive_value camera_color(const math::vector4f& color)
{
    persistence::archive_value result;
    result.kind = persistence::archive_value_kind::array;
    for (std::size_t index = 0; index < 4; ++index)
        result.array.push_back(mesh_float(color[index]));
    return result;
}

bool read_camera_color(const persistence::archive_value& source, math::vector4f& destination)
{
    if (source.kind != persistence::archive_value_kind::array || source.array.size() != 4) return false;
    math::vector4f color{};
    for (std::size_t index = 0; index < 4; ++index)
        if (!read_mesh_float(source.array[index], color[index])) return false;
    destination = color;
    return true;
}

bool read_color3(const persistence::archive_value& source, math::vector3f& destination)
{
    if (source.kind != persistence::archive_value_kind::array || source.array.size() != 3) return false;
    math::vector3f color;
    for (std::size_t index = 0; index < 3; ++index)
        if (!read_mesh_float(source.array[index], color[index])) return false;
    destination = color;
    return true;
}

persistence::archive_value camera_exposure(const render::exposure_settings& settings)
{
    persistence::archive_value result;
    result.kind = persistence::archive_value_kind::object;
    result.object.emplace_back("mode", mesh_int(static_cast<std::int32_t>(settings.mode)));
    result.object.emplace_back("metering", mesh_int(static_cast<std::int32_t>(settings.metering)));
    result.object.emplace_back("manual_ev100", mesh_float(settings.manual_ev100));
    result.object.emplace_back("compensation_ev", mesh_float(settings.compensation_ev));
    result.object.emplace_back("minimum_ev100", mesh_float(settings.minimum_ev100));
    result.object.emplace_back("maximum_ev100", mesh_float(settings.maximum_ev100));
    result.object.emplace_back("brighten_speed", mesh_float(settings.brighten_speed));
    result.object.emplace_back("darken_speed", mesh_float(settings.darken_speed));
    return result;
}

bool read_camera_exposure(const persistence::archive_value& source, render::exposure_settings& destination)
{
    if (source.kind != persistence::archive_value_kind::object) return false;
    auto settings = destination;
    for (const auto& field : source.object)
    {
        if (field.name == "mode" || field.name == "metering")
        {
            std::int32_t value{};
            if (!read_mesh_int(field.value, value) || value < 0 || value > 1) return false;
            if (field.name == "mode")
                settings.mode = static_cast<render::exposure_mode>(value);
            else
                settings.metering = static_cast<render::exposure_metering_mode>(value);
        }
        else if (field.name == "manual_ev100" || field.name == "manualEV100")
        {
            if (!read_mesh_float(field.value, settings.manual_ev100)) return false;
        }
        else if (field.name == "compensation_ev" || field.name == "compensationEV")
        {
            if (!read_mesh_float(field.value, settings.compensation_ev)) return false;
        }
        else if (field.name == "minimum_ev100" || field.name == "minimumEV100")
        {
            if (!read_mesh_float(field.value, settings.minimum_ev100)) return false;
        }
        else if (field.name == "maximum_ev100" || field.name == "maximumEV100")
        {
            if (!read_mesh_float(field.value, settings.maximum_ev100)) return false;
        }
        else if (field.name == "brighten_speed" || field.name == "brightenSpeed")
        {
            if (!read_mesh_float(field.value, settings.brighten_speed)) return false;
        }
        else if (field.name == "darken_speed" || field.name == "darkenSpeed")
        {
            if (!read_mesh_float(field.value, settings.darken_speed)) return false;
        }
        else
            return false;
    }
    if (settings.minimum_ev100 > settings.maximum_ev100 || settings.brighten_speed < 0.0f ||
        settings.darken_speed < 0.0f)
        return false;
    destination = settings;
    return true;
}

persistence::persistence_status encode_camera(const void* component, persistence::archive_component_record& record)
{
    const auto& camera = *static_cast<const camera_component*>(component);
    record.fields.clear();
    put_mesh_field(record, 1u, "projection", mesh_int(static_cast<std::int32_t>(camera.projection)));
    put_mesh_field(record, 2u, "fov_y_radians", mesh_float(camera.fov_y_radians));
    put_mesh_field(record, 3u, "near_plane", mesh_float(camera.near_plane));
    put_mesh_field(record, 4u, "far_plane", mesh_float(camera.far_plane));
    put_mesh_field(record, 5u, "orthographic_height", mesh_float(camera.orthographic_height));
    put_mesh_field(record, 6u, "active", mesh_bool(camera.active));
    put_mesh_field(record, 7u, "clear_color", camera_color(camera.clear_color));
    put_mesh_field(record, 8u, "exposure", camera_exposure(camera.exposure));
    put_mesh_field(record, 9u, "anti_aliasing", mesh_int(static_cast<std::int32_t>(camera.anti_aliasing)));
    return persistence::persistence_status::success();
}

persistence::persistence_status decode_camera(void* component, const persistence::archive_component_record& record)
{
    auto next = *static_cast<camera_component*>(component);
    for (const auto& field : record.fields)
    {
        auto field_id = field.id;
        if (!field.known)
        {
            constexpr std::pair<std::string_view, ecs::component_field_id> names[]{
                {"projection", 1u},
                {"fov_y_radians", 2u},
                {"fovY", 2u},
                {"near_plane", 3u},
                {"near", 3u},
                {"far_plane", 4u},
                {"far", 4u},
                {"orthographic_height", 5u},
                {"orthographicHeight", 5u},
                {"active", 6u},
                {"clear_color", 7u},
                {"clearColor", 7u},
                {"exposure", 8u},
                {"anti_aliasing", 9u},
                {"antiAliasing", 9u},
            };
            const auto found = std::find_if(std::begin(names), std::end(names),
                                            [&](const auto& entry) { return field.name == entry.first; });
            if (found != std::end(names)) field_id = found->second;
        }
        bool valid = false;
        switch (field_id)
        {
            case 1u:
            {
                std::int32_t value{};
                valid = read_mesh_int(field.value, value) && value >= 0 && value <= 1;
                if (valid) next.projection = static_cast<camera_projection>(value);
                break;
            }
            case 2u:
                valid = read_mesh_float(field.value, next.fov_y_radians);
                break;
            case 3u:
                valid = read_mesh_float(field.value, next.near_plane);
                break;
            case 4u:
                valid = read_mesh_float(field.value, next.far_plane);
                break;
            case 5u:
                valid = read_mesh_float(field.value, next.orthographic_height);
                break;
            case 6u:
                valid = read_mesh_bool(field.value, next.active);
                break;
            case 7u:
                valid = read_camera_color(field.value, next.clear_color);
                break;
            case 8u:
                valid = read_camera_exposure(field.value, next.exposure);
                break;
            case 9u:
            {
                std::int32_t value{};
                valid = read_mesh_int(field.value, value) && value >= 0 && value <= 8;
                if (valid) next.anti_aliasing = static_cast<render::camera_anti_aliasing_override>(value);
                break;
            }
            default:
                break;
        }
        if (!valid)
        {
            persistence::persistence_error error;
            error.code = persistence::persistence_error_code::decode_failed;
            error.component = record.type;
            error.field = field.id;
            error.message = "Invalid cooked Camera field: " + field.name;
            return persistence::persistence_status::failure(std::move(error));
        }
    }
    if (next.near_plane <= 0.0f || next.far_plane <= next.near_plane || next.orthographic_height <= 0.0f ||
        next.fov_y_radians <= 0.0f)
    {
        persistence::persistence_error error;
        error.code = persistence::persistence_error_code::decode_failed;
        error.component = record.type;
        error.message = "Cooked Camera has invalid projection bounds";
        return persistence::persistence_status::failure(std::move(error));
    }
    *static_cast<camera_component*>(component) = next;
    return persistence::persistence_status::success();
}

persistence::persistence_status encode_mesh_renderer(const void* component,
                                                     persistence::archive_component_record& record)
{
    const auto& input = *static_cast<const mesh_renderer_component*>(component);
    record.fields.clear();
    // Mesh and material asset GUIDs live in document.dependencies. Their
    // renderer-local handles must never be written to a portable archive.
    put_mesh_field(record, 3u, "visible", mesh_bool(input.visible));
    put_mesh_field(record, 5u, "casts_shadows", mesh_bool(input.casts_shadows));
    put_mesh_field(record, 6u, "receives_shadows", mesh_bool(input.receives_shadows));
    put_mesh_field(record, 7u, "shadow_lod_bias", mesh_float(input.shadow_lod_bias));
    put_mesh_field(record, 8u, "maximum_shadow_distance", mesh_float(input.maximum_shadow_distance));
    put_mesh_field(record, 9u, "representation", mesh_int(static_cast<std::int32_t>(input.representation)));
    put_mesh_field(record, 10u, "affects_indirect_lighting", mesh_bool(input.affects_indirect_lighting));
    put_mesh_field(record, 11u, "surface_card_density_bias", mesh_float(input.surface_card_density_bias));
    put_mesh_field(record, 12u, "distance_field_resolution_bias", mesh_float(input.distance_field_resolution_bias));
    put_mesh_field(record, 13u, "visible_in_hardware_tracing", mesh_bool(input.visible_in_hardware_tracing));
    put_mesh_field(record, 14u, "motion_vectors", mesh_int(static_cast<std::int32_t>(input.motion_vectors)));
    put_mesh_field(record, 15u, "receive_decals", mesh_bool(input.receive_decals));
    put_mesh_field(record, 16u, "occlusion_culling", mesh_bool(input.occlusion_culling));
    put_mesh_field(record, 17u, "bounds_scale", mesh_float(input.bounds_scale));
    put_mesh_field(record, 18u, "minimum_draw_distance", mesh_float(input.minimum_draw_distance));
    put_mesh_field(record, 19u, "maximum_draw_distance", mesh_float(input.maximum_draw_distance));
    put_mesh_field(record, 20u, "forced_lod", mesh_int(input.forced_lod));
    put_mesh_field(record, 21u, "lod_bias", mesh_float(input.lod_bias));
    return persistence::persistence_status::success();
}

persistence::persistence_status decode_mesh_renderer(void* component,
                                                     const persistence::archive_component_record& record)
{
    auto& output = *static_cast<mesh_renderer_component*>(component);
    output.mesh = render::geometry_resource_handle{};
    output.material = {};
    for (const auto& field : record.fields)
    {
        bool valid = true;
        auto field_id = field.id;
        if (!field.known)
        {
            // Editor documents use these aliases even at the current schema
            // version, where a version migration is intentionally not run.
            const auto alias = std::find_if(std::begin(mesh_field_aliases), std::end(mesh_field_aliases),
                                            [&](const auto& entry) { return field.name == entry.first; });
            if (alias != std::end(mesh_field_aliases))
            {
                const auto fields = ecs::component_metadata<mesh_renderer_component>().fields;
                const auto metadata = std::find_if(fields.begin(), fields.end(),
                                                   [&](const auto& entry) { return entry.name == alias->second; });
                if (metadata != fields.end()) field_id = metadata->id;
            }
        }
        switch (field_id)
        {
            // Legacy asset slots are resolved from the dependency manifest.
            case 0x0000000000000001ull:
            case 0x0000000000000002ull:
                break;
            case 0x0000000000000003ull:
                valid = read_mesh_bool(field.value, output.visible);
                break;
            case 0x0000000000000005ull:
                valid = read_mesh_bool(field.value, output.casts_shadows);
                break;
            case 0x0000000000000006ull:
                valid = read_mesh_bool(field.value, output.receives_shadows);
                break;
            case 0x0000000000000007ull:
                valid = read_mesh_float(field.value, output.shadow_lod_bias);
                break;
            case 0x0000000000000008ull:
                valid = read_mesh_float(field.value, output.maximum_shadow_distance);
                break;
            case 0x0000000000000009ull:
                valid = read_mesh_enum(field.value, output.representation);
                break;
            case 0x000000000000000aull:
                valid = read_mesh_bool(field.value, output.affects_indirect_lighting);
                break;
            case 0x000000000000000bull:
                valid = read_mesh_float(field.value, output.surface_card_density_bias);
                break;
            case 0x000000000000000cull:
                valid = read_mesh_float(field.value, output.distance_field_resolution_bias);
                break;
            case 0x000000000000000dull:
                valid = read_mesh_bool(field.value, output.visible_in_hardware_tracing);
                break;
            case 0x000000000000000eull:
                valid = read_mesh_enum(field.value, output.motion_vectors);
                break;
            case 0x000000000000000full:
                valid = read_mesh_bool(field.value, output.receive_decals);
                break;
            case 0x0000000000000010ull:
                valid = read_mesh_bool(field.value, output.occlusion_culling);
                break;
            case 0x0000000000000011ull:
                valid = read_mesh_float(field.value, output.bounds_scale);
                break;
            case 0x0000000000000012ull:
                valid = read_mesh_float(field.value, output.minimum_draw_distance);
                break;
            case 0x0000000000000013ull:
                valid = read_mesh_float(field.value, output.maximum_draw_distance);
                break;
            case 0x0000000000000014ull:
                valid = read_mesh_int(field.value, output.forced_lod);
                break;
            case 0x0000000000000015ull:
                valid = read_mesh_float(field.value, output.lod_bias);
                break;
            default:
                valid = false;
                break;
        }
        if (!valid)
        {
            persistence::persistence_error error;
            error.code = persistence::persistence_error_code::decode_failed;
            error.component = record.type;
            error.field = field.id;
            error.message = "Invalid cooked MeshRenderer field: " + field.name;
            return persistence::persistence_status::failure(std::move(error));
        }
    }
    return persistence::persistence_status::success();
}

bool read_light_reference(const persistence::archive_value& value, assets::asset_reference& output,
                          assets::asset_type_id expected)
{
    if (value.kind != persistence::archive_value_kind::object) return false;
    assets::asset_reference next{.expected_type = expected};
    for (const auto& member : value.object)
    {
        if (member.value.kind != persistence::archive_value_kind::string) return false;
        const auto& text = member.value.string;
        if (member.name == "guid" && !text.empty())
        {
            const auto guid = assets::parse_asset_guid(text);
            if (!guid || !guid->valid()) return false;
            next.guid = *guid;
        }
        else if (member.name == "expectedType" && !text.empty())
        {
            const auto type = assets::parse_asset_type_id(text);
            if (!type || *type != expected) return false;
        }
        else if (member.name == "pathHint")
            next.path_hint = text;
    }
    output = std::move(next);
    return true;
}

persistence::persistence_status encode_static_collider(const void* component,
                                                       persistence::archive_component_record& record)
{
    const auto& input = *static_cast<const static_collider_component*>(component);
    if (input.shape.expected_type != assets::asset_types::collision)
        return persistence::persistence_status::failure(
            {.code = persistence::persistence_error_code::encode_failed,
             .message = "StaticCollider requires a collision asset reference"});
    persistence::archive_value reference;
    reference.kind = persistence::archive_value_kind::object;
    const auto append = [&](std::string name, std::string text)
    {
        persistence::archive_value value;
        value.kind = persistence::archive_value_kind::string;
        value.string = std::move(text);
        reference.object.emplace_back(std::move(name), std::move(value));
    };
    append("guid", input.shape.guid.valid() ? assets::to_string(input.shape.guid) : "");
    append("expectedType", assets::to_string(input.shape.expected_type));
    append("pathHint", input.shape.path_hint);
    record.fields.clear();
    put_mesh_field(record, 1u, "shape", std::move(reference));
    put_mesh_field(record, 2u, "enabled", mesh_bool(input.enabled));
    return persistence::persistence_status::success();
}

persistence::persistence_status decode_static_collider(void* component,
                                                       const persistence::archive_component_record& record)
{
    auto next = *static_cast<const static_collider_component*>(component);
    for (const auto& field : record.fields)
    {
        const bool valid = field.id == 1u
                               ? read_light_reference(field.value, next.shape, assets::asset_types::collision)
                           : field.id == 2u ? read_mesh_bool(field.value, next.enabled)
                                            : true;
        if (!valid)
            return persistence::persistence_status::failure(
                {.code = persistence::persistence_error_code::decode_failed,
                 .component = record.type,
                 .field = field.id,
                 .message = "Invalid cooked StaticCollider field: " + field.name});
    }
    *static_cast<static_collider_component*>(component) = std::move(next);
    return persistence::persistence_status::success();
}

template <class Integer> bool read_light_unsigned(const persistence::archive_value& value, Integer& output)
{
    std::int32_t number{};
    if (!read_mesh_int(value, number) || number < 0 ||
        static_cast<std::uint64_t>(number) > std::numeric_limits<Integer>::max())
        return false;
    output = static_cast<Integer>(number);
    return true;
}

bool read_light_shadow(const persistence::archive_value& value, render::shadow_settings& output)
{
    if (value.kind != persistence::archive_value_kind::object) return false;
    for (const auto& member : value.object)
    {
        bool valid = true;
        if (member.name == "enabled")
            valid = read_mesh_bool(member.value, output.enabled);
        else if (member.name == "resolution")
            valid = read_light_unsigned(member.value, output.resolution);
        else if (member.name == "bias")
            valid = read_mesh_float(member.value, output.bias);
        else if (member.name == "normalBias")
            valid = read_mesh_float(member.value, output.normal_bias);
        else if (member.name == "strength")
            valid = read_mesh_float(member.value, output.strength);
        else if (member.name == "filter")
            valid = read_mesh_enum(member.value, output.filter, static_cast<std::int32_t>(render::shadow_filter::pcss));
        else if (member.name == "priority")
            valid = read_light_unsigned(member.value, output.priority);
        else if (member.name == "contactShadows")
            valid = read_mesh_bool(member.value, output.contact_shadows);
        else if (member.name == "contactShadowLength")
            valid = read_mesh_float(member.value, output.contact_shadow_length);
        else if (member.name == "cacheMode")
            valid = read_mesh_enum(member.value, output.cache_mode);
        else if (member.name == "mapMethod")
            valid = read_mesh_enum(member.value, output.map_method);
        if (!valid) return false;
    }
    return true;
}

bool read_light_cascades(const persistence::archive_value& value, render::directional_shadow_settings& output)
{
    if (value.kind != persistence::archive_value_kind::object) return false;
    for (const auto& member : value.object)
    {
        bool valid = true;
        if (member.name == "count")
            valid = read_light_unsigned(member.value, output.cascade_count);
        else if (member.name == "maximumDistance")
            valid = read_mesh_float(member.value, output.maximum_distance);
        else if (member.name == "splitLambda")
            valid = read_mesh_float(member.value, output.split_lambda);
        else if (member.name == "blendFraction")
            valid = read_mesh_float(member.value, output.blend_fraction);
        else if (member.name == "stable")
            valid = read_mesh_bool(member.value, output.stable);
        if (!valid) return false;
    }
    return output.cascade_count >= 1u && output.cascade_count <= 4u;
}

template <class Light>
persistence::persistence_status decode_light(void* component, const persistence::archive_component_record& record)
{
    auto next = *static_cast<Light*>(component);
    next.cookie_texture = {};
    if constexpr (requires { next.ies_texture; }) next.ies_texture = {};
    for (const auto& field : record.fields)
    {
        bool valid = true;
        if (field.name == "color")
            valid = read_color3(field.value, next.color);
        else if (field.name == "intensity")
            valid = read_mesh_float(field.value, next.intensity);
        else if (field.name == "castsShadows" || field.name == "casts_shadows")
            valid = read_mesh_bool(field.value, next.casts_shadows);
        else if (field.name == "enabled")
            valid = read_mesh_bool(field.value, next.enabled);
        else if (field.name == "useColorTemperature" || field.name == "use_color_temperature")
            valid = read_mesh_bool(field.value, next.use_color_temperature);
        else if (field.name == "temperatureKelvin" || field.name == "temperature_kelvin")
            valid = read_mesh_float(field.value, next.temperature_kelvin);
        else if (field.name == "intensityUnit" || field.name == "intensity_unit")
            valid = read_mesh_enum(field.value, next.intensity_unit,
                                   static_cast<std::int32_t>(render::light_intensity_unit::nit));
        else if (field.name == "shadow")
            valid = read_light_shadow(field.value, next.shadow);
        if constexpr (requires { next.cookie_asset; })
            if (field.name == "cookie")
                valid = read_light_reference(field.value, next.cookie_asset, assets::asset_types::texture_2d);
        if constexpr (requires { next.ies_profile; })
            if (field.name == "iesProfile")
                valid = read_light_reference(field.value, next.ies_profile, assets::asset_types::photometric_profile);
        if constexpr (requires { next.range; })
        {
            if (field.name == "range")
                valid = read_mesh_float(field.value, next.range);
            else if (field.name == "sourceRadius")
                valid = read_mesh_float(field.value, next.source_radius);
            else if (field.name == "sourceLength")
                valid = read_mesh_float(field.value, next.source_length);
        }
        if constexpr (requires { next.inner_angle; })
        {
            if (field.name == "innerAngle")
                valid = read_mesh_float(field.value, next.inner_angle);
            else if (field.name == "outerAngle")
                valid = read_mesh_float(field.value, next.outer_angle);
        }
        if constexpr (requires { next.cascades; })
        {
            if (field.name == "sourceAngle")
                valid = read_mesh_float(field.value, next.source_angle);
            else if (field.name == "cookieSize")
                valid = read_mesh_float(field.value, next.cookie_size) && next.cookie_size > 0;
            else if (field.name == "cascades")
                valid = read_light_cascades(field.value, next.cascades);
        }
        if (!valid)
            return persistence::persistence_status::failure({.code = persistence::persistence_error_code::decode_failed,
                                                             .component = record.type,
                                                             .field = field.id,
                                                             .message = "Invalid cooked light field: " + field.name});
    }
    *static_cast<Light*>(component) = std::move(next);
    return persistence::persistence_status::success();
}

persistence::persistence_status decode_world_environment(void* component,
                                                         const persistence::archive_component_record& record)
{
    auto next = *static_cast<world_environment_component*>(component);
    for (const auto& field : record.fields)
    {
        bool valid = true;
        if (field.name == "enabled")
            valid = read_mesh_bool(field.value, next.enabled);
        else if (field.name == "skyVisible" || field.name == "sky_visible")
            valid = read_mesh_bool(field.value, next.sky_visible);
        else if (field.name == "affectLighting" || field.name == "affect_lighting")
            valid = read_mesh_bool(field.value, next.affect_lighting);
        else if (field.name == "solidColor" || field.name == "solid_color")
            valid = read_color3(field.value, next.solid_color);
        else if (field.name == "hdriRotationDegrees" || field.name == "hdri_rotation_degrees")
            valid = read_mesh_float(field.value, next.hdri_rotation_degrees);
        else if (field.name == "radianceIntensity" || field.name == "radiance_intensity")
            valid = read_mesh_float(field.value, next.radiance_intensity);
        else if (field.name == "skySource" || field.name == "source")
        {
            valid = field.value.kind == persistence::archive_value_kind::string;
            if (valid)
            {
                if (field.value.string == "physicalAtmosphere")
                    next.source = sky_source::physical_atmosphere;
                else if (field.value.string == "hdri")
                    next.source = sky_source::hdri;
                else if (field.value.string == "solidColor")
                    next.source = sky_source::solid_color;
                else
                    valid = false;
            }
        }
        if (!valid)
            return persistence::persistence_status::failure(
                {.code = persistence::persistence_error_code::decode_failed,
                 .component = record.type,
                 .field = field.id,
                 .message = "Invalid cooked WorldEnvironment field: " + field.name});
    }
    *static_cast<world_environment_component*>(component) = next;
    return persistence::persistence_status::success();
}

} // namespace

bool register_persistence_components(persistence::component_persistence_registry& registry)
{
    bool result = true;
    result &= register_component<name_component>(registry, {"Name"});
    result &= register_component<transform_component>(registry, {"Transform"});
    result &= register_component<tag_component>(registry, {"Tag"});
    result &= register_component<active_component>(registry, {"Active"});
    result &= register_component<selection_component>(registry, {"Selection"});
    result &= register_component<bounds_component>(registry, {"Bounds"});
    persistence::component_persistence_descriptor camera_codec;
    camera_codec.component = &ecs::component_metadata<camera_component>();
    camera_codec.legacy_names = {"Camera"};
    camera_codec.encode = encode_camera;
    camera_codec.decode = decode_camera;
    result &= registry.register_component(std::move(camera_codec));
    persistence::component_persistence_descriptor mesh_codec;
    mesh_codec.component = &ecs::component_metadata<mesh_renderer_component>();
    mesh_codec.legacy_names = {"MeshRenderer"};
    mesh_codec.encode = encode_mesh_renderer;
    mesh_codec.decode = decode_mesh_renderer;
    result &= registry.register_component(std::move(mesh_codec));
    result &= register_component<virtual_mesh_renderer_component>(registry, {"VirtualMeshRenderer"});
    result &= register_component<skinned_mesh_renderer_component>(registry, {"SkinnedMeshRenderer"});
    result &= register_component<lod_component>(registry, {"LOD"});
    result &= register_component<instance_group_component>(registry, {"InstanceGroup"});
    result &= register_component<render_layer_component>(registry, {"RenderLayer"});
    result &= register_component<mobility_component>(registry, {"Mobility"});
    persistence::component_persistence_descriptor directional_light_codec;
    directional_light_codec.component = &ecs::component_metadata<directional_light_component>();
    directional_light_codec.legacy_names = {"DirectionalLight"};
    directional_light_codec.decode = decode_light<directional_light_component>;
    result &= registry.register_component(std::move(directional_light_codec));
    persistence::component_persistence_descriptor point_light_codec;
    point_light_codec.component = &ecs::component_metadata<point_light_component>();
    point_light_codec.legacy_names = {"PointLight"};
    point_light_codec.decode = decode_light<point_light_component>;
    result &= registry.register_component(std::move(point_light_codec));
    persistence::component_persistence_descriptor spot_light_codec;
    spot_light_codec.component = &ecs::component_metadata<spot_light_component>();
    spot_light_codec.legacy_names = {"SpotLight"};
    spot_light_codec.decode = decode_light<spot_light_component>;
    result &= registry.register_component(std::move(spot_light_codec));
    result &= register_component<area_light_component>(registry, {"AreaLight"});
    result &= register_component<reflection_probe_component>(registry, {"ReflectionProbe"});
    result &= register_component<irradiance_probe_component>(registry, {"IrradianceProbe"});
    result &= register_component<irradiance_probe_volume_component>(registry, {"IrradianceProbeVolume"});
    result &= register_component<baked_lighting_component>(registry, {"BakedLighting"});
    result &= register_component<indirect_lighting_component>(registry, {"IndirectLighting"});
    persistence::component_persistence_descriptor world_environment_codec;
    world_environment_codec.component = &ecs::component_metadata<world_environment_component>();
    world_environment_codec.legacy_names = {"WorldEnvironment"};
    world_environment_codec.decode = decode_world_environment;
    result &= registry.register_component(std::move(world_environment_codec));
    result &= register_component<sky_atmosphere_component>(registry, {"SkyAtmosphere"});
    result &= register_component<celestial_sky_component>(registry, {"CelestialSky"});
    result &= register_component<cloud_layers_component>(registry, {"CloudLayers"});
    result &= register_component<environment_lighting_component>(registry, {"EnvironmentLighting"});
    result &= register_component<height_fog_component>(registry, {"HeightFog"});
    result &= register_component<terrain_component>(registry, {"Terrain"});
    result &= register_component<water_component>(registry, {"Water"});
    result &= register_component<vegetation_component>(registry, {"Vegetation"});
    result &= register_component<decal_component>(registry, {"Decal"});
    persistence::component_persistence_descriptor collider_codec;
    collider_codec.component = &ecs::component_metadata<static_collider_component>();
    collider_codec.legacy_names = {"StaticCollider"};
    collider_codec.encode = encode_static_collider;
    collider_codec.decode = decode_static_collider;
    result &= registry.register_component(std::move(collider_codec));
    result &= register_component<character_controller_component>(registry, {"CharacterController"});
    result &= register_component<ecs::prefab_instance_component>(registry, {"PrefabInstance"});
    result &= register_component<ecs::world_region_component>(registry, {"WorldRegion"});
    return result && registry.freeze();
}

persistence::persistence_status register_persistence_migrations(persistence::schema_migration_registry& registry)
{
    const auto document_upgrade = [](persistence::archive_document&)
    { return persistence::persistence_status::success(); };
    const auto component_upgrade = [](persistence::archive_component_record&)
    { return persistence::persistence_status::success(); };
    const auto active_v1_to_v2 = [](persistence::archive_component_record& component)
    {
        const auto fields = ecs::component_metadata<active_component>().fields;
        const auto metadata =
            std::find_if(fields.begin(), fields.end(), [](const auto& entry) { return entry.name == "active"; });
        if (metadata == fields.end())
            return persistence::persistence_status::failure(
                {.code = persistence::persistence_error_code::migration_invalid,
                 .message = "Active schema is missing the canonical active field"});
        for (auto& field : component.fields)
        {
            if (field.known || field.name != "value") continue;
            field.id = metadata->id;
            field.name = std::string(metadata->name);
            field.known = true;
        }
        return persistence::persistence_status::success();
    };
    const auto mesh_v4_to_v5 = [](persistence::archive_component_record& component)
    {
        // Editor v4 scene documents use camelCase, while schema v5 uses the
        // reflected snake_case names. Rebind IDs before cooking/binary output.
        const auto fields = ecs::component_metadata<mesh_renderer_component>().fields;
        component.fields.erase(std::remove_if(component.fields.begin(), component.fields.end(), [](const auto& field)
                                              { return !field.known && field.name == "baseColorTint"; }),
                               component.fields.end());
        for (auto& field : component.fields)
        {
            if (field.known) continue;
            const auto alias = std::find_if(std::begin(mesh_field_aliases), std::end(mesh_field_aliases),
                                            [&](const auto& entry) { return field.name == entry.first; });
            if (alias == std::end(mesh_field_aliases)) continue;
            const auto metadata = std::find_if(fields.begin(), fields.end(),
                                               [&](const auto& entry) { return entry.name == alias->second; });
            if (metadata == fields.end()) continue;
            field.id = metadata->id;
            field.name = std::string(metadata->name);
            field.known = true;
        }
        return persistence::persistence_status::success();
    };
    if (!registry.register_document(persistence::document_kind::scene, 1, 2, document_upgrade) ||
        !registry.register_document(persistence::document_kind::scene, 2, 3, document_upgrade) ||
        !registry.register_document(persistence::document_kind::prefab, 1, 2, document_upgrade) ||
        !registry.register_component(ecs::component_metadata<active_component>().id, 1, 2, active_v1_to_v2) ||
        !registry.register_component(ecs::component_metadata<terrain_component>().id, 1, 2, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<terrain_component>().id, 2, 3, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<terrain_component>().id, 3, 4, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<camera_component>().id, 1, 2, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<camera_component>().id, 2, 3, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<mesh_renderer_component>().id, 1, 2, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<mesh_renderer_component>().id, 2, 3, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<mesh_renderer_component>().id, 3, 4, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<mesh_renderer_component>().id, 4, 5, mesh_v4_to_v5) ||
        !registry.register_component(ecs::component_metadata<water_component>().id, 1, 2, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<water_component>().id, 2, 3, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<water_component>().id, 3, 4, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<vegetation_component>().id, 1, 2, component_upgrade) ||
        !registry.register_component(ecs::component_metadata<irradiance_probe_volume_component>().id, 1, 2,
                                     component_upgrade))
    {
        return persistence::persistence_status::failure({.code = persistence::persistence_error_code::migration_invalid,
                                                         .message = "failed to register scene document migrations"});
    }
    const auto register_light = [&](ecs::component_type_id type)
    {
        return registry.register_component(type, 1, 2, component_upgrade) &&
               registry.register_component(type, 2, 3, component_upgrade) &&
               registry.register_component(type, 3, 4, component_upgrade) &&
               registry.register_component(type, 4, 5, component_upgrade);
    };
    if (!register_light(ecs::component_metadata<directional_light_component>().id) ||
        !register_light(ecs::component_metadata<point_light_component>().id) ||
        !register_light(ecs::component_metadata<spot_light_component>().id) ||
        !register_light(ecs::component_metadata<area_light_component>().id))
    {
        return persistence::persistence_status::failure({.code = persistence::persistence_error_code::migration_invalid,
                                                         .message = "failed to register scene light migrations"});
    }
    return registry.freeze();
}

} // namespace arc::scene
