#include "runtime_environment.h"

#include <arc/scene/components.h>

#include <cmath>
#include <limits>
#include <type_traits>

namespace arc::scene::detail
{
namespace
{
using persistence::archive_value;
using persistence::archive_value_kind;

bool read(const archive_value& value, bool& output)
{
    if (value.kind != archive_value_kind::boolean) return false;
    output = value.boolean;
    return true;
}

template <class T>
    requires std::is_arithmetic_v<T>
bool read(const archive_value& value, T& output)
{
    double number{};
    switch (value.kind)
    {
        case archive_value_kind::floating_point:
            number = value.floating_point;
            break;
        case archive_value_kind::signed_integer:
            number = static_cast<double>(value.signed_integer);
            break;
        case archive_value_kind::unsigned_integer:
            number = static_cast<double>(value.unsigned_integer);
            break;
        default:
            return false;
    }
    if (!std::isfinite(number) || number < std::numeric_limits<T>::lowest() || number > std::numeric_limits<T>::max())
        return false;
    if constexpr (std::is_integral_v<T>)
        if (std::floor(number) != number) return false;
    output = static_cast<T>(number);
    return true;
}

bool read(const archive_value& value, math::vector3f& output)
{
    return value.kind == archive_value_kind::array && value.array.size() == 3 && read(value.array[0], output[0]) &&
           read(value.array[1], output[1]) && read(value.array[2], output[2]);
}

bool read(const archive_value& value, math::vector2f& output)
{
    return value.kind == archive_value_kind::array && value.array.size() == 2 && read(value.array[0], output[0]) &&
           read(value.array[1], output[1]);
}

bool read(const archive_value& value, cloud_layer_settings& layer)
{
    if (value.kind != archive_value_kind::object) return false;
    for (const auto& field : value.object)
    {
#define ARC_CLOUD_FIELD(Name, Member)                                                                                  \
    if (field.name == Name && !read(field.value, layer.Member)) return false
        ARC_CLOUD_FIELD("enabled", enabled);
        ARC_CLOUD_FIELD("coverage", coverage);
        ARC_CLOUD_FIELD("density", density);
        ARC_CLOUD_FIELD("altitude", altitude);
        ARC_CLOUD_FIELD("thickness", thickness);
        ARC_CLOUD_FIELD("scale", scale);
        ARC_CLOUD_FIELD("detail", detail);
        ARC_CLOUD_FIELD("softness", softness);
        ARC_CLOUD_FIELD("windDirection", wind_direction);
        ARC_CLOUD_FIELD("windSpeed", wind_speed);
        ARC_CLOUD_FIELD("lightingStrength", lighting_strength);
        ARC_CLOUD_FIELD("silverLining", silver_lining);
#undef ARC_CLOUD_FIELD
    }
    return true;
}

template <class T> T current(const ecs::world& world, ecs::entity entity)
{
    const auto* value = world.try_get<T>(entity);
    return value ? *value : T{};
}
} // namespace

bool populate_environment_settings(ecs::world& world, ecs::entity entity,
                                   const persistence::archive_component_record& record, std::string& error)
{
    auto atmosphere = current<sky_atmosphere_component>(world, entity);
    auto celestial = current<celestial_sky_component>(world, entity);
    auto clouds = current<cloud_layers_component>(world, entity);
    auto lighting = current<environment_lighting_component>(world, entity);
    auto fog = current<height_fog_component>(world, entity);
    auto indirect = current<indirect_lighting_component>(world, entity);
    for (const auto& field : record.fields)
    {
        bool valid = true;
#define ARC_ENV_FIELD(Name, Member)                                                                                    \
    if (field.name == Name) valid = read(field.value, Member)
        ARC_ENV_FIELD("planetRadius", atmosphere.planet_radius);
        ARC_ENV_FIELD("atmosphereRadius", atmosphere.atmosphere_radius);
        ARC_ENV_FIELD("rayleighStrength", atmosphere.rayleigh_strength);
        ARC_ENV_FIELD("mieStrength", atmosphere.mie_strength);
        ARC_ENV_FIELD("ozoneStrength", atmosphere.ozone_strength);
        ARC_ENV_FIELD("atmosphereTint", atmosphere.tint);
        ARC_ENV_FIELD("groundAlbedo", atmosphere.ground_albedo);
        ARC_ENV_FIELD("mieAnisotropy", atmosphere.mie_anisotropy);
        ARC_ENV_FIELD("rayleighScaleHeight", atmosphere.rayleigh_scale_height);
        ARC_ENV_FIELD("mieScaleHeight", atmosphere.mie_scale_height);
        ARC_ENV_FIELD("multiScatteringFactor", atmosphere.multi_scattering_factor);
        ARC_ENV_FIELD("exposure", atmosphere.exposure);
        ARC_ENV_FIELD("sunDiskSize", atmosphere.sun_disk_size);
        ARC_ENV_FIELD("sunDiskIntensity", atmosphere.sun_disk_intensity);
        ARC_ENV_FIELD("latitudeDegrees", celestial.latitude_degrees);
        ARC_ENV_FIELD("longitudeDegrees", celestial.longitude_degrees);
        ARC_ENV_FIELD("northOffsetDegrees", celestial.north_offset_degrees);
        ARC_ENV_FIELD("year", celestial.year);
        ARC_ENV_FIELD("month", celestial.month);
        ARC_ENV_FIELD("day", celestial.day);
        ARC_ENV_FIELD("localTimeHours", celestial.local_time_hours);
        ARC_ENV_FIELD("utcOffsetHours", celestial.utc_offset_hours);
        ARC_ENV_FIELD("playing", celestial.playing);
        ARC_ENV_FIELD("loopDay", celestial.loop_day);
        ARC_ENV_FIELD("timeScale", celestial.time_scale);
        ARC_ENV_FIELD("automaticSunLight", celestial.automatic_sun_light);
        ARC_ENV_FIELD("sunIntensityMultiplier", celestial.sun_intensity_multiplier);
        ARC_ENV_FIELD("sunTemperatureMultiplier", celestial.sun_temperature_multiplier);
        ARC_ENV_FIELD("moonEnabled", celestial.moon_enabled);
        ARC_ENV_FIELD("automaticMoonPhase", celestial.automatic_moon_phase);
        ARC_ENV_FIELD("moonPhase", celestial.moon_phase);
        ARC_ENV_FIELD("moonIntensity", celestial.moon_intensity);
        ARC_ENV_FIELD("moonAngularRadiusDegrees", celestial.moon_angular_radius_degrees);
        ARC_ENV_FIELD("starsEnabled", celestial.stars_enabled);
        ARC_ENV_FIELD("starDensity", celestial.star_density);
        ARC_ENV_FIELD("starIntensity", celestial.star_intensity);
        ARC_ENV_FIELD("starTwinkle", celestial.star_twinkle);
        ARC_ENV_FIELD("cloudsEnabled", clouds.enabled);
        ARC_ENV_FIELD("cloudShadows", clouds.cast_shadows);
        ARC_ENV_FIELD("cumulus", clouds.cumulus);
        ARC_ENV_FIELD("cirrus", clouds.cirrus);
        ARC_ENV_FIELD("lightingEnabled", lighting.enabled);
        ARC_ENV_FIELD("lightingColor", lighting.constant_color);
        ARC_ENV_FIELD("diffuseIntensity", lighting.diffuse_intensity);
        ARC_ENV_FIELD("specularIntensity", lighting.specular_intensity);
        ARC_ENV_FIELD("fogEnabled", fog.enabled);
        ARC_ENV_FIELD("fogColor", fog.color);
        ARC_ENV_FIELD("fogDensity", fog.density);
        ARC_ENV_FIELD("fogHeightFalloff", fog.height_falloff);
        ARC_ENV_FIELD("fogStartDistance", fog.start_distance);
        ARC_ENV_FIELD("fogMaxOpacity", fog.max_opacity);
        ARC_ENV_FIELD("fogSunScattering", fog.sun_scattering_strength);
        ARC_ENV_FIELD("indirectLightingEnabled", indirect.enabled);
        ARC_ENV_FIELD("indirectDiffuseIntensity", indirect.diffuse_intensity);
        ARC_ENV_FIELD("reflectionIntensity", indirect.reflection_intensity);
        ARC_ENV_FIELD("emissiveContribution", indirect.emissive_contribution);
        ARC_ENV_FIELD("maximumTraceDistance", indirect.maximum_trace_distance);
        ARC_ENV_FIELD("surfaceCacheDetail", indirect.surface_cache_detail);
        ARC_ENV_FIELD("allowHardwareRayTracing", indirect.allow_hardware_ray_tracing);
#undef ARC_ENV_FIELD
        const auto enumeration = [&](std::string_view name, auto& value, auto choices)
        {
            if (field.name != name) return;
            valid = false;
            if (field.value.kind != archive_value_kind::string) return;
            for (const auto& [text, selected] : choices)
                if (field.value.string == text)
                {
                    value = selected;
                    valid = true;
                    break;
                }
        };
        enumeration(
            "sunMode", celestial.sun_mode,
            std::initializer_list<std::pair<std::string_view, sun_position_mode>>{
                {"manualLight", sun_position_mode::manual_light}, {"geographic", sun_position_mode::geographic}});
        enumeration("timeMode", celestial.time_mode,
                    std::initializer_list<std::pair<std::string_view, celestial_time_mode>>{
                        {"fixed", celestial_time_mode::fixed},
                        {"simulated", celestial_time_mode::simulated},
                        {"systemClock", celestial_time_mode::system_clock}});
        enumeration("lightingSource", lighting.source,
                    std::initializer_list<std::pair<std::string_view, environment_lighting_source>>{
                        {"followSky", environment_lighting_source::follow_sky},
                        {"hdri", environment_lighting_source::hdri},
                        {"constantColor", environment_lighting_source::constant_color}});
        enumeration("indirectLightingMethod", indirect.method,
                    std::initializer_list<std::pair<std::string_view, render::indirect_lighting_method>>{
                        {"autoSelect", render::indirect_lighting_method::auto_select},
                        {"bakedProbe", render::indirect_lighting_method::baked_probe},
                        {"screenSpace", render::indirect_lighting_method::screen_space},
                        {"software", render::indirect_lighting_method::software},
                        {"hybridHardware", render::indirect_lighting_method::hybrid_hardware}});
        if (!valid)
        {
            error = "Invalid cooked WorldEnvironment field: " + field.name;
            return false;
        }
    }
    world.emplace<sky_atmosphere_component>(entity, atmosphere);
    world.emplace<celestial_sky_component>(entity, celestial);
    world.emplace<cloud_layers_component>(entity, clouds);
    world.emplace<environment_lighting_component>(entity, lighting);
    world.emplace<height_fog_component>(entity, fog);
    world.emplace<indirect_lighting_component>(entity, indirect);
    return true;
}
} // namespace arc::scene::detail
