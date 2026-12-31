#include <arc/render/lighting.h>
#include <arc/render/render_world.h>

#include <arc/math/constants.h>

#include <ltc_ggx.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <sstream>

namespace arc::render
{

float sky_radiance_multiplier(const world_environment_data& environment) noexcept
{
    if (!std::isfinite(environment.radiance_intensity)) return 0.0f;
    const float intensity = std::max(environment.radiance_intensity, 0.0f);
    if (environment.source != sky_source_mode::physical_atmosphere) return intensity;
    // Keep the analytic sky and ambient fallback in the same brightness domain
    // as physically authored direct lights (several thousand cd/m2 by day).
    constexpr float daytime_sky_radiance = 6000.0f;
    const float exposure =
        std::isfinite(environment.atmosphere.exposure) ? std::max(environment.atmosphere.exposure, 0.001f) : 0.001f;
    return intensity * exposure * daytime_sky_radiance;
}

math::vector3f sky_diffuse_fallback(const world_environment_data& environment,
                                    math::vector3f sun_direction_override) noexcept
{
    const float radiance = sky_radiance_multiplier(environment);
    if (environment.source == sky_source_mode::solid_color) return environment.solid_color * radiance;
    if (environment.source == sky_source_mode::hdri) return environment.lighting.constant_color * radiance;
    auto direction = math::length_squared(sun_direction_override) >= 0.000001f ? sun_direction_override
                                                                               : environment.celestial.sun_direction;
    if (math::length_squared(direction) < 0.000001f) direction = {0.35f, -0.85f, -0.40f};
    direction = math::normalize(direction);
    // Same day/night attenuation as physical_sky in sky_atmosphere.frag.
    const float elevation = std::clamp((-direction[1] + 0.16f) / 0.21f, 0.0f, 1.0f);
    const float daylight = elevation * elevation * (3.0f - 2.0f * elevation);
    return environment.atmosphere.tint * (0.28f * radiance * (0.025f + 0.975f * daylight));
}

namespace
{

float clamp(float value, float min_value, float max_value) noexcept
{
    return std::max(min_value, std::min(value, max_value));
}

float srgb_channel_from_temperature(float value) noexcept
{
    return clamp(value / 255.0f, 0.0f, 1.0f);
}

template <class Light> std::vector<Light> sorted_by_contribution(std::vector<Light> lights)
{
    std::sort(lights.begin(), lights.end(), [](const Light& lhs, const Light& rhs)
              { return estimate_light_contribution(lhs) > estimate_light_contribution(rhs); });
    return lights;
}

} // namespace

photometric_profile_parse_result parse_ies_profile(std::string_view source)
{
    photometric_profile_parse_result result{};
    auto& out = result.profile;
    auto& error = result.error;

    const auto tilt_position = source.find("TILT=");
    if (tilt_position == std::string_view::npos)
    {
        error = "IES profile is missing TILT= declaration";
        return result;
    }
    const auto tilt_end = source.find_first_of("\r\n", tilt_position);
    const auto tilt =
        source.substr(tilt_position + 5u,
                      tilt_end == std::string_view::npos ? std::string_view::npos : tilt_end - (tilt_position + 5u));
    if (tilt != "NONE")
    {
        error = "IES TILT data is not supported yet; use TILT=NONE";
        return result;
    }

    const auto numeric_start = tilt_end == std::string_view::npos ? source.size() : tilt_end + 1u;
    std::istringstream stream(std::string{source.substr(numeric_start)});
    std::uint32_t lamp_count{};
    float lumens_per_lamp{};
    float candela_multiplier{};
    std::uint32_t vertical_count{};
    std::uint32_t horizontal_count{};
    std::uint32_t photometric_type{};
    std::uint32_t units_type{};
    float width{}, length{}, height{}, ballast_factor{}, future_use{}, input_watts{};
    if (!(stream >> lamp_count >> lumens_per_lamp >> candela_multiplier >> vertical_count >> horizontal_count >>
          photometric_type >> units_type >> width >> length >> height >> ballast_factor >> future_use >> input_watts))
    {
        error = "IES photometric header is incomplete";
        return result;
    }
    (void)units_type;
    (void)width;
    (void)length;
    (void)height;
    (void)ballast_factor;
    (void)future_use;
    (void)input_watts;
    if (lamp_count == 0u || vertical_count < 2u || horizontal_count == 0u || vertical_count > 65536u ||
        horizontal_count > 65536u ||
        static_cast<std::uint64_t>(vertical_count) * horizontal_count > 16u * 1024u * 1024u || photometric_type < 1u ||
        photometric_type > 3u || !std::isfinite(lumens_per_lamp) || !std::isfinite(candela_multiplier) ||
        candela_multiplier <= 0.0f)
    {
        error = "IES photometric header contains invalid counts or scaling";
        return result;
    }

    out.vertical_angles_degrees.resize(vertical_count);
    out.horizontal_angles_degrees.resize(horizontal_count);
    for (auto& angle : out.vertical_angles_degrees)
        if (!(stream >> angle) || !std::isfinite(angle))
        {
            error = "IES vertical angle table is incomplete";
            out = {};
            return result;
        }
    for (auto& angle : out.horizontal_angles_degrees)
        if (!(stream >> angle) || !std::isfinite(angle))
        {
            error = "IES horizontal angle table is incomplete";
            out = {};
            return result;
        }

    const auto strictly_non_decreasing = [](const std::vector<float>& values)
    { return std::adjacent_find(values.begin(), values.end(), std::greater_equal<float>{}) == values.end(); };
    if (!strictly_non_decreasing(out.vertical_angles_degrees) ||
        !strictly_non_decreasing(out.horizontal_angles_degrees))
    {
        error = "IES angle tables must be monotonically increasing";
        out = {};
        return result;
    }

    out.normalized_candela.resize(static_cast<std::size_t>(vertical_count) * horizontal_count);
    float peak{};
    for (auto& value : out.normalized_candela)
    {
        if (!(stream >> value) || !std::isfinite(value) || value < 0.0f)
        {
            error = "IES candela table is incomplete or contains invalid values";
            out = {};
            return result;
        }
        value *= candela_multiplier;
        peak = std::max(peak, value);
    }
    if (!(peak > 0.0f) || !std::isfinite(peak))
    {
        error = "IES candela distribution has no positive intensity";
        out = {};
        return result;
    }

    for (auto& value : out.normalized_candela)
        value /= peak;
    out.peak_candela = peak;
    out.declared_lumens = static_cast<float>(lamp_count) * std::max(lumens_per_lamp, 0.0f);
    out.photometric_type = photometric_type;
    return result;
}

float sample_photometric_profile(const photometric_profile& profile, float vertical_angle_radians,
                                 float horizontal_angle_radians) noexcept
{
    if (profile.vertical_angles_degrees.empty() || profile.horizontal_angles_degrees.empty() ||
        profile.normalized_candela.size() !=
            profile.vertical_angles_degrees.size() * profile.horizontal_angles_degrees.size())
        return 1.0f;

    const float radians_to_degrees = 180.0f / math::pi<float>;
    float vertical = std::abs(vertical_angle_radians) * radians_to_degrees;
    if (!std::isfinite(vertical) || !std::isfinite(horizontal_angle_radians)) return 0.0f;
    // Unmeasured hemispheres are dark, not a copy of the last measured angle.
    if (vertical < profile.vertical_angles_degrees.front() - 0.0001f ||
        vertical > profile.vertical_angles_degrees.back() + 0.0001f)
        return 0.0f;
    vertical = std::clamp(vertical, profile.vertical_angles_degrees.front(), profile.vertical_angles_degrees.back());
    float horizontal = std::fmod(horizontal_angle_radians * radians_to_degrees, 360.0f);
    if (horizontal < 0.0f) horizontal += 360.0f;

    const float horizontal_max = profile.horizontal_angles_degrees.back();
    const float horizontal_min = profile.horizontal_angles_degrees.front();
    if (profile.horizontal_angles_degrees.size() == 1u)
        horizontal = profile.horizontal_angles_degrees.front();
    else if (horizontal_max <= 90.0001f)
    {
        if (horizontal > 180.0f) horizontal = 360.0f - horizontal;
        if (horizontal > 90.0f) horizontal = 180.0f - horizontal;
    }
    else if (horizontal_max <= 180.0001f && horizontal > 180.0f)
        horizontal = 360.0f - horizontal;
    else if (horizontal_min >= 89.9999f && horizontal_max <= 270.0001f)
    {
        if (horizontal < 90.0f) horizontal = 180.0f - horizontal;
        if (horizontal > 270.0f) horizontal = 540.0f - horizontal;
    }
    horizontal = std::clamp(horizontal, profile.horizontal_angles_degrees.front(), horizontal_max);

    const auto bracket = [](const std::vector<float>& values, float value)
    {
        const auto upper = std::lower_bound(values.begin(), values.end(), value);
        if (upper == values.begin()) return std::pair<std::size_t, std::size_t>{0u, 0u};
        if (upper == values.end()) return std::pair<std::size_t, std::size_t>{values.size() - 1u, values.size() - 1u};
        const auto high = static_cast<std::size_t>(std::distance(values.begin(), upper));
        return std::pair<std::size_t, std::size_t>{high - 1u, high};
    };
    const auto [v0, v1] = bracket(profile.vertical_angles_degrees, vertical);
    const auto [h0, h1] = bracket(profile.horizontal_angles_degrees, horizontal);
    const auto fraction = [](float value, float low, float high)
    { return high > low ? std::clamp((value - low) / (high - low), 0.0f, 1.0f) : 0.0f; };
    const float tv = fraction(vertical, profile.vertical_angles_degrees[v0], profile.vertical_angles_degrees[v1]);
    const float th = fraction(horizontal, profile.horizontal_angles_degrees[h0], profile.horizontal_angles_degrees[h1]);
    const auto sample = [&](std::size_t h, std::size_t v)
    { return profile.normalized_candela[h * profile.vertical_angles_degrees.size() + v]; };
    const float low = sample(h0, v0) + (sample(h0, v1) - sample(h0, v0)) * tv;
    const float high = sample(h1, v0) + (sample(h1, v1) - sample(h1, v0)) * tv;
    return std::clamp(low + (high - low) * th, 0.0f, 1.0f);
}

core::result<texture_data, std::string> make_photometric_texture(const photometric_profile& profile)
{
    using result = core::result<texture_data, std::string>;
    if (profile.photometric_type != 1u)
        return result::failure(
            "Only Type C IES profiles have an executable angular projection; Type A/B are unsupported");
    if (profile.vertical_angles_degrees.size() < 2 || profile.horizontal_angles_degrees.empty() ||
        profile.normalized_candela.size() !=
            profile.vertical_angles_degrees.size() * profile.horizontal_angles_degrees.size())
        return result::failure("IES profile has invalid angle/sample dimensions");
    const auto angles_valid = [](const std::vector<float>& angles, float maximum)
    {
        return std::all_of(angles.begin(), angles.end(),
                           [=](float a) { return std::isfinite(a) && a >= 0 && a <= maximum; }) &&
               std::adjacent_find(angles.begin(), angles.end(), std::greater_equal<float>{}) == angles.end();
    };
    if (!angles_valid(profile.vertical_angles_degrees, 180.0f) ||
        !angles_valid(profile.horizontal_angles_degrees, 360.0f) ||
        !std::all_of(profile.normalized_candela.begin(), profile.normalized_candela.end(),
                     [](float c) { return std::isfinite(c) && c >= 0 && c <= 1; }))
        return result::failure("IES profile has invalid angles or normalized intensity");
    const auto near = [](float a, float b) { return std::abs(a - b) < 0.0001f; };
    const auto first = profile.horizontal_angles_degrees.front();
    const auto last = profile.horizontal_angles_degrees.back();
    const bool coverage = (near(first, 0) && (profile.horizontal_angles_degrees.size() == 1u || near(last, 90) ||
                                              near(last, 180) || near(last, 360))) ||
                          (near(first, 90) && near(last, 270));
    if (!coverage)
        return result::failure(
            "Unsupported Type C horizontal coverage; expected axial, quadrant, hemisphere or full rotation");
    texture_data texture;
    texture.name = "Peak-normalized Type C IES";
    texture.width = 256;
    texture.height = 512;
    texture.format = texture_format::rgba32f;
    texture.color_space = texture_color_space::linear;
    texture.pixels.resize(texture.width * texture.height * sizeof(float) * 4);
    for (std::uint32_t y = 0; y < texture.height; ++y)
        for (std::uint32_t x = 0; x < texture.width; ++x)
        {
            const float value = sample_photometric_profile(profile, math::pi<float> * x / (texture.width - 1),
                                                           2.0f * math::pi<float> * y / (texture.height - 1));
            if (!std::isfinite(value)) return result::failure("IES profile has non-finite samples");
            const float pixel[]{value, value, value, 1.0f};
            std::memcpy(texture.pixels.data() + (y * texture.width + x) * sizeof(pixel), pixel, sizeof(pixel));
        }
    texture.mips.push_back(
        {.width = texture.width, .height = texture.height, .offset = 0, .size = texture.pixels.size()});
    return result::success(std::move(texture));
}

math::vector3f color_temperature_rgb(float kelvin) noexcept
{
    const float temperature = clamp(kelvin, 1000.0f, 40000.0f) / 100.0f;
    float red = 255.0f;
    float green = 255.0f;
    float blue = 255.0f;

    if (temperature <= 66.0f)
    {
        red = 255.0f;
        green = 99.4708025861f * std::log(temperature) - 161.1195681661f;
        blue = temperature <= 19.0f ? 0.0f : 138.5177312231f * std::log(temperature - 10.0f) - 305.0447927307f;
    }
    else
    {
        red = 329.698727446f * std::pow(temperature - 60.0f, -0.1332047592f);
        green = 288.1221695283f * std::pow(temperature - 60.0f, -0.0755148492f);
        blue = 255.0f;
    }

    return srgb_to_linear(math::vector3f{srgb_channel_from_temperature(red), srgb_channel_from_temperature(green),
                                         srgb_channel_from_temperature(blue)});
}

float light_intensity_scale(light_intensity_unit unit, float intensity, float range) noexcept
{
    (void)range;
    switch (unit)
    {
        case light_intensity_unit::unitless:
            return intensity;
        case light_intensity_unit::lumen:
            return intensity / (4.0f * math::pi<float>);
        case light_intensity_unit::candela:
            return intensity;
        case light_intensity_unit::lux:
            return intensity;
        case light_intensity_unit::nit:
            return intensity;
    }
    return intensity;
}

float inverse_square_attenuation(float distance, float range, float source_radius) noexcept
{
    distance = std::max(distance, std::max(source_radius, 0.001f));
    const float inverse_square = 1.0f / (distance * distance);
    if (range <= 0.0f) return inverse_square;

    const float normalized = std::clamp(distance / range, 0.0f, 1.0f);
    const float cutoff = 1.0f - normalized * normalized * normalized * normalized;
    return inverse_square * cutoff * cutoff;
}

float cone_solid_angle(float half_angle_radians) noexcept
{
    return 2.0f * math::pi<float> * (1.0f - std::cos(std::clamp(half_angle_radians, 0.0f, math::pi<float>)));
}

float exposure_multiplier(float ev100, float compensation_ev) noexcept
{
    if (!std::isfinite(ev100) || !std::isfinite(compensation_ev)) return 1.0f;
    return std::exp2(compensation_ev - ev100) / 1.2f;
}

float ev100_from_luminance(float luminance) noexcept
{
    return std::log2(std::max(std::isfinite(luminance) ? luminance : 0.0f, 1.25e-7f)) + 3.0f;
}

exposure_state adapt_exposure(exposure_state current, const exposure_settings& settings, float metered_ev100,
                              float delta_seconds, bool camera_cut) noexcept
{
    const float target = std::clamp(settings.mode == exposure_mode::manual ? settings.manual_ev100 : metered_ev100,
                                    std::min(settings.minimum_ev100, settings.maximum_ev100),
                                    std::max(settings.minimum_ev100, settings.maximum_ev100));

    if (settings.mode == exposure_mode::manual || !current.valid || camera_cut || !std::isfinite(current.ev100))
        current.ev100 = target;
    else
    {
        const float speed = target < current.ev100 ? settings.brighten_speed : settings.darken_speed;
        const float alpha = 1.0f - std::exp(-std::max(speed, 0.0f) * std::max(delta_seconds, 0.0f));
        current.ev100 += (target - current.ev100) * std::clamp(alpha, 0.0f, 1.0f);
    }
    current.multiplier = exposure_multiplier(current.ev100, settings.compensation_ev);
    current.valid = true;
    return current;
}

ltc_lookup_table build_ltc_lookup_table(std::uint32_t resolution)
{
    ltc_lookup_table table;
    table.resolution = std::clamp(resolution, 4u, 256u);
    table.samples.resize(static_cast<std::size_t>(table.resolution) * table.resolution);

    const auto& fitted = third_party::ltc::samples;
    constexpr auto last = third_party::ltc::resolution - 1u;
    for (std::uint32_t y = 0; y < table.resolution; ++y)
        for (std::uint32_t x = 0; x < table.resolution; ++x)
        {
            const float sx = static_cast<float>(x * last) / static_cast<float>(table.resolution - 1u);
            const float sy = static_cast<float>(y * last) / static_cast<float>(table.resolution - 1u);
            const auto x0 = static_cast<std::uint32_t>(sx);
            const auto y0 = static_cast<std::uint32_t>(sy);
            const auto x1 = std::min(x0 + 1u, last);
            const auto y1 = std::min(y0 + 1u, last);
            float coefficients[6];
            for (std::size_t component = 0; component < 6; ++component)
                coefficients[component] = std::lerp(std::lerp(fitted[y0 * (last + 1u) + x0][component],
                                                              fitted[y0 * (last + 1u) + x1][component], sx - x0),
                                                    std::lerp(fitted[y1 * (last + 1u) + x0][component],
                                                              fitted[y1 * (last + 1u) + x1][component], sx - x0),
                                                    sy - y0);
            table.samples[static_cast<std::size_t>(y) * table.resolution + x] = {
                .inverse_transform = {coefficients[0], coefficients[1], coefficients[2], coefficients[3]},
                .amplitude_fresnel = {coefficients[4], coefficients[5], 0.0f, 0.0f}};
        }
    return table;
}

ltc_lookup_sample sample_ltc_lookup(const ltc_lookup_table& table, float perceptual_roughness, float n_dot_v) noexcept
{
    if (table.resolution < 2u || table.samples.size() != static_cast<std::size_t>(table.resolution) * table.resolution)
        return {};

    const float x = std::clamp(perceptual_roughness, 0.0f, 1.0f) * static_cast<float>(table.resolution - 1u);
    const float view_parameter = std::sqrt(std::clamp(1.0f - n_dot_v, 0.0f, 1.0f));
    const float y = view_parameter * static_cast<float>(table.resolution - 1u);
    const auto x0 = static_cast<std::uint32_t>(std::floor(x));
    const auto y0 = static_cast<std::uint32_t>(std::floor(y));
    const auto x1 = std::min(x0 + 1u, table.resolution - 1u);
    const auto y1 = std::min(y0 + 1u, table.resolution - 1u);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);

    const auto lerp4 = [](const math::vector4f& a, const math::vector4f& b, float t) { return a + (b - a) * t; };
    const auto& s00 = table.samples[static_cast<std::size_t>(y0) * table.resolution + x0];
    const auto& s10 = table.samples[static_cast<std::size_t>(y0) * table.resolution + x1];
    const auto& s01 = table.samples[static_cast<std::size_t>(y1) * table.resolution + x0];
    const auto& s11 = table.samples[static_cast<std::size_t>(y1) * table.resolution + x1];

    return {.inverse_transform = lerp4(lerp4(s00.inverse_transform, s10.inverse_transform, tx),
                                       lerp4(s01.inverse_transform, s11.inverse_transform, tx), ty),
            .amplitude_fresnel = lerp4(lerp4(s00.amplitude_fresnel, s10.amplitude_fresnel, tx),
                                       lerp4(s01.amplitude_fresnel, s11.amplitude_fresnel, tx), ty)};
}

float estimate_light_contribution(const directional_light_event& light) noexcept
{
    return std::max({light.color[0], light.color[1], light.color[2]}) * std::max(light.intensity, 0.0f);
}

float estimate_light_contribution(const point_light_event& light) noexcept
{
    return std::max({light.color[0], light.color[1], light.color[2]}) *
           light_intensity_scale(light.intensity_unit, std::max(light.intensity, 0.0f), light.range);
}

float estimate_light_contribution(const spot_light_event& light) noexcept
{
    const float cone = std::max(cone_solid_angle(light.outer_angle), 0.001f);
    return std::max({light.color[0], light.color[1], light.color[2]}) *
           light_intensity_scale(light.intensity_unit, std::max(light.intensity, 0.0f), light.range) / cone;
}

float estimate_light_contribution(const area_light_event& light) noexcept
{
    const float area = light.shape == area_light_shape::disk ? math::pi<float> * 0.25f * light.width * light.width
                                                             : light.width * light.height;
    return std::max({light.color[0], light.color[1], light.color[2]}) * std::max(light.intensity, 0.0f) *
           std::max(area, 0.001f);
}

namespace
{
light_shaping_data pack_shaping(math::vector3f origin, float size, math::vector3f direction, math::vector3f tangent,
                                texture_handle cookie, texture_handle ies)
{
    return {.origin_size = {origin[0], origin[1], origin[2], size},
            .direction = {direction[0], direction[1], direction[2], 0.0f},
            .tangent = {tangent[0], tangent[1], tangent[2], 0.0f},
            .resources = {cookie.index, cookie.generation, ies.index, ies.generation}};
}
} // namespace

scene_lighting_data pack_scene_lighting(const std::vector<directional_light_event>& directional,
                                        const std::vector<point_light_event>& point,
                                        const std::vector<spot_light_event>& spot,
                                        const environment_descriptor* environment, std::uint32_t point_limit,
                                        std::uint32_t spot_limit, const std::vector<area_light_event>& area)
{
    scene_lighting_data data{};
    if (environment)
    {
        const auto ambient = environment->prefiltered ? environment->diffuse_irradiance : environment->fallback_color;
        const float intensity = environment->prefiltered ? environment->diffuse_intensity : environment->intensity;
        data.ambient_color_intensity = {ambient[0], ambient[1], ambient[2], intensity};
    }

    const auto sorted_directional = sorted_by_contribution(directional);
    const auto sorted_point = sorted_by_contribution(point);
    const auto sorted_spot = sorted_by_contribution(spot);
    const auto sorted_area = sorted_by_contribution(area);

    data.directional_count =
        static_cast<std::uint32_t>(std::min<std::size_t>(sorted_directional.size(), max_directional_lights));
    point_limit = std::min(point_limit, max_point_lights);
    spot_limit = std::min(spot_limit, max_spot_lights);
    data.point_count = static_cast<std::uint32_t>(std::min<std::size_t>(sorted_point.size(), point_limit));
    data.spot_count = static_cast<std::uint32_t>(std::min<std::size_t>(sorted_spot.size(), spot_limit));
    data.area_count = static_cast<std::uint32_t>(std::min<std::size_t>(sorted_area.size(), max_area_lights));
    data.skipped_directional_count = static_cast<std::uint32_t>(sorted_directional.size() - data.directional_count);
    data.skipped_point_count = static_cast<std::uint32_t>(sorted_point.size() - data.point_count);
    data.skipped_spot_count = static_cast<std::uint32_t>(sorted_spot.size() - data.spot_count);
    data.skipped_area_count = static_cast<std::uint32_t>(sorted_area.size() - data.area_count);

    for (std::uint32_t index = 0; index < data.directional_count; ++index)
    {
        const auto& light = sorted_directional[index];
        data.directional_lights[index] = {
            .direction_intensity = {light.direction[0], light.direction[1], light.direction[2], light.intensity},
            .color_flags = {light.color[0], light.color[1], light.color[2], light.casts_shadows ? 1.0f : 0.0f},
            .source_shape = {std::max(light.source_angle, 0.0f), 0.0f, 0.0f, 0.0f},
            .shadow_identity = {light.object_id.index, light.object_id.generation,
                                std::numeric_limits<std::uint32_t>::max(), 0u},
            .shadow_routing = {static_cast<std::uint32_t>(directional_shadow_representation::none),
                               static_cast<std::uint32_t>(light.shadow.filter),
                               std::numeric_limits<std::uint32_t>::max(), 0u},
            .shadow_parameters = {std::clamp(light.shadow.strength, 0.0f, 1.0f), std::max(light.shadow.bias, 0.0f),
                                  std::max(light.shadow.normal_bias, 0.0f), 0.0f},
            .shaping = pack_shaping(light.position, light.cookie_size, light.direction, light.tangent,
                                    light.cookie_texture, {})};
    }

    for (std::uint32_t index = 0; index < data.point_count; ++index)
    {
        const auto& light = sorted_point[index];
        data.point_lights[index] = {
            .position_range = {light.position[0], light.position[1], light.position[2], light.range},
            .color_intensity = {light.color[0], light.color[1], light.color[2],
                                light_intensity_scale(light.intensity_unit, light.intensity, light.range)},
            .object_id_shadow = {static_cast<float>(light.object_id.index),
                                 static_cast<float>(light.object_id.generation), -1.0f, 0.0f},
            .shadow_parameters = {-1.0f, 0.0f, 0.0f, 0.0f},
            .source_shape = {std::max(light.source_radius, 0.0f), std::max(light.source_length, 0.0f), 0.0f, 0.0f},
            .shaping = pack_shaping(light.position, 0.0f, light.direction, light.tangent, light.cookie_texture,
                                    light.ies_texture)};
    }

    for (std::uint32_t index = 0; index < data.spot_count; ++index)
    {
        const auto& light = sorted_spot[index];
        const float intensity =
            light.intensity_unit == light_intensity_unit::lumen
                ? std::max(light.intensity, 0.0f) / std::max(cone_solid_angle(light.outer_angle), 0.001f)
                : light_intensity_scale(light.intensity_unit, light.intensity, light.range);
        data.spot_lights[index] = {
            .position_range = {light.position[0], light.position[1], light.position[2], light.range},
            .direction_inner_angle = {light.direction[0], light.direction[1], light.direction[2], light.inner_angle},
            .color_intensity = {light.color[0], light.color[1], light.color[2], intensity},
            .params = {light.outer_angle, light.casts_shadows ? 1.0f : 0.0f, 0.0f, 0.0f},
            .object_id_shadow = {static_cast<float>(light.object_id.index),
                                 static_cast<float>(light.object_id.generation), -1.0f, 0.0f},
            .shadow_parameters = {-1.0f, 0.0f, 0.0f, 0.0f},
            .source_shape = {std::max(light.source_radius, 0.0f), std::max(light.source_length, 0.0f), 0.0f, 0.0f},
            .shaping = pack_shaping(light.position, 0.0f, light.direction, light.tangent, light.cookie_texture,
                                    light.ies_texture)};
    }

    for (std::uint32_t index = 0; index < data.area_count; ++index)
    {
        const auto& light = sorted_area[index];
        const float width = std::max(light.width, 0.001f);
        const float height = light.shape == area_light_shape::disk ? width : std::max(light.height, 0.001f);
        const float area_size =
            light.shape == area_light_shape::disk ? math::pi<float> * 0.25f * width * width : width * height;
        const float radiance = light.intensity_unit == light_intensity_unit::lumen
                                   ? std::max(light.intensity, 0.0f) /
                                         std::max(math::pi<float> * area_size * (light.two_sided ? 2.0f : 1.0f), 0.001f)
                                   : light_intensity_scale(light.intensity_unit, light.intensity);
        data.area_lights[index] = {
            .position_shape = {light.position[0], light.position[1], light.position[2],
                               static_cast<float>(light.shape)},
            .direction_two_sided = {light.direction[0], light.direction[1], light.direction[2],
                                    light.two_sided ? 1.0f : 0.0f},
            .tangent_width = {light.tangent[0], light.tangent[1], light.tangent[2], width},
            .color_intensity = {light.color[0], light.color[1], light.color[2], radiance},
            .dimensions_shadow = {width, height, light.casts_shadows ? 1.0f : 0.0f,
                                  static_cast<float>(light.casts_shadows
                                                         ? area_shadow_representation::unsupported_conventional
                                                         : area_shadow_representation::none)}};
    }

    return data;
}

std::array<float, directional_shadow_cascade_count> cascade_splits(float near_plane, float far_plane,
                                                                   float split_lambda) noexcept
{
    near_plane = std::max(0.001f, near_plane);
    far_plane = std::max(near_plane + 0.001f, far_plane);
    split_lambda = std::clamp(split_lambda, 0.0f, 1.0f);

    std::array<float, directional_shadow_cascade_count> result{};
    const float range = far_plane - near_plane;
    const float ratio = far_plane / near_plane;
    for (std::uint32_t index = 0; index < directional_shadow_cascade_count; ++index)
    {
        const float p = static_cast<float>(index + 1) / static_cast<float>(directional_shadow_cascade_count);
        const float logarithmic = near_plane * std::pow(ratio, p);
        const float uniform = near_plane + range * p;
        result[index] = split_lambda * logarithmic + (1.0f - split_lambda) * uniform;
    }
    result.back() = far_plane;
    return result;
}

namespace
{

math::vector4f transform_cluster_point(const math::matrix4f& matrix, const math::vector3f& point) noexcept
{
    return {matrix(0, 0) * point[0] + matrix(0, 1) * point[1] + matrix(0, 2) * point[2] + matrix(0, 3),
            matrix(1, 0) * point[0] + matrix(1, 1) * point[1] + matrix(1, 2) * point[2] + matrix(1, 3),
            matrix(2, 0) * point[0] + matrix(2, 1) * point[1] + matrix(2, 2) * point[2] + matrix(2, 3),
            matrix(3, 0) * point[0] + matrix(3, 1) * point[1] + matrix(3, 2) * point[2] + matrix(3, 3)};
}

std::uint32_t cluster_depth_slice(float distance, float near_plane, float far_plane, std::uint32_t slices) noexcept
{
    if (slices <= 1u) return 0u;
    near_plane = std::max(near_plane, 0.001f);
    far_plane = std::max(far_plane, near_plane + 0.001f);
    distance = std::clamp(distance, near_plane, far_plane);
    const float normalized = std::log(distance / near_plane) / std::log(far_plane / near_plane);
    return std::min(static_cast<std::uint32_t>(normalized * static_cast<float>(slices)), slices - 1u);
}

} // namespace

clustered_light_grid build_clustered_light_grid(const scene_lighting_data& lighting,
                                                const clustered_light_grid_view& view,
                                                clustered_light_grid_config config)
{
    clustered_light_grid result{};
    result.config.tile_size_pixels = std::max(config.tile_size_pixels, 1u);
    result.config.depth_slices = std::max(config.depth_slices, 1u);
    result.config.maximum_lights_per_cluster = std::clamp(config.maximum_lights_per_cluster, 1u, 256u);

    const auto width = std::max(view.viewport_width, 1u);
    const auto height = std::max(view.viewport_height, 1u);
    result.tiles_x = (width + result.config.tile_size_pixels - 1u) / result.config.tile_size_pixels;
    result.tiles_y = (height + result.config.tile_size_pixels - 1u) / result.config.tile_size_pixels;
    result.cluster_count = result.tiles_x * result.tiles_y * result.config.depth_slices;

    const std::uint32_t record_words = 1u + result.config.maximum_lights_per_cluster;
    result.gpu_words.assign(
        clustered_light_header_words + static_cast<std::size_t>(result.cluster_count) * record_words, 0u);
    auto& words = result.gpu_words;
    words[0] = result.config.tile_size_pixels;
    words[1] = result.tiles_x;
    words[2] = result.tiles_y;
    words[3] = result.config.depth_slices;
    words[4] = result.config.maximum_lights_per_cluster;
    words[5] = result.cluster_count;
    words[6] = std::bit_cast<std::uint32_t>(std::max(view.near_plane, 0.001f));
    words[7] = std::bit_cast<std::uint32_t>(std::max(view.far_plane, view.near_plane + 0.001f));

    const auto append_reference = [&](std::uint32_t cluster, std::uint32_t reference, clustered_light_kind kind)
    {
        if (cluster >= result.cluster_count) return;
        const auto base = clustered_light_header_words + static_cast<std::size_t>(cluster) * record_words;
        auto& count = words[base];
        if (count >= result.config.maximum_lights_per_cluster)
        {
            ++result.overflow_count;
            return;
        }
        words[base + 1u + count] = reference;
        ++count;
        switch (kind)
        {
            case clustered_light_kind::point:
                ++result.point_light_references;
                break;
            case clustered_light_kind::spot:
                ++result.spot_light_references;
                break;
            case clustered_light_kind::area:
                ++result.area_light_references;
                break;
        }
    };

    const auto append_sphere =
        [&](const math::vector3f& center, float radius, std::uint32_t reference, clustered_light_kind kind)
    {
        radius = std::max(radius, 0.001f);
        const auto dx = center[0] - view.camera_position[0];
        const auto dy = center[1] - view.camera_position[1];
        const auto dz = center[2] - view.camera_position[2];
        const float camera_distance = std::sqrt(dx * dx + dy * dy + dz * dz);
        const float min_distance = std::max(view.near_plane, camera_distance - radius);
        const float max_distance = std::min(view.far_plane, camera_distance + radius);
        if (max_distance < view.near_plane || min_distance > view.far_plane) return;

        std::uint32_t min_tile_x = 0u;
        std::uint32_t max_tile_x = result.tiles_x - 1u;
        std::uint32_t min_tile_y = 0u;
        std::uint32_t max_tile_y = result.tiles_y - 1u;

        const auto view_position = transform_cluster_point(view.view, center);
        const float view_depth = std::max(-view_position[2], view.near_plane);
        if (camera_distance > radius && view_depth > view.near_plane)
        {
            const auto clip = transform_cluster_point(view.view_projection, center);
            if (clip[3] > 1.0e-5f)
            {
                const float ndc_x = clip[0] / clip[3];
                const float ndc_y = clip[1] / clip[3];
                const float ndc_radius_x = std::abs(view.projection(0, 0)) * radius / view_depth;
                const float ndc_radius_y = std::abs(view.projection(1, 1)) * radius / view_depth;
                const float min_px = (std::clamp(ndc_x - ndc_radius_x, -1.0f, 1.0f) * 0.5f + 0.5f) * width;
                const float max_px = (std::clamp(ndc_x + ndc_radius_x, -1.0f, 1.0f) * 0.5f + 0.5f) * width;
                const float min_py = (0.5f - std::clamp(ndc_y + ndc_radius_y, -1.0f, 1.0f) * 0.5f) * height;
                const float max_py = (0.5f - std::clamp(ndc_y - ndc_radius_y, -1.0f, 1.0f) * 0.5f) * height;
                min_tile_x =
                    std::min(static_cast<std::uint32_t>(std::max(min_px, 0.0f)) / result.config.tile_size_pixels,
                             result.tiles_x - 1u);
                max_tile_x =
                    std::min(static_cast<std::uint32_t>(std::max(max_px, 0.0f)) / result.config.tile_size_pixels,
                             result.tiles_x - 1u);
                min_tile_y =
                    std::min(static_cast<std::uint32_t>(std::max(min_py, 0.0f)) / result.config.tile_size_pixels,
                             result.tiles_y - 1u);
                max_tile_y =
                    std::min(static_cast<std::uint32_t>(std::max(max_py, 0.0f)) / result.config.tile_size_pixels,
                             result.tiles_y - 1u);
            }
        }

        const auto min_slice =
            cluster_depth_slice(min_distance, view.near_plane, view.far_plane, result.config.depth_slices);
        const auto max_slice =
            cluster_depth_slice(max_distance, view.near_plane, view.far_plane, result.config.depth_slices);
        for (std::uint32_t slice = min_slice; slice <= max_slice; ++slice)
            for (std::uint32_t y = min_tile_y; y <= max_tile_y; ++y)
                for (std::uint32_t x = min_tile_x; x <= max_tile_x; ++x)
                {
                    const auto cluster = (slice * result.tiles_y + y) * result.tiles_x + x;
                    append_reference(cluster, reference, kind);
                }
    };

    for (std::uint32_t index = 0u; index < std::min(lighting.point_count, max_point_lights); ++index)
        append_sphere(math::vector3f{lighting.point_lights[index].position_range[0],
                                     lighting.point_lights[index].position_range[1],
                                     lighting.point_lights[index].position_range[2]},
                      lighting.point_lights[index].position_range[3],
                      encode_clustered_light_reference(clustered_light_kind::point, index),
                      clustered_light_kind::point);

    for (std::uint32_t index = 0u; index < std::min(lighting.spot_count, max_spot_lights); ++index)
        append_sphere(math::vector3f{lighting.spot_lights[index].position_range[0],
                                     lighting.spot_lights[index].position_range[1],
                                     lighting.spot_lights[index].position_range[2]},
                      lighting.spot_lights[index].position_range[3],
                      encode_clustered_light_reference(clustered_light_kind::spot, index), clustered_light_kind::spot);

    for (std::uint32_t index = 0u; index < std::min(lighting.area_count, max_area_lights); ++index)
    {
        const auto reference = encode_clustered_light_reference(clustered_light_kind::area, index);
        for (std::uint32_t cluster = 0u; cluster < result.cluster_count; ++cluster)
            append_reference(cluster, reference, clustered_light_kind::area);
    }

    words[8] = result.point_light_references;
    words[9] = result.spot_light_references;
    words[10] = result.area_light_references;
    words[11] = result.overflow_count;
    return result;
}

} // namespace arc::render
