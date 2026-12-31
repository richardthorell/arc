#include <arc/render/render.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <memory>
#include <vector>

TEST_CASE("Analytic sky and diffuse fallback share radiance exposure and daylight calibration")
{
    using namespace arc::render;
    world_environment_data environment;
    environment.atmosphere.tint = {1.0f, 0.5f, 0.25f};
    environment.celestial.sun_direction = {0.0f, -1.0f, 0.0f};
    CHECK(sky_radiance_multiplier(environment) == 6000.0f);
    const auto day = sky_diffuse_fallback(environment);
    CHECK(day[0] == Catch::Approx(1680.0f));
    CHECK(day[1] == Catch::Approx(840.0f));
    CHECK(sky_diffuse_fallback(environment, {0.0f, 1.0f, 0.0f})[0] == Catch::Approx(day[0] * 0.025f));
    environment.radiance_intensity = 2.0f;
    environment.atmosphere.exposure = 3.0f;
    CHECK(sky_diffuse_fallback(environment)[0] == Catch::Approx(day[0] * 6.0f));
    environment.radiance_intensity = 0.0f;
    CHECK(sky_diffuse_fallback(environment)[0] == 0.0f);
    environment.radiance_intensity = 2.0f;
    environment.source = sky_source_mode::solid_color;
    environment.solid_color = {3.0f, 4.0f, 5.0f};
    CHECK(sky_radiance_multiplier(environment) == 2.0f);
    CHECK(sky_diffuse_fallback(environment)[0] == 6.0f);
    environment.source = sky_source_mode::hdri;
    CHECK(sky_radiance_multiplier(environment) == 2.0f);
}
#if !defined(ARC_RENDER_TEST_ASSET_ROOT)
#define ARC_RENDER_TEST_ASSET_ROOT "assets"
#endif

TEST_CASE("CPU irradiance probe baker is deterministic and captures environment fallback")
{
    arc::render::irradiance_probe_volume_descriptor layout;
    layout.local_bounds = {arc::geometric::point3f{-1.0f, 0.5f, -1.0f}, arc::geometric::point3f{1.0f, 1.5f, 1.0f}};
    layout.dimensions = {2u, 1u, 2u};
    layout.spacing = {2.0f, 1.0f, 2.0f};
    layout.blend_distance = 0.25f;

    const arc::render::irradiance_bake_environment environment{.sky_radiance = {0.4f, 0.5f, 0.7f},
                                                               .ground_radiance = {0.1f, 0.08f, 0.05f}};
    const arc::render::irradiance_probe_bake_options options{
        .samples_per_probe = 64u, .maximum_trace_distance = 25.0f, .surface_bias = 0.01f};

    const auto first = arc::render::bake_irradiance_probe_volume(layout, {}, {}, environment, options);
    const auto second = arc::render::bake_irradiance_probe_volume(layout, {}, {}, environment, options);

    REQUIRE(first.volume.probes.size() == 4u);
    REQUIRE(first.statistics.probe_count == 4u);
    REQUIRE(first.statistics.primary_rays == 256u);
    REQUIRE(first.statistics.geometry_hits == 0u);
    REQUIRE(first.volume.content_hash != 0u);
    REQUIRE(first.volume.content_hash == second.volume.content_hash);
    for (std::size_t coefficient = 0; coefficient < first.volume.probes[0].spherical_harmonics.size(); ++coefficient)
        for (std::size_t channel = 0; channel < 3; ++channel)
            REQUIRE(first.volume.probes[0].spherical_harmonics[coefficient][channel] ==
                    Catch::Approx(second.volume.probes[0].spherical_harmonics[coefficient][channel]));
    REQUIRE(first.volume.probes[0].validity == Catch::Approx(1.0f));
    REQUIRE(first.volume.probes[0].mean_distance == Catch::Approx(25.0f));

    const auto upward =
        arc::render::evaluate_irradiance_sh9(first.volume.probes[0].spherical_harmonics, {0.0f, 1.0f, 0.0f});
    const auto downward =
        arc::render::evaluate_irradiance_sh9(first.volume.probes[0].spherical_harmonics, {0.0f, -1.0f, 0.0f});
    REQUIRE(upward[2] > downward[2]);
}

TEST_CASE("CPU irradiance probe baker captures static direct light as bounced diffuse")
{
    arc::render::irradiance_probe_volume_descriptor layout;
    layout.local_bounds = {arc::geometric::point3f{0.0f, 1.0f, 0.0f}, arc::geometric::point3f{0.0f, 1.0f, 0.0f}};
    layout.dimensions = {1u, 1u, 1u};
    layout.spacing = {1.0f, 1.0f, 1.0f};

    const std::array triangles{arc::render::irradiance_bake_triangle{.a = {-20.0f, 0.0f, -20.0f},
                                                                     .b = {20.0f, 0.0f, -20.0f},
                                                                     .c = {20.0f, 0.0f, 20.0f},
                                                                     .normal = {0.0f, 1.0f, 0.0f},
                                                                     .diffuse_albedo = {0.8f, 0.2f, 0.1f},
                                                                     .two_sided = true},
                               arc::render::irradiance_bake_triangle{.a = {-20.0f, 0.0f, -20.0f},
                                                                     .b = {20.0f, 0.0f, 20.0f},
                                                                     .c = {-20.0f, 0.0f, 20.0f},
                                                                     .normal = {0.0f, 1.0f, 0.0f},
                                                                     .diffuse_albedo = {0.8f, 0.2f, 0.1f},
                                                                     .two_sided = true}};
    const std::array lights{arc::render::irradiance_bake_directional_light{.direction = {0.0f, -1.0f, 0.0f},
                                                                           .radiance = {5.0f, 5.0f, 5.0f}}};
    const arc::render::irradiance_bake_environment dark_environment{.sky_radiance = {0.0f, 0.0f, 0.0f},
                                                                    .ground_radiance = {0.0f, 0.0f, 0.0f}};
    const arc::render::irradiance_probe_bake_options options{
        .samples_per_probe = 128u, .maximum_trace_distance = 50.0f, .surface_bias = 0.005f};

    const auto lit = arc::render::bake_irradiance_probe_volume(layout, triangles, lights, dark_environment, options);
    const auto unlit = arc::render::bake_irradiance_probe_volume(layout, triangles, {}, dark_environment, options);

    REQUIRE(lit.statistics.geometry_hits > 0u);
    REQUIRE(lit.statistics.shadow_rays > 0u);
    const auto down_lit =
        arc::render::evaluate_irradiance_sh9(lit.volume.probes[0].spherical_harmonics, {0.0f, -1.0f, 0.0f});
    const auto down_unlit =
        arc::render::evaluate_irradiance_sh9(unlit.volume.probes[0].spherical_harmonics, {0.0f, -1.0f, 0.0f});
    REQUIRE(down_lit[0] > down_unlit[0]);
    REQUIRE(down_lit[0] > down_lit[1]);
}

TEST_CASE("baked irradiance probe volumes cook and decode deterministically")
{
    arc::render::irradiance_probe_volume_descriptor volume;
    volume.local_bounds = {arc::geometric::point3f{-1.0f, -1.0f, -1.0f}, arc::geometric::point3f{1.0f, 1.0f, 1.0f}};
    volume.dimensions = {2u, 2u, 2u};
    volume.spacing = {2.0f, 2.0f, 2.0f};
    volume.blend_distance = 0.5f;
    volume.priority = 3;
    volume.probes.resize(8u);
    for (std::size_t index = 0; index < volume.probes.size(); ++index)
    {
        volume.probes[index].spherical_harmonics[0] = {static_cast<float>(index + 1u), 0.5f, 0.25f};
        volume.probes[index].validity = 1.0f;
        volume.probes[index].visibility = 0.75f;
        volume.probes[index].mean_distance = 4.0f;
        volume.probes[index].distance_variance = 0.5f;
    }

    const auto first = arc::render::encode_irradiance_probe_volume(volume);
    const auto second = arc::render::encode_irradiance_probe_volume(volume);
    REQUIRE_FALSE(first.empty());
    REQUIRE(first == second);

    const auto decoded = arc::render::decode_irradiance_probe_volume(first);
    REQUIRE(decoded);
    REQUIRE(decoded.volume.format_version == arc::render::irradiance_probe_volume_descriptor::current_format_version);
    REQUIRE(decoded.volume.dimensions == std::array<std::uint32_t, 3>{2u, 2u, 2u});
    REQUIRE(decoded.volume.priority == 3);
    REQUIRE(decoded.volume.probes.size() == 8u);
    REQUIRE(decoded.volume.probes[7].spherical_harmonics[0][0] == Catch::Approx(8.0f));
    REQUIRE(decoded.volume.content_hash != 0u);

    auto truncated = first;
    truncated.pop_back();
    REQUIRE_FALSE(arc::render::decode_irradiance_probe_volume(truncated));
}

TEST_CASE("baked irradiance probe resolver uses trilinear validity and environment fallback")
{
    arc::render::irradiance_probe_volume_descriptor volume;
    volume.local_bounds = {arc::geometric::point3f{0.0f, 0.0f, 0.0f}, arc::geometric::point3f{1.0f, 1.0f, 1.0f}};
    volume.dimensions = {2u, 2u, 2u};
    volume.spacing = {1.0f, 1.0f, 1.0f};
    volume.blend_distance = 0.1f;
    volume.probes.resize(8u);
    for (std::size_t index = 0; index < volume.probes.size(); ++index)
    {
        volume.probes[index].spherical_harmonics[0] = {static_cast<float>(index), 0.0f, 0.0f};
        volume.probes[index].validity = 1.0f;
        volume.probes[index].visibility = 1.0f;
    }

    arc::render::irradiance_probe_volume_instance instance{
        .stable_id = 7u,
        .volume = &volume,
        .world_bounds = {arc::geometric::point3f{10.0f, 0.0f, 0.0f}, arc::geometric::point3f{12.0f, 2.0f, 2.0f}}};

    const std::array instances{instance};
    const auto center =
        arc::render::resolve_irradiance_probe_volumes(instances, arc::math::vector3f{11.0f, 1.0f, 1.0f});
    REQUIRE_FALSE(center.fallback_to_environment);
    REQUIRE(center.contributing_volumes == 1u);
    REQUIRE(center.contributing_probes == 8u);
    REQUIRE(center.spherical_harmonics[0][0] == Catch::Approx(3.5f));

    const auto outside =
        arc::render::resolve_irradiance_probe_volumes(instances, arc::math::vector3f{20.0f, 1.0f, 1.0f});
    REQUIRE(outside.fallback_to_environment);
    REQUIRE(outside.contributing_volumes == 0u);

    for (auto& probe : volume.probes)
        probe.validity = 0.0f;
    const auto invalid =
        arc::render::resolve_irradiance_probe_volumes(instances, arc::math::vector3f{11.0f, 1.0f, 1.0f});
    REQUIRE(invalid.fallback_to_environment);
}

TEST_CASE("overlapping irradiance volumes select highest priority and blend equals deterministically")
{
    const auto make_volume = [](float red, std::int32_t priority)
    {
        arc::render::irradiance_probe_volume_descriptor volume;
        volume.local_bounds = {arc::geometric::point3f{0.0f, 0.0f, 0.0f}, arc::geometric::point3f{1.0f, 1.0f, 1.0f}};
        volume.dimensions = {1u, 1u, 1u};
        volume.spacing = {1.0f, 1.0f, 1.0f};
        volume.blend_distance = 0.25f;
        volume.priority = priority;
        volume.probes.resize(1u);
        volume.probes[0].spherical_harmonics[0] = {red, 0.0f, 0.0f};
        return volume;
    };

    auto low = make_volume(1.0f, 0);
    auto high_a = make_volume(4.0f, 5);
    auto high_b = make_volume(8.0f, 5);
    const arc::geometric::box3f bounds{arc::geometric::point3f{-1.0f, -1.0f, -1.0f},
                                       arc::geometric::point3f{1.0f, 1.0f, 1.0f}};
    const std::array instances{
        arc::render::irradiance_probe_volume_instance{.stable_id = 1u, .volume = &low, .world_bounds = bounds},
        arc::render::irradiance_probe_volume_instance{.stable_id = 2u, .volume = &high_a, .world_bounds = bounds},
        arc::render::irradiance_probe_volume_instance{.stable_id = 3u, .volume = &high_b, .world_bounds = bounds}};

    const auto resolved =
        arc::render::resolve_irradiance_probe_volumes(instances, arc::math::vector3f{0.0f, 0.0f, 0.0f});
    REQUIRE_FALSE(resolved.fallback_to_environment);
    REQUIRE(resolved.resolved_priority == 5);
    REQUIRE(resolved.contributing_volumes == 2u);
    REQUIRE(resolved.spherical_harmonics[0][0] == Catch::Approx(6.0f));
}

TEST_CASE("scene lighting data packs sorted capped light arrays")
{
    std::vector<arc::render::directional_light_event> directional;
    for (std::uint32_t index = 0; index < arc::render::max_directional_lights + 2; ++index)
    {
        directional.push_back({.object_id = {index + 10u, 7u},
                               .direction = {0.0f, -1.0f, 0.0f},
                               .color = {1.0f, 1.0f, 1.0f},
                               .intensity = static_cast<float>(index + 1),
                               .label = "sun",
                               .source_angle = 0.00465f});
    }

    std::vector<arc::render::point_light_event> points{
        {.object_id = {.index = 17, .generation = 3},
         .position = {1.0f, 2.0f, 3.0f},
         .color = {1.0f, 0.5f, 0.25f},
         .intensity = 80.0f,
         .range = 4.0f,
         .intensity_unit = arc::render::light_intensity_unit::lumen,
         .source_radius = 0.2f,
         .source_length = 0.5f},
        {.position = {0.0f, 0.0f, 0.0f}, .color = {1.0f, 1.0f, 1.0f}, .intensity = 2.0f, .range = 8.0f}};
    std::vector<arc::render::spot_light_event> spots{{.position = {0.0f, 1.0f, 0.0f},
                                                      .direction = {0.0f, -1.0f, 0.0f},
                                                      .color = {0.8f, 0.9f, 1.0f},
                                                      .intensity = 3.0f,
                                                      .range = 10.0f,
                                                      .inner_angle = 0.2f,
                                                      .outer_angle = 0.7f,
                                                      .source_radius = 0.15f,
                                                      .source_length = 0.4f}};

    arc::render::environment_descriptor environment;
    environment.fallback_color = {0.1f, 0.2f, 0.3f};
    environment.intensity = 1.25f;

    const auto data = arc::render::pack_scene_lighting(directional, points, spots, &environment);
    REQUIRE(data.directional_count == arc::render::max_directional_lights);
    REQUIRE(data.skipped_directional_count == 2);
    REQUIRE(data.directional_lights[0].direction_intensity[3] == Catch::Approx(6.0f));
    REQUIRE(data.directional_lights[0].source_shape[0] == Catch::Approx(0.00465f));
    REQUIRE(data.directional_lights[0].shadow_identity[0] == 15u);
    REQUIRE(data.directional_lights[0].shadow_identity[1] == 7u);
    REQUIRE(data.directional_lights[0].shadow_routing[0] ==
            static_cast<std::uint32_t>(arc::render::directional_shadow_representation::none));
    STATIC_REQUIRE(sizeof(arc::render::directional_light_data) == 160);
    STATIC_REQUIRE(alignof(arc::render::directional_light_data) == 16);
    STATIC_REQUIRE(offsetof(arc::render::directional_light_data, source_shape) == 32);
    STATIC_REQUIRE(offsetof(arc::render::directional_light_data, shadow_identity) == 48);
    STATIC_REQUIRE(offsetof(arc::render::directional_light_data, shadow_routing) == 64);
    STATIC_REQUIRE(offsetof(arc::render::directional_light_data, shadow_parameters) == 80);
    REQUIRE(data.point_count == 2);
    REQUIRE(data.point_lights[0].color_intensity[3] == Catch::Approx(80.0f / (4.0f * arc::math::pi<float>)));
    REQUIRE(data.point_lights[0].object_id_shadow[0] == Catch::Approx(17.0f));
    REQUIRE(data.point_lights[0].object_id_shadow[1] == Catch::Approx(3.0f));
    REQUIRE(data.point_lights[0].shadow_parameters[0] == Catch::Approx(-1.0f));
    REQUIRE(data.point_lights[0].source_shape[0] == Catch::Approx(0.2f));
    REQUIRE(data.point_lights[0].source_shape[1] == Catch::Approx(0.5f));
    REQUIRE(data.spot_count == 1);
    REQUIRE(data.spot_lights[0].params[0] == Catch::Approx(0.7f));
    REQUIRE(data.spot_lights[0].source_shape[0] == Catch::Approx(0.15f));
    REQUIRE(data.spot_lights[0].source_shape[1] == Catch::Approx(0.4f));
    REQUIRE(data.ambient_color_intensity[1] == Catch::Approx(0.2f));
    REQUIRE(data.local_shadow_face_count == 0);
    STATIC_REQUIRE(arc::render::max_local_shadow_faces == 144);

    environment.prefiltered = true;
    environment.diffuse_irradiance = {0.4f, 0.5f, 0.6f};
    environment.diffuse_intensity = 0.75f;
    const auto prefiltered = arc::render::pack_scene_lighting({}, {}, {}, &environment);
    REQUIRE(prefiltered.ambient_color_intensity[0] == Catch::Approx(0.4f));
    REQUIRE(prefiltered.ambient_color_intensity[2] == Catch::Approx(0.6f));
    REQUIRE(prefiltered.ambient_color_intensity[3] == Catch::Approx(0.75f));
}

TEST_CASE("clustered local-light grid is screen/depth aware and bounded")
{
    std::vector<arc::render::point_light_event> points{
        {.position = {0.0f, 0.0f, -5.0f}, .intensity = 10.0f, .range = 1.0f},
        {.position = {50.0f, 0.0f, -5.0f}, .intensity = 10.0f, .range = 1.0f}};
    const auto lighting = arc::render::pack_scene_lighting({}, points, {});

    arc::render::clustered_light_grid_view view{};
    view.viewport_width = 128u;
    view.viewport_height = 64u;
    view.near_plane = 0.1f;
    view.far_plane = 100.0f;

    arc::render::clustered_light_grid_config config{};
    config.tile_size_pixels = 32u;
    config.depth_slices = 4u;
    config.maximum_lights_per_cluster = 1u;
    const auto grid = arc::render::build_clustered_light_grid(lighting, view, config);

    REQUIRE(grid.tiles_x == 4u);
    REQUIRE(grid.tiles_y == 2u);
    REQUIRE(grid.cluster_count == 32u);
    REQUIRE(grid.point_light_references > 0u);
    REQUIRE(grid.point_light_references < grid.cluster_count * lighting.point_count);
    REQUIRE(grid.gpu_words.size() ==
            arc::render::clustered_light_header_words + grid.cluster_count * (1u + config.maximum_lights_per_cluster));

    const std::uint32_t record_words = 1u + config.maximum_lights_per_cluster;
    for (std::uint32_t cluster = 0u; cluster < grid.cluster_count; ++cluster)
    {
        const auto base = arc::render::clustered_light_header_words + cluster * record_words;
        REQUIRE(grid.gpu_words[base] <= config.maximum_lights_per_cluster);
    }
}

TEST_CASE("IES photometric profiles parse, normalize, and sample deterministically")
{
    constexpr std::string_view ies = R"(IESNA:LM-63-2002
[TEST] ARC deterministic fixture
TILT=NONE
1 1000 2 3 2 1 1 0.1 0.1 0.1 1 0 10
0 45 90
0 180
10 20 40
5 10 20
)";

    const auto parsed = arc::render::parse_ies_profile(ies);
    REQUIRE(parsed);
    REQUIRE(parsed.error.empty());
    const auto& profile = parsed.profile;
    REQUIRE(profile.photometric_type == 1u);
    REQUIRE(profile.vertical_angles_degrees.size() == 3u);
    REQUIRE(profile.horizontal_angles_degrees.size() == 2u);
    REQUIRE(profile.normalized_candela.size() == 6u);
    REQUIRE(profile.peak_candela == Catch::Approx(80.0f));
    REQUIRE(profile.declared_lumens == Catch::Approx(1000.0f));
    REQUIRE(profile.normalized_candela[2] == Catch::Approx(1.0f));
    REQUIRE(profile.normalized_candela[5] == Catch::Approx(0.5f));

    const float axis = arc::render::sample_photometric_profile(profile, 0.0f, 0.0f);
    const float vertical_mid = arc::render::sample_photometric_profile(profile, arc::math::pi<float> * 0.25f, 0.0f);
    const float horizontal_mid =
        arc::render::sample_photometric_profile(profile, arc::math::pi<float> * 0.5f, arc::math::pi<float> * 0.5f);
    REQUIRE(axis == Catch::Approx(0.25f));
    REQUIRE(vertical_mid == Catch::Approx(0.5f));
    REQUIRE(horizontal_mid == Catch::Approx(0.75f));

    // 0..180 photometry mirrors deterministically into the rear hemisphere.
    REQUIRE(arc::render::sample_photometric_profile(profile, arc::math::pi<float> * 0.5f,
                                                    arc::math::pi<float> * 1.5f) == Catch::Approx(horizontal_mid));

    arc::render::photometric_profile empty;
    REQUIRE(arc::render::sample_photometric_profile(empty, 0.5f, 0.5f) == Catch::Approx(1.0f));
}

TEST_CASE("IES parser rejects unsupported tilt and malformed distributions")
{
    const auto tilted = arc::render::parse_ies_profile("IESNA:LM-63-2002\nTILT=INCLUDE\n");
    REQUIRE_FALSE(tilted);
    REQUIRE(tilted.error.find("TILT") != std::string::npos);

    const auto dark =
        arc::render::parse_ies_profile("IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 2 1 1 1 1 1 1 1 0 10\n0 90\n0\n0 0\n");
    REQUIRE_FALSE(dark);
    REQUIRE(dark.error.find("positive intensity") != std::string::npos);
}

TEST_CASE("Type C photometry creates linear GPU data with measured hemisphere and symmetry", "[shaping]")
{
    using namespace arc::render;
    photometric_profile profile{.vertical_angles_degrees = {0, 90},
                                .horizontal_angles_degrees = {0, 90},
                                .normalized_candela = {1, 0.5f, 0.25f, 0.0f}};
    constexpr float pi = arc::math::pi<float>;
    CHECK(sample_photometric_profile(profile, pi, 0) == 0);
    CHECK(sample_photometric_profile(profile, 0, pi / 2) == Catch::Approx(0.25f));
    CHECK(sample_photometric_profile(profile, 0, 3 * pi / 2) == Catch::Approx(0.25f));
    CHECK(sample_photometric_profile(profile, 0, pi) == Catch::Approx(1.0f));
    const auto generated = make_photometric_texture(profile);
    REQUIRE(generated);
    const auto& texture = generated.value();
    CHECK(texture.color_space == texture_color_space::linear);
    CHECK(texture.format == texture_format::rgba32f);
    const auto sample = [&](unsigned x, unsigned y)
    {
        float value;
        std::memcpy(&value, texture.pixels.data() + (y * texture.width + x) * sizeof(float) * 4, sizeof(value));
        return value;
    };
    CHECK(sample(0, 0) == 1.0f);
    CHECK(sample(texture.width - 1, 0) == 0.0f);
    CHECK(sample(0, texture.height - 1) == Catch::Approx(1.0f));
    profile.photometric_type = 2;
    CHECK_FALSE(make_photometric_texture(profile));
    profile.photometric_type = 1;
    profile.vertical_angles_degrees[1] = 0;
    CHECK_FALSE(make_photometric_texture(profile));
    const auto huge = parse_ies_profile("IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 4294967295 100 1 1 1 1 1 1 0 10\n");
    CHECK_FALSE(huge);
    profile = {.vertical_angles_degrees = {0, 180},
               .horizontal_angles_degrees = {90, 270},
               .normalized_candela = {0.2f, 0.2f, 1.0f, 1.0f}};
    CHECK(sample_photometric_profile(profile, pi / 2, 0) == Catch::Approx(0.6f));
    CHECK(sample_photometric_profile(profile, pi / 2, pi / 4) == Catch::Approx(0.4f));
    CHECK(sample_photometric_profile(profile, pi / 2, 7 * pi / 4) == Catch::Approx(0.8f));
    CHECK(make_photometric_texture(profile));
}

TEST_CASE("Light shaping packs renderer-generation identity and orientation", "[shaping]")
{
    using namespace arc::render;
    directional_light_event directional{
        .cookie_texture = {11, 3}, .position = {1, 2, 3}, .tangent = {0, 1, 0}, .cookie_size = 4};
    point_light_event point{.ies_texture = {13, 4}, .direction = {1, 0, 0}, .tangent = {0, 0, 1}};
    spot_light_event spot{.cookie_texture = {17, 5}, .ies_texture = {19, 6}, .tangent = {0, 1, 0}};
    const auto packed = pack_scene_lighting({directional}, {point}, {spot}, nullptr);
    CHECK(packed.directional_lights[0].shaping.resources[0] == 11);
    CHECK(packed.directional_lights[0].shaping.resources[1] == 3);
    CHECK(packed.directional_lights[0].shaping.origin_size[3] == 4);
    CHECK(packed.point_lights[0].shaping.resources[2] == 13);
    CHECK(packed.point_lights[0].shaping.resources[3] == 4);
    CHECK(packed.point_lights[0].shaping.direction[0] == 1);
    CHECK(packed.spot_lights[0].shaping.resources[0] == 17);
    CHECK(packed.spot_lights[0].shaping.resources[2] == 19);
    CHECK(packed.spot_lights[0].shaping.tangent[1] == 1);
}

TEST_CASE("light unit and temperature helpers provide stable defaults")
{
    REQUIRE(arc::render::light_intensity_scale(arc::render::light_intensity_unit::unitless, 2.0f, 4.0f) ==
            Catch::Approx(2.0f));
    REQUIRE(arc::render::light_intensity_scale(arc::render::light_intensity_unit::candela, 5.0f, 2.0f) ==
            Catch::Approx(5.0f));
    REQUIRE(arc::render::light_intensity_scale(arc::render::light_intensity_unit::lux, 3.0f, 2.0f) ==
            Catch::Approx(3.0f));
    REQUIRE(arc::render::light_intensity_scale(arc::render::light_intensity_unit::lumen, 4.0f * arc::math::pi<float>) ==
            Catch::Approx(1.0f));
    const auto warm = arc::render::color_temperature_rgb(3000.0f);
    const auto cool = arc::render::color_temperature_rgb(9000.0f);
    REQUIRE(warm[0] >= warm[2]);
    REQUIRE(cool[2] >= cool[0]);
}

TEST_CASE("PBR color transfer and material texture semantics are explicit")
{
    const arc::math::vector3f srgb{0.0f, 0.5f, 1.0f};
    const auto linear = arc::render::srgb_to_linear(srgb);
    const auto round_trip = arc::render::linear_to_srgb(linear);
    REQUIRE(round_trip[0] == Catch::Approx(srgb[0]).margin(1.0e-6f));
    REQUIRE(round_trip[1] == Catch::Approx(srgb[1]).margin(1.0e-5f));
    REQUIRE(round_trip[2] == Catch::Approx(srgb[2]).margin(1.0e-6f));
    REQUIRE(arc::render::texture_semantic_accepts(arc::render::texture_semantic::base_color,
                                                  arc::render::texture_color_space::srgb));
    REQUIRE_FALSE(arc::render::texture_semantic_accepts(arc::render::texture_semantic::normal,
                                                        arc::render::texture_color_space::srgb));
}

TEST_CASE("PBR reference functions stay finite and preserve physical limits")
{
    for (const float roughness : {0.04f, 0.25f, 0.6f, 1.0f})
    {
        const float distribution = arc::render::ggx_distribution(0.75f, roughness);
        const float visibility = arc::render::smith_ggx_correlated(0.6f, 0.7f, roughness);
        REQUIRE(std::isfinite(distribution));
        REQUIRE(std::isfinite(visibility));
        REQUIRE(distribution >= 0.0f);
        REQUIRE(visibility >= 0.0f);
    }
    const auto fresnel = arc::render::fresnel_schlick(0.0f, {0.04f, 0.04f, 0.04f});
    REQUIRE(fresnel[0] == Catch::Approx(1.0f));
    const auto absorption = arc::render::beer_lambert_attenuation({0.5f, 0.25f, 1.0f}, 2.0f, 2.0f);
    REQUIRE(absorption[0] == Catch::Approx(0.5f));
    REQUIRE(absorption[1] == Catch::Approx(0.25f));
    REQUIRE(absorption[2] == Catch::Approx(1.0f));
}

TEST_CASE("LTC lookup generation is deterministic and bilinear sampling is bounded")
{
    const auto table = arc::render::build_ltc_lookup_table(16u);
    REQUIRE(table.resolution == 16u);
    REQUIRE(table.samples.size() == 256u);

    const auto smooth_front = arc::render::sample_ltc_lookup(table, 0.0f, 1.0f);
    const auto rough_front = arc::render::sample_ltc_lookup(table, 1.0f, 1.0f);
    const auto grazing = arc::render::sample_ltc_lookup(table, 0.25f, 0.05f);

    REQUIRE(std::isfinite(smooth_front.inverse_transform[0]));
    REQUIRE(std::isfinite(grazing.inverse_transform[1]));
    // Smooth surfaces must produce a narrow lobe even at normal incidence. The
    // former analytic placeholder used the identity matrix at every roughness.
    REQUIRE(smooth_front.inverse_transform[3] < 0.001f);
    REQUIRE(rough_front.inverse_transform[3] > 1.0f);
    REQUIRE(smooth_front.amplitude_fresnel[0] >= rough_front.amplitude_fresnel[0]);
    REQUIRE(grazing.amplitude_fresnel[1] >= smooth_front.amplitude_fresnel[1]);

    const auto clamped = arc::render::sample_ltc_lookup(table, 4.0f, -2.0f);
    REQUIRE(std::isfinite(clamped.inverse_transform[0]));
    REQUIRE(clamped.amplitude_fresnel[0] >= 0.0f);
    REQUIRE(clamped.amplitude_fresnel[0] <= 1.0f);

    const arc::render::ltc_lookup_table empty;
    const auto identity = arc::render::sample_ltc_lookup(empty, 0.5f, 0.5f);
    REQUIRE(identity.inverse_transform[0] == Catch::Approx(1.0f));
    REQUIRE(identity.inverse_transform[3] == Catch::Approx(1.0f));

    const auto native = arc::render::build_ltc_lookup_table();
    REQUIRE(native.resolution == 64u);
    for (const auto& sample : native.samples)
    {
        for (unsigned component = 0; component < 4; ++component)
            REQUIRE(std::isfinite(sample.inverse_transform[component]));
        REQUIRE(sample.inverse_transform[0] * sample.inverse_transform[3] -
                    sample.inverse_transform[1] * sample.inverse_transform[2] >
                0.0f);
        REQUIRE(sample.amplitude_fresnel[1] <= sample.amplitude_fresnel[0]);
    }
}

TEST_CASE("physical attenuation exposure and area light packing are stable")
{
    REQUIRE(arc::render::inverse_square_attenuation(2.0f, 0.0f) == Catch::Approx(0.25f));
    REQUIRE(arc::render::inverse_square_attenuation(10.0f, 5.0f) == Catch::Approx(0.0f));
    REQUIRE(arc::render::cone_solid_angle(arc::math::pi<float> * 0.5f) == Catch::Approx(2.0f * arc::math::pi<float>));

    arc::render::exposure_settings settings;
    settings.mode = arc::render::exposure_mode::automatic;
    settings.brighten_speed = 4.0f;
    settings.darken_speed = 2.0f;
    auto state = arc::render::adapt_exposure({}, settings, 5.0f, 1.0f / 60.0f, true);
    REQUIRE(state.valid);
    REQUIRE(state.ev100 == Catch::Approx(5.0f));
    const auto adapted = arc::render::adapt_exposure(state, settings, 8.0f, 1.0f, false);
    REQUIRE(adapted.ev100 > state.ev100);
    REQUIRE(adapted.ev100 < 8.0f);

    std::vector<arc::render::area_light_event> areas{{.intensity = 1000.0f,
                                                      .width = 2.0f,
                                                      .height = 1.0f,
                                                      .shape = arc::render::area_light_shape::rectangle,
                                                      .casts_shadows = true,
                                                      .intensity_unit = arc::render::light_intensity_unit::lumen}};
    const auto lighting = arc::render::pack_scene_lighting({}, {}, {}, nullptr, 0, 0, areas);
    REQUIRE(lighting.area_count == 1);
    REQUIRE(lighting.area_lights[0].color_intensity[3] == Catch::Approx(1000.0f / (2.0f * arc::math::pi<float>)));
    REQUIRE(lighting.area_lights[0].dimensions_shadow[2] == Catch::Approx(1.0f));
    REQUIRE(lighting.area_lights[0].dimensions_shadow[3] ==
            Catch::Approx(static_cast<float>(arc::render::area_shadow_representation::unsupported_conventional)));
}

TEST_CASE("photometric exposure uses nit luminance and immediate bounded manual settings", "[calibration]")
{
    using namespace arc::render;
    REQUIRE(ev100_from_luminance(0.125f) == Catch::Approx(0.0f));
    REQUIRE(ev100_from_luminance(128.0f) == Catch::Approx(10.0f));
    REQUIRE(ev100_from_luminance(1000.0f) - ev100_from_luminance(1.0f) == Catch::Approx(std::log2(1000.0f)));
    REQUIRE(128.0f * exposure_multiplier(10.0f) == Catch::Approx(1.0f / 9.6f));
    REQUIRE(exposure_multiplier(10.0f, 1.0f) == Catch::Approx(2.0f * exposure_multiplier(10.0f)));
    REQUIRE(std::isfinite(ev100_from_luminance(0.0f)));
    REQUIRE(std::isfinite(ev100_from_luminance(std::numeric_limits<float>::max())));
    exposure_settings settings;
    settings.mode = exposure_mode::manual;
    settings.manual_ev100 = 14.0f;
    settings.maximum_ev100 = 12.0f;
    auto state = adapt_exposure({.ev100 = 2.0f, .valid = true}, settings, -5.0f, 0.0f);
    REQUIRE(state.ev100 == 12.0f);
    REQUIRE(state.multiplier == Catch::Approx(exposure_multiplier(12.0f)));
}
