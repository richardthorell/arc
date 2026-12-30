#include <arc/scene/render_scene.h>
#include <arc/scene/ui_canvas.h>
#include <arc/scene/world_overlay.h>
#include <arc/scene/camera.h>
#include <arc/scene/environment.h>
#include <arc/scene/hierarchy.h>

#include <arc/diagnostics/log.h>
#include <arc/render/lighting.h>
#include <arc/render/primitives.h>
#include <arc/render/render_world.h>
#include <arc/scene/transforms.h>

#include <algorithm>
#include <cmath>
#include <memory>

namespace arc::scene
{
namespace
{

using ecs::entity;

bool entity_is_active(const ecs::world& scene, entity value)
{
    const auto* active = scene.try_get<active_component>(value);
    return !active || active->active;
}

std::string entity_label(const ecs::world& scene, entity value)
{
    const auto* name = scene.try_get<name_component>(value);
    return name ? name->value : std::string{};
}

std::uint32_t render_layer_mask(const ecs::world& scene, entity value)
{
    const auto* layer = scene.try_get<render_layer_component>(value);
    return layer ? layer->mask : 1u;
}

geometric::box3f transform_bounds(const geometric::box3f& local_bounds, const math::matrix4f& world)
{
    const auto corner_at = [&](std::uint32_t index)
    {
        return math::vector3f{(index & 1u) != 0u ? local_bounds.max[0] : local_bounds.min[0],
                              (index & 2u) != 0u ? local_bounds.max[1] : local_bounds.min[1],
                              (index & 4u) != 0u ? local_bounds.max[2] : local_bounds.min[2]};
    };

    auto transformed = math::transform_point(world, corner_at(0));
    geometric::box3f result{geometric::point3f{transformed}, geometric::point3f{transformed}};
    for (std::uint32_t index = 1; index < 8; ++index)
    {
        transformed = math::transform_point(world, corner_at(index));
        result = geometric::expand(result, geometric::point3f{transformed});
    }
    return result;
}

geometric::box3f world_bounds_for(const ecs::world& scene, entity value, const transform_component& transform)
{
    const auto* bounds = scene.try_get<bounds_component>(value);
    if (bounds)
        return bounds->dirty
                   ? transform_bounds(bounds->local_bounds, transform.dirty ? local_matrix(transform) : transform.world)
                   : bounds->world_bounds;
    return geometric::box3f{geometric::point3f{transform.position - math::vector3f{0.5f, 0.5f, 0.5f}},
                            geometric::point3f{transform.position + math::vector3f{0.5f, 0.5f, 0.5f}}};
}

geometric::box3f scaled_bounds(geometric::box3f bounds, float scale) noexcept
{
    const auto center = geometric::center(bounds).as_vector();
    const auto half_extent = math::mul(math::sub(bounds.max.as_vector(), bounds.min.as_vector()), 0.5f * scale);
    return {geometric::point3f{math::sub(center, half_extent)}, geometric::point3f{math::add(center, half_extent)}};
}

float bounds_distance(const geometric::box3f& bounds, const render::render_camera& camera) noexcept
{
    return math::length(math::sub(geometric::center(bounds).as_vector(), camera.position));
}

bool entity_selected(const ecs::world& scene, entity value)
{
    const auto* selection = scene.try_get<selection_component>(value);
    return selection && selection->selected;
}

render::editor_selection_state entity_selection_state(const ecs::world& scene, entity value,
                                                      const scene_render_editor_options& options)
{
    if (options.selection_outline && entity_selected(scene, value))
        return value == options.primary_selection ? render::editor_selection_state::primary
                                                  : render::editor_selection_state::secondary;
    if (options.selection_outline && options.selection_hierarchy)
    {
        entity current = value;
        for (std::size_t depth = 0; depth < 1024; ++depth)
        {
            const auto* hierarchy = scene.try_get<hierarchy_component>(current);
            if (!hierarchy || !scene.alive(hierarchy->parent)) break;
            current = hierarchy->parent;
            if (entity_selected(scene, current)) return render::editor_selection_state::secondary;
        }
    }
    if (options.hover_outline && value == options.hovered_entity) return render::editor_selection_state::hovered;
    return render::editor_selection_state::none;
}

math::vector3f effective_light_color(const math::vector3f& color, bool use_temperature, float kelvin)
{
    if (!use_temperature) return color;
    return math::mul(color, render::color_temperature_rgb(kelvin));
}

render::render_mobility entity_mobility(const ecs::world& scene, entity value) noexcept
{
    if (const auto* mobility = scene.try_get<mobility_component>(value)) return mobility->value;
    return render::render_mobility::movable;
}

render::water_ocean_grid_descriptor water_grid_descriptor_for(const water_component& water) noexcept
{
    render::water_ocean_grid_descriptor grid;
    grid.visible_distance = water.visible_distance;
    grid.inner_grid_cells = water.settings.quality == ::arc::water::water_quality::low      ? 16u
                            : water.settings.quality == ::arc::water::water_quality::medium ? 24u
                            : water.settings.quality == ::arc::water::water_quality::ultra  ? 48u
                                                                                            : 32u;
    return grid;
}

render::fluid_surface_channels water_fluid_channels_for(const water_component& water) noexcept
{
    render::fluid_surface_channels channels;
    channels.normals = true;
    if (water.type == ::arc::water::water_body_type::ocean)
    {
        channels.displacement = true;
        channels.velocity = true;
        channels.foam = water.settings.foam.enabled;
    }
    // Water currently supplies optical thickness through the Material ABI, not a per-surface depth/thickness field.
    channels.thickness = false;
    return channels;
}

void append_water_authoring_overlay(render::debug_overlay_stream& stream, const transform_component& transform,
                                    const water_component& water, const math::vector3f& surface_origin,
                                    const render::water_ocean_grid_descriptor& grid)
{
    constexpr math::vector4f level_color{0.10f, 0.78f, 1.0f, 1.0f};
    constexpr math::vector4f shape_color{0.05f, 0.72f, 0.95f, 0.90f};
    constexpr math::vector4f point_color{0.35f, 0.90f, 1.0f, 1.0f};
    constexpr math::vector4f metadata_color{0.20f, 0.58f, 0.82f, 0.78f};
    constexpr math::vector4f flow_color{0.25f, 1.0f, 0.68f, 0.92f};

    const auto line = [&](const math::vector3f& start, const math::vector3f& end, const math::vector4f& color,
                          render::debug_overlay_depth_mode depth = render::debug_overlay_depth_mode::tested)
    { stream.lines.push_back({.start = start, .end = end, .color = color, .depth = depth}); };

    const float grid_cell_size = render::water_ocean_grid_cell_size(grid);
    const float marker_radius = std::max(0.5f, std::min(4.0f, grid_cell_size * 4.0f));
    line(surface_origin - math::vector3f{marker_radius, 0.0f, 0.0f},
         surface_origin + math::vector3f{marker_radius, 0.0f, 0.0f}, level_color,
         render::debug_overlay_depth_mode::always);
    line(surface_origin - math::vector3f{0.0f, 0.0f, marker_radius},
         surface_origin + math::vector3f{0.0f, 0.0f, marker_radius}, level_color,
         render::debug_overlay_depth_mode::always);

    if (water.type == ::arc::water::water_body_type::ocean)
    {
        float half_extent = std::ldexp(water.visible_distance, -static_cast<int>(grid.ring_count));
        for (std::uint32_t ring = 0; ring < std::min(grid.ring_count + 1u, 6u); ++ring)
        {
            const float y = surface_origin[1] + 0.03f;
            const math::vector3f corners[]{{surface_origin[0] - half_extent, y, surface_origin[2] - half_extent},
                                           {surface_origin[0] + half_extent, y, surface_origin[2] - half_extent},
                                           {surface_origin[0] + half_extent, y, surface_origin[2] + half_extent},
                                           {surface_origin[0] - half_extent, y, surface_origin[2] + half_extent}};
            const float intensity = 0.35f + static_cast<float>(ring) * 0.08f;
            for (std::uint32_t edge = 0; edge < 4u; ++edge)
                line(corners[edge], corners[(edge + 1u) % 4u], {0.08f, intensity, 0.92f, 0.75f});
            half_extent *= 2.0f;
        }
        return;
    }

    if (water.shape.points.empty()) return;

    auto render_transform = transform;
    render_transform.position[1] += water.water_level;
    render_transform.dirty = true;
    const auto world = local_matrix(render_transform);
    const auto world_point = [&](const math::vector3f& local) { return math::transform_point(world, local); };
    const float point_marker = std::max(0.18f, std::min(1.0f, marker_radius * 0.16f));

    for (std::size_t index = 0; index < water.shape.points.size(); ++index)
    {
        const auto& point = water.shape.points[index];
        const auto position = world_point(point.position);
        line(position - math::vector3f{point_marker, 0.0f, 0.0f}, position + math::vector3f{point_marker, 0.0f, 0.0f},
             point_color, render::debug_overlay_depth_mode::always);
        line(position - math::vector3f{0.0f, 0.0f, point_marker}, position + math::vector3f{0.0f, 0.0f, point_marker},
             point_color, render::debug_overlay_depth_mode::always);

        const auto depth_end = world_point(point.position + math::vector3f{0.0f, -point.depth, 0.0f});
        line(position, depth_end, metadata_color);

        if (water.type != ::arc::water::water_body_type::river) continue;

        const auto& previous = water.shape.points[index == 0u ? index : index - 1u].position;
        const auto& next = water.shape.points[index + 1u < water.shape.points.size() ? index + 1u : index].position;
        auto tangent = math::vector3f{next[0] - previous[0], 0.0f, next[2] - previous[2]};
        if (math::length_squared(tangent) <= 1.0e-6f) tangent = {1.0f, 0.0f, 0.0f};
        tangent = math::normalize(tangent);
        const math::vector3f side{-tangent[2], 0.0f, tangent[0]};
        const float half_width = point.width * 0.5f;
        line(world_point(math::sub(point.position, math::mul(side, half_width))),
             world_point(math::add(point.position, math::mul(side, half_width))), metadata_color);

        if (std::abs(point.flow_speed) > 1.0e-4f)
        {
            const float direction = point.flow_speed < 0.0f ? -1.0f : 1.0f;
            const float arrow_length = std::max(0.5f, std::min(3.0f, std::abs(point.flow_speed)));
            const auto tip_local = math::add(point.position, math::mul(tangent, direction * arrow_length));
            const auto tip = world_point(tip_local);
            line(position, tip, flow_color, render::debug_overlay_depth_mode::always);
            const auto back = math::mul(tangent, direction * -0.28f * arrow_length);
            const auto wing = math::mul(side, 0.14f * arrow_length);
            line(tip, world_point(math::add(tip_local, math::add(back, wing))), flow_color,
                 render::debug_overlay_depth_mode::always);
            line(tip, world_point(math::sub(math::add(tip_local, back), wing)), flow_color,
                 render::debug_overlay_depth_mode::always);
        }
    }

    const std::size_t segment_count = water.type == ::arc::water::water_body_type::lake && water.shape.closed
                                          ? water.shape.points.size()
                                          : water.shape.points.size() - 1u;
    for (std::size_t index = 0; index < segment_count; ++index)
    {
        const auto& first = water.shape.points[index].position;
        const auto& second = water.shape.points[(index + 1u) % water.shape.points.size()].position;
        line(world_point(first), world_point(second), shape_color);
    }
}

void append_mesh_item(ecs::world& scene, render::render_world_packet& packet, render_scene_result& result,
                      const scene_render_editor_options& editor_options, entity value,
                      const transform_component& transform, render::mesh_handle mesh, render::material_handle material,
                      bool visible, bool transparent = false, render::buffer_handle skin = {},
                      std::uint32_t joint_count = 0, std::uint32_t instance_count = 1,
                      const math::vector4f& base_color_tint = math::vector4f::one, bool casts_shadows = true,
                      bool receives_shadows = true, float shadow_lod_bias = 0.0f, float maximum_shadow_distance = 0.0f,
                      bool affects_indirect_lighting = true, float surface_card_density_bias = 0.0f,
                      float distance_field_resolution_bias = 0.0f, bool visible_in_hardware_tracing = true)
{
    if (!entity_is_active(scene, value)) return;

    ++result.renderable_count;
    const bool selected = entity_selected(scene, value);
    if (selected) ++result.selected_count;

    const math::matrix4f world = transform.dirty ? local_matrix(transform) : transform.world;
    packet.items.push_back({.mesh = mesh,
                            .material = material,
                            .model = world,
                            .previous_model = world,
                            .world_bounds = world_bounds_for(scene, value, transform),
                            .render_layer_mask = render_layer_mask(scene, value),
                            .object_id = render::make_render_object_id(value.index, value.generation),
                            .skin_matrices = skin,
                            .skin_joint_count = joint_count,
                            .instance_count = instance_count,
                            .visible = visible,
                            .selected = selected,
                            .selection_state = entity_selection_state(scene, value, editor_options),
                            .transparent = transparent,
                            .casts_shadows = casts_shadows,
                            .receives_shadows = receives_shadows,
                            .mobility = entity_mobility(scene, value),
                            .shadow_lod_bias = shadow_lod_bias,
                            .maximum_shadow_distance = maximum_shadow_distance,
                            .affects_indirect_lighting = affects_indirect_lighting,
                            .surface_card_density_bias = surface_card_density_bias,
                            .distance_field_resolution_bias = distance_field_resolution_bias,
                            .visible_in_hardware_tracing = visible_in_hardware_tracing,
                            .base_color_tint = base_color_tint,
                            .label = entity_label(scene, value)});
}

void append_virtual_mesh_items(ecs::world& scene, render::renderer& renderer, render::render_world_packet& packet,
                               render_scene_result& result, const scene_render_editor_options& editor_options,
                               entity value, const transform_component& transform,
                               const mesh_renderer_component& mesh_renderer)
{
    if (!entity_is_active(scene, value)) return;

    ++result.renderable_count;
    const bool selected = entity_selected(scene, value);
    if (selected) ++result.selected_count;

    if (!mesh_renderer.visible || !renderer.virtual_mesh_alive(mesh_renderer.mesh.virtualized)) return;

    const auto* mesh = renderer.virtual_mesh_data_for(mesh_renderer.mesh.virtualized);
    if (!mesh) return;

    const math::matrix4f world = transform.dirty ? local_matrix(transform) : transform.world;
    const auto object = render::make_render_object_id(value.index, value.generation);
    packet.virtual_items.push_back(
        {.mesh = mesh_renderer.mesh.virtualized,
         .material = mesh_renderer.material,
         .root_node = mesh->root_nodes.size() == 1 ? mesh->root_nodes.front() : render::invalid_virtual_geometry_index,
         .model = world,
         .previous_model = world,
         .world_bounds = scaled_bounds(world_bounds_for(scene, value, transform), mesh_renderer.bounds_scale),
         .render_layer_mask = render_layer_mask(scene, value),
         .object_id = object,
         .visible = mesh_renderer.visible,
         .selected = selected,
         .selection_state = entity_selection_state(scene, value, editor_options),
         .casts_shadows = mesh_renderer.casts_shadows,
         .receives_shadows = mesh_renderer.receives_shadows,
         .mobility = entity_mobility(scene, value),
         .shadow_lod_bias = mesh_renderer.shadow_lod_bias,
         .maximum_shadow_distance = mesh_renderer.maximum_shadow_distance,
         .maximum_draw_distance = mesh_renderer.maximum_draw_distance,
         .geometry_error_scale = std::exp2(mesh_renderer.lod_bias),
         .motion_vector_mode = static_cast<std::uint8_t>(mesh_renderer.motion_vectors),
         .receive_decals = mesh_renderer.receive_decals,
         .occlusion_culling = mesh_renderer.occlusion_culling,
         .affects_indirect_lighting = mesh_renderer.affects_indirect_lighting,
         .surface_card_density_bias = mesh_renderer.surface_card_density_bias,
         .distance_field_resolution_bias = mesh_renderer.distance_field_resolution_bias,
         .visible_in_hardware_tracing = mesh_renderer.visible_in_hardware_tracing,
         .label = entity_label(scene, value)});
}

bool environment_mesh_visible(const ecs::world& scene, entity value, const scene_render_visibility& visibility,
                              bool& transparent)
{
    transparent = false;
    if (const auto* terrain = scene.try_get<terrain_component>(value)) return visibility.terrain && terrain->enabled;
    if (const auto* water = scene.try_get<water_component>(value))
    {
        transparent = true;
        return visibility.water && water->enabled;
    }
    if (const auto* vegetation = scene.try_get<vegetation_component>(value))
        return visibility.vegetation && vegetation->enabled;
    return true;
}

void apply_lod(const ecs::world& scene, entity value, render::mesh_handle& mesh, render::material_handle& material)
{
    const auto* lod = scene.try_get<lod_component>(value);
    if (!lod || !lod->enabled || lod->levels.empty()) return;

    for (const auto& level : lod->levels)
    {
        if (level.mesh.valid())
        {
            mesh = level.mesh;
            material = level.material.valid() ? level.material : material;
            return;
        }
    }
}

render::mesh_handle select_cooked_lod(const render::geometry_resource_handle& geometry,
                                      const render::render_camera& camera, const geometric::box3f& world_bounds,
                                      float error_threshold, std::int32_t forced_lod, float lod_bias) noexcept
{
    const auto lod_count = std::min<std::size_t>(geometry.conventional_lod_count, geometry.conventional_lods.size());
    if (forced_lod >= 0 && static_cast<std::size_t>(forced_lod) < lod_count &&
        geometry.conventional_lods[static_cast<std::size_t>(forced_lod)].valid())
        return geometry.conventional_lods[static_cast<std::size_t>(forced_lod)];
    if (geometry.conventional_lod_count <= 1) return geometry.conventional;
    const auto center = geometric::center(world_bounds).as_vector();
    const auto distance = std::max(math::length(math::sub(center, camera.position)), camera.near_plane);
    const auto projection_scale = std::max(1.0f, 0.5f * static_cast<float>(std::max(1u, camera.render_height)) *
                                                     std::abs(camera.projection(1, 1)));
    const float biased_threshold = std::max(0.0f, error_threshold) * std::exp2(lod_bias);
    return geometry.select_conventional_lod(biased_threshold * distance / projection_scale);
}

render::cloud_layer_data to_render_cloud_layer(const cloud_layer_settings& layer)
{
    return {.enabled = layer.enabled,
            .coverage = layer.coverage,
            .density = layer.density,
            .altitude = layer.altitude,
            .thickness = layer.thickness,
            .scale = layer.scale,
            .detail = layer.detail,
            .softness = layer.softness,
            .wind_direction = layer.wind_direction,
            .wind_speed = layer.wind_speed,
            .lighting_strength = layer.lighting_strength,
            .silver_lining = layer.silver_lining};
}

render::world_environment_data to_render_environment(const ecs::world& scene, entity value,
                                                     const world_environment_settings& settings,
                                                     const scene_render_visibility& visibility)
{
    constexpr math::vector3f default_sun_direction{0.35f, -0.85f, -0.4f};
    constexpr float moon_orbit_x_offset = 0.18f;
    constexpr float moon_orbit_z_offset = 0.12f;
    constexpr float minimum_sun_angular_radius_degrees = 0.01f;
    constexpr float sun_disk_to_angular_radius = 10.664f;

    const auto& world = settings.world;
    const auto& atmosphere = settings.atmosphere;
    const auto& celestial = settings.celestial;
    const auto& clouds = settings.clouds;
    const auto& fog = settings.fog;
    const auto& lighting = settings.lighting;
    const auto& indirect = settings.indirect_lighting;
    const auto label = entity_label(scene, value);

    auto sun_direction = default_sun_direction;
    if (scene.alive(celestial.sun_light))
    {
        if (const auto* transform = scene.try_get<transform_component>(celestial.sun_light))
            sun_direction = forward_direction(*transform);
    }
    const float phase = celestial.automatic_moon_phase
                            ? calculate_moon_phase(celestial.year, celestial.month, celestial.day,
                                                   celestial.local_time_hours, celestial.utc_offset_hours)
                            : std::clamp(celestial.moon_phase, 0.0f, 1.0f);
    const auto moon_direction = math::normalize(
        math::vector3f{-sun_direction[0] + moon_orbit_x_offset * std::sin(phase * math::tau<float>), -sun_direction[1],
                       -sun_direction[2] + moon_orbit_z_offset * std::cos(phase * math::tau<float>)});

    render::world_environment_data output{
        .enabled = world.enabled,
        .sky_visible = world.enabled && world.sky_visible && visibility.sky,
        .affect_lighting = world.enabled && world.affect_lighting,
        .source = static_cast<render::sky_source_mode>(world.source),
        .solid_color = world.solid_color,
        .hdri_texture = world.hdri_texture,
        .hdri_rotation_degrees = world.hdri_rotation_degrees,
        .radiance_intensity = world.radiance_intensity,
        .atmosphere = {.enabled = atmosphere.enabled,
                       .planet_radius = atmosphere.planet_radius,
                       .atmosphere_radius = atmosphere.atmosphere_radius,
                       .rayleigh_strength = atmosphere.rayleigh_strength,
                       .mie_strength = atmosphere.mie_strength,
                       .ozone_strength = atmosphere.ozone_strength,
                       .tint = atmosphere.tint,
                       .ground_albedo = atmosphere.ground_albedo,
                       .mie_anisotropy = atmosphere.mie_anisotropy,
                       .rayleigh_scale_height = atmosphere.rayleigh_scale_height,
                       .mie_scale_height = atmosphere.mie_scale_height,
                       .multi_scattering_factor = atmosphere.multi_scattering_factor,
                       .exposure = atmosphere.exposure,
                       .sun_disk_size = atmosphere.sun_disk_size,
                       .sun_disk_intensity = atmosphere.sun_disk_intensity,
                       .label = label},
        .celestial = {.enabled = celestial.enabled,
                      .sun_direction = sun_direction,
                      .moon_direction = moon_direction,
                      .sun_angular_radius_degrees = std::max(minimum_sun_angular_radius_degrees,
                                                             atmosphere.sun_disk_size * sun_disk_to_angular_radius),
                      .sun_intensity = celestial.sun_intensity_multiplier,
                      .moon_enabled = celestial.moon_enabled,
                      .moon_phase = phase,
                      .moon_intensity = celestial.moon_intensity,
                      .moon_angular_radius_degrees = celestial.moon_angular_radius_degrees,
                      .stars_enabled = celestial.stars_enabled,
                      .star_density = celestial.star_density,
                      .star_intensity = celestial.star_intensity,
                      .star_twinkle = celestial.star_twinkle,
                      .time_seconds = celestial.animation_time_seconds},
        .clouds = {.enabled = clouds.enabled,
                   .cast_shadows = clouds.cast_shadows,
                   .cumulus = to_render_cloud_layer(clouds.cumulus),
                   .cirrus = to_render_cloud_layer(clouds.cirrus)},
        .fog = {.enabled = world.enabled && visibility.fog && fog.enabled,
                .color = fog.color,
                .density = fog.density,
                .height_falloff = fog.height_falloff,
                .start_distance = fog.start_distance,
                .max_opacity = fog.max_opacity,
                .sun_scattering_strength = fog.sun_scattering_strength,
                .label = label},
        .lighting = {.enabled = lighting.enabled,
                     .source = static_cast<render::environment_lighting_source_mode>(lighting.source),
                     .environment = lighting.environment,
                     .hdri_texture = lighting.hdri_texture,
                     .constant_color = lighting.constant_color,
                     .diffuse_intensity = lighting.diffuse_intensity,
                     .specular_intensity = lighting.specular_intensity},
        .indirect_lighting = {.method = indirect.method,
                              .enabled = indirect.enabled,
                              .diffuse_intensity = indirect.diffuse_intensity,
                              .reflection_intensity = indirect.reflection_intensity,
                              .emissive_contribution = indirect.emissive_contribution,
                              .maximum_trace_distance = indirect.maximum_trace_distance,
                              .surface_cache_detail = indirect.surface_cache_detail,
                              .allow_hardware_ray_tracing = indirect.allow_hardware_ray_tracing},
        .label = label};
    return output;
}

} // namespace

void prepare_render_scene_queries(ecs::world& scene)
{
    scene.prepare_query<ui_canvas_component>();
    scene.prepare_query<world_overlay_component>();
    scene.prepare_query<world_environment_component, celestial_sky_component>();
    scene.prepare_query<transform_component, camera_component>();
    scene.prepare_query<world_environment_component>();
    scene.prepare_query<transform_component, mesh_renderer_component>();
    scene.prepare_query<transform_component, terrain_component>();
    scene.prepare_query<transform_component, water_component>();
    scene.prepare_query<transform_component, vegetation_component>();
    scene.prepare_query<transform_component, decal_component>();
    scene.prepare_query<transform_component, skinned_mesh_renderer_component>();
    scene.prepare_query<transform_component, instance_group_component>();
    scene.prepare_query<transform_component, directional_light_component>();
    scene.prepare_query<transform_component, point_light_component>();
    scene.prepare_query<transform_component, spot_light_component>();
    scene.prepare_query<transform_component, area_light_component>();
    scene.prepare_query<transform_component, reflection_probe_component>();
    scene.prepare_query<transform_component, irradiance_probe_component>();
    scene.prepare_query<transform_component, irradiance_probe_volume_component>();
    scene.prepare_query<baked_lighting_component>();
}

render_scene_result render_scene(ecs::world& scene, render::renderer& renderer, std::uint32_t viewport_width,
                                 std::uint32_t viewport_height, render::render_mode mode,
                                 render::mesh_visualization_mode visualization, render::editor_overlay_mode overlay,
                                 bool shadows_enabled, scene_render_visibility environment_visibility,
                                 float delta_seconds, render::debug_overlay_stream debug_overlay,
                                 entity preferred_camera, terrain_render_proxy_cache* terrain_proxies,
                                 double simulation_time_seconds, scene_render_editor_options editor_options)
{
    render_scene_result result{};
    prepare_render_scene_queries(scene);
    update_world_transforms(scene);
    update_world_environments(scene, delta_seconds);

    const auto camera_entity = find_active_camera(scene, preferred_camera);
    const auto* camera_transform = scene.try_get<transform_component>(camera_entity);
    const auto* camera = scene.try_get<camera_component>(camera_entity);

    if (!camera || !camera_transform)
    {
        static bool warned{};
        if (!warned)
        {
            arc::diagnostics::warn("scene", "No active camera found for render extraction");
            warned = true;
        }
        return result;
    }

    camera_view camera_snapshot;
    if (!make_camera_view(*camera, *camera_transform,
                          {.width = static_cast<float>(viewport_width), .height = static_cast<float>(viewport_height)},
                          camera_snapshot))
        return result;
    result.camera_found = true;
    const auto& view = camera_snapshot.view;
    const auto& projection = camera_snapshot.projection;
    const auto& vp = camera_snapshot.view_projection;

    render::render_world_packet world_packet;
    world_packet.gpu_scene_world_id = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&scene));
    world_packet.simulation_time_seconds = simulation_time_seconds;
    const auto camera_key =
        (static_cast<std::uint64_t>(camera_entity.generation) << 32u) | static_cast<std::uint64_t>(camera_entity.index);
    world_packet.render_view_id = world_packet.gpu_scene_world_id ^
                                  (camera_key + 0x9e3779b97f4a7c15ull + (camera_key << 6u) + (camera_key >> 2u));
    world_packet.camera.view = view;
    world_packet.camera.projection = projection;
    world_packet.camera.view_projection = vp;
    world_packet.camera.previous_view_projection = vp;
    world_packet.camera.inverse_view_projection = camera_snapshot.inverse_view_projection;
    world_packet.camera.unjittered_inverse_view_projection = world_packet.camera.inverse_view_projection;
    world_packet.camera.position = world_position(*camera_transform);
    world_packet.camera.forward = world_forward_direction(*camera_transform);
    world_packet.camera.up = world_up_direction(*camera_transform);
    world_packet.camera.clear_color = camera->clear_color;
    world_packet.camera.exposure = camera->exposure;
    world_packet.camera.near_plane = camera->near_plane;
    world_packet.camera.far_plane = camera->far_plane;
    world_packet.camera.render_width = viewport_width;
    world_packet.camera.render_height = viewport_height;
    world_packet.camera.output_width = viewport_width;
    world_packet.camera.output_height = viewport_height;
    world_packet.mode = mode;
    world_packet.visualization = visualization;
    world_packet.overlay = overlay;
    world_packet.shadows_enabled = shadows_enabled;
    world_packet.viewport_width = viewport_width;
    world_packet.viewport_height = viewport_height;
    world_packet.debug_overlay = std::move(debug_overlay);
    scene.view<world_overlay_component>().each(
        [&](entity value, const world_overlay_component& overlay_component)
        {
            if (!entity_is_active(scene, value)) return;
            auto& output = world_packet.debug_overlay;
            output.lines.insert(output.lines.end(), overlay_component.draws.lines.begin(),
                                overlay_component.draws.lines.end());
            output.triangles.insert(output.triangles.end(), overlay_component.draws.triangles.begin(),
                                    overlay_component.draws.triangles.end());
        });

    std::vector<std::pair<entity, const ui_canvas_component*>> canvases;
    scene.view<ui_canvas_component>().each(
        [&](entity value, const ui_canvas_component& canvas)
        {
            if (entity_is_active(scene, value)) canvases.emplace_back(value, &canvas);
        });
    std::sort(canvases.begin(), canvases.end(),
              [](const auto& a, const auto& b)
              {
                  if (a.second->layer != b.second->layer) return a.second->layer < b.second->layer;
                  return a.first.index < b.first.index;
              });
    world_packet.ui.push_clip({0, 0, static_cast<float>(viewport_width), static_cast<float>(viewport_height)});
    for (const auto& [value, canvas] : canvases)
    {
        (void)value;
        auto offset = canvas->offset;
        if (canvas->world_anchor.valid())
        {
            const auto* anchor = scene.try_get<transform_component>(canvas->world_anchor);
            projected_point projected;
            if (!anchor || !entity_is_active(scene, canvas->world_anchor) ||
                !world_to_screen(camera_snapshot, world_position(*anchor) + canvas->world_offset, projected) ||
                !projected.inside)
                continue;
            offset = offset + projected.screen;
        }
        world_packet.ui.append(canvas->draws, canvas->scale, offset);
    }
    world_packet.ui.pop_clip();

    scene.view<world_environment_component>().each(
        [&](entity value, const world_environment_component&)
        {
            if (!entity_is_active(scene, value)) return;
            ++result.world_environment_count;
            if (result.world_environment_count > 1)
            {
                if (world_packet.environment.fallback_reason.empty())
                    world_packet.environment.fallback_reason =
                        "Multiple active world environments found; using the first active entity";
                return;
            }
            const auto settings = read_world_environment_settings(scene, value);
            if (!settings)
            {
                world_packet.environment.fallback_reason =
                    "Active world environment is incomplete; all environment components are required";
                return;
            }
            const auto validation = validate_world_environment(*settings);
            if (!validation.valid)
            {
                world_packet.environment.fallback_reason =
                    "Active world environment is invalid: " + validation.errors.front();
                return;
            }
            world_packet.environment = to_render_environment(scene, value, *settings, environment_visibility);
            ++result.atmosphere_count;
            if (world_packet.environment.fog.enabled) ++result.fog_count;
        });

    scene.view<transform_component, mesh_renderer_component>().each(
        [&](entity value, const transform_component& transform, const mesh_renderer_component& mesh_renderer)
        {
            bool transparent{};
            if (!environment_mesh_visible(scene, value, environment_visibility, transparent)) return;
            const auto* base_material = renderer.material_data_for(mesh_renderer.material);
            const bool blended_base = base_material && base_material->alpha_mode == render::material_alpha_mode::blend;
            transform_component render_transform = transform;
            const auto* water = scene.try_get<water_component>(value);
            if (water)
            {
                render_transform.position[1] += water->water_level;
                if (water->type == ::arc::water::water_body_type::ocean && water->follow_camera)
                {
                    const auto grid = water_grid_descriptor_for(*water);
                    const auto origin =
                        render::water_ocean_grid_origin(world_packet.camera.position, render_transform.position[1],
                                                        render::water_ocean_grid_cell_size(grid));
                    render_transform.position[0] = origin[0];
                    render_transform.position[2] = origin[2];
                }
                render_transform.dirty = true;
            }
            auto renderer_bounds =
                scaled_bounds(world_bounds_for(scene, value, render_transform), mesh_renderer.bounds_scale);
            if (water)
                if (const auto* bounds = scene.try_get<bounds_component>(value))
                    renderer_bounds =
                        scaled_bounds(transform_bounds(bounds->local_bounds, local_matrix(render_transform)),
                                      mesh_renderer.bounds_scale);
            const float camera_distance = bounds_distance(renderer_bounds, world_packet.camera);
            if (mesh_renderer.minimum_draw_distance > 0.0f && camera_distance < mesh_renderer.minimum_draw_distance)
                return;
            const bool may_virtualize =
                mesh_renderer.representation != render::geometry_representation_policy::conventional;
            if (!transparent && !blended_base && may_virtualize &&
                renderer.resolved_config().features.virtual_geometry &&
                renderer.virtual_mesh_alive(mesh_renderer.mesh.virtualized))
            {
                append_virtual_mesh_items(scene, renderer, world_packet, result, editor_options, value, transform,
                                          mesh_renderer);
                return;
            }
            render::mesh_handle mesh = select_cooked_lod(mesh_renderer.mesh, world_packet.camera, renderer_bounds,
                                                         renderer.resolved_config().geometry_error_threshold,
                                                         mesh_renderer.forced_lod, mesh_renderer.lod_bias);
            auto material = mesh_renderer.material;
            if (mesh_renderer.mesh.conventional_lod_count <= 1) apply_lod(scene, value, mesh, material);
            append_mesh_item(scene, world_packet, result, editor_options, value, render_transform, mesh, material,
                             mesh_renderer.visible, transparent, {}, 0, 1, math::vector4f::one,
                             mesh_renderer.casts_shadows, mesh_renderer.receives_shadows, mesh_renderer.shadow_lod_bias,
                             mesh_renderer.maximum_shadow_distance, mesh_renderer.affects_indirect_lighting,
                             mesh_renderer.surface_card_density_bias, mesh_renderer.distance_field_resolution_bias,
                             mesh_renderer.visible_in_hardware_tracing);
            if (!world_packet.items.empty())
            {
                auto& item = world_packet.items.back();
                item.world_bounds = renderer_bounds;
                item.maximum_draw_distance = mesh_renderer.maximum_draw_distance;
                if (water) item.maximum_draw_distance = water->visible_distance;
                item.geometry_error_scale = std::exp2(mesh_renderer.lod_bias);
                item.motion_vector_mode = static_cast<std::uint8_t>(mesh_renderer.motion_vectors);
                item.receive_decals = mesh_renderer.receive_decals;
                item.occlusion_culling = mesh_renderer.occlusion_culling;
            }
        });

    std::vector<ecs::entity_guid> active_terrain_guids;
    scene.view<transform_component, terrain_component>().each(
        [&](entity value, const transform_component& transform, const terrain_component& terrain)
        {
            if (!environment_visibility.terrain || !entity_is_active(scene, value) || !terrain.enabled) return;
            if (!terrain_proxies) return;
            ecs::entity_guid guid{world_packet.gpu_scene_world_id,
                                  (static_cast<std::uint64_t>(value.generation) << 32u) | value.index};
            if (const auto* persistent = scene.try_get<ecs::persistent_id_component>(value)) guid = persistent->value;
            active_terrain_guids.push_back(guid);
            const auto surface = make_legacy_terrain_surface_ir(terrain);
            if (!surface || !terrain_proxies->synchronize(guid, *surface, terrain, renderer)) return;
            const auto* proxy = terrain_proxies->find(guid);
            if (!proxy || proxy->regions.empty()) return;

            const auto world = transform.dirty ? local_matrix(transform) : transform.world;
            const bool selected = entity_selected(scene, value);
            bool submitted_terrain = false;
            for (const auto& region : proxy->regions)
            {
                if (!renderer.mesh_alive(region.geometry.conventional)) continue;
                const auto renderer_bounds = transform_bounds(region.local_bounds, world);
                const auto instance_id = terrain_render_region_instance_id(region.id);
                if (renderer.resolved_config().features.virtual_geometry &&
                    renderer.virtual_mesh_alive(region.geometry.virtualized))
                {
                    const auto* virtual_mesh = renderer.virtual_mesh_data_for(region.geometry.virtualized);
                    if (!virtual_mesh) continue;
                    ++result.renderable_count;
                    if (selected) ++result.selected_count;
                    world_packet.virtual_items.push_back(
                        {.mesh = region.geometry.virtualized,
                         .material = proxy->material,
                         .material_attribute_texture = region.surface_attribute_texture,
                         .root_node = virtual_mesh->root_nodes.size() == 1 ? virtual_mesh->root_nodes.front()
                                                                           : render::invalid_virtual_geometry_index,
                         .model = world,
                         .previous_model = world,
                         .world_bounds = renderer_bounds,
                         .render_layer_mask = render_layer_mask(scene, value),
                         .instance_id = instance_id,
                         .object_id = render::make_render_object_id(value.index, value.generation),
                         .visible = true,
                         .selected = selected,
                         .selection_state = entity_selection_state(scene, value, editor_options),
                         .casts_shadows = terrain.cast_shadows,
                         .receives_shadows = terrain.receive_shadows,
                         .mobility = entity_mobility(scene, value),
                         .shadow_lod_bias = terrain.shadow_lod_bias,
                         .maximum_shadow_distance = terrain.maximum_shadow_distance,
                         .geometry_error_scale = renderer.resolved_config().terrain_geometry_error_scale,
                         .label = entity_label(scene, value)});
                    submitted_terrain = true;
                    continue;
                }

                const auto mesh = select_cooked_lod(region.geometry, world_packet.camera, renderer_bounds,
                                                    renderer.resolved_config().geometry_error_threshold *
                                                        renderer.resolved_config().terrain_geometry_error_scale,
                                                    -1, 0.0f);
                if (!renderer.mesh_alive(mesh)) continue;

                append_mesh_item(scene, world_packet, result, editor_options, value, transform, mesh, proxy->material,
                                 true, false, {}, 0, 1, math::vector4f::one, terrain.cast_shadows,
                                 terrain.receive_shadows, terrain.shadow_lod_bias, terrain.maximum_shadow_distance);
                if (!world_packet.items.empty())
                {
                    auto& item = world_packet.items.back();
                    item.world_bounds = renderer_bounds;
                    item.material_attribute_texture = region.surface_attribute_texture;
                    item.instance_id = instance_id;
                }
                submitted_terrain = true;
            }
            if (submitted_terrain) ++result.terrain_count;
        });
    if (terrain_proxies) terrain_proxies->release_missing(active_terrain_guids, renderer);

    scene.view<transform_component, water_component>().each(
        [&](entity value, const transform_component& transform, const water_component& water)
        {
            if (!environment_visibility.water || !entity_is_active(scene, value) || !water.enabled) return;
            const auto grid = water_grid_descriptor_for(water);
            const float level = transform.position[1] + water.water_level;
            const float grid_cell_size = render::water_ocean_grid_cell_size(grid);
            auto surface_origin = math::vector3f{transform.position[0], level, transform.position[2]};
            if (water.type == ::arc::water::water_body_type::ocean && water.follow_camera)
                surface_origin = render::water_ocean_grid_origin(world_packet.camera.position, level, grid_cell_size);
            const auto* mesh_renderer = scene.try_get<mesh_renderer_component>(value);
            world_packet.fluid_surfaces.push_back(
                {.object_id = render::make_render_object_id(value.index, value.generation),
                 .material = mesh_renderer ? mesh_renderer->material : render::material_handle{},
                 .position = transform.position,
                 .surface_origin = surface_origin,
                 .source_kind = render::fluid_surface_source_kind::water,
                 .channels = water_fluid_channels_for(water),
                 .water = {.type = water.type,
                           .settings = water.settings,
                           .water_level = level,
                           .visible_distance = water.visible_distance,
                           .finest_grid_cell_size = grid_cell_size,
                           .grid_ring_count = grid.ring_count,
                           .priority = water.priority,
                           .follow_camera = water.follow_camera,
                           .shoreline_enabled = water.shoreline_enabled,
                           .underwater_enabled = water.underwater_enabled},
                 .label = entity_label(scene, value)});
            if (entity_selected(scene, value))
                append_water_authoring_overlay(world_packet.debug_overlay, transform, water, surface_origin, grid);
            ++result.water_count;
        });

    scene.view<transform_component, vegetation_component>().each(
        [&](entity value, const transform_component& transform, const vegetation_component& vegetation)
        {
            if (!environment_visibility.vegetation || !entity_is_active(scene, value) || !vegetation.enabled) return;
            world_packet.vegetation.push_back(
                {.object_id = render::make_render_object_id(value.index, value.generation),
                 .position = transform.position,
                 .density = vegetation.density,
                 .patch_size = vegetation.patch_size,
                 .color = vegetation.color,
                 .wind_strength = vegetation.wind_strength,
                 .wind_speed = vegetation.wind_speed,
                 .cast_shadows = vegetation.cast_shadows,
                 .shadow_lod_bias = vegetation.shadow_lod_bias,
                 .maximum_shadow_distance = vegetation.maximum_shadow_distance,
                 .label = entity_label(scene, value)});
            ++result.vegetation_count;
            result.vegetation_instance_count += vegetation.density;
        });

    scene.view<transform_component, decal_component>().each(
        [&](entity value, const transform_component& transform, const decal_component& decal)
        {
            if (!environment_visibility.decals || !entity_is_active(scene, value) || !decal.enabled) return;
            const math::matrix4f world = transform.dirty ? local_matrix(transform) : transform.world;
            world_packet.decals.push_back({.object_id = render::make_render_object_id(value.index, value.generation),
                                           .model = world,
                                           .world_bounds = world_bounds_for(scene, value, transform),
                                           .color = decal.color,
                                           .texture = decal.texture,
                                           .opacity = decal.opacity,
                                           .label = entity_label(scene, value)});
            ++result.decal_count;
        });

    scene.view<transform_component, skinned_mesh_renderer_component>().each(
        [&](entity value, const transform_component& transform, const skinned_mesh_renderer_component& mesh_renderer)
        {
            append_mesh_item(scene, world_packet, result, editor_options, value, transform, mesh_renderer.mesh,
                             mesh_renderer.material, mesh_renderer.visible, false, mesh_renderer.skin_matrices,
                             mesh_renderer.joint_count, 1, math::vector4f::one, mesh_renderer.casts_shadows,
                             mesh_renderer.receives_shadows, mesh_renderer.shadow_lod_bias,
                             mesh_renderer.maximum_shadow_distance);
        });

    scene.view<transform_component, instance_group_component>().each(
        [&](entity value, const transform_component& transform, const instance_group_component& instances)
        {
            append_mesh_item(scene, world_packet, result, editor_options, value, transform, instances.mesh,
                             instances.material, instances.visible, false, {}, 0, instances.instance_count);
        });

    scene.view<transform_component, directional_light_component>().each(
        [&](entity value, const transform_component& transform, const directional_light_component& light)
        {
            if (!entity_is_active(scene, value) || !light.enabled) return;
            world_packet.directional_lights.push_back(
                {.object_id = render::make_render_object_id(value.index, value.generation),
                 .direction = world_forward_direction(transform),
                 .color = effective_light_color(light.color, light.use_color_temperature, light.temperature_kelvin),
                 .intensity = light.intensity,
                 .casts_shadows = light.casts_shadows,
                 .enabled = light.enabled,
                 .use_color_temperature = light.use_color_temperature,
                 .temperature_kelvin = light.temperature_kelvin,
                 .intensity_unit = light.intensity_unit,
                 .cookie_texture = light.cookie_texture,
                 .shadow = light.shadow,
                 .cascades = light.cascades,
                 .mobility = entity_mobility(scene, value),
                 .label = entity_label(scene, value),
                 .source_angle = light.source_angle,
                 .position = world_position(transform),
                 .tangent =
                     math::normalize(math::cross(world_forward_direction(transform), world_up_direction(transform))),
                 .cookie_size = light.cookie_size});
            ++result.directional_light_count;
        });

    scene.view<transform_component, point_light_component>().each(
        [&](entity value, const transform_component& transform, const point_light_component& light)
        {
            if (!entity_is_active(scene, value) || !light.enabled) return;
            world_packet.point_lights.push_back(
                {.object_id = render::make_render_object_id(value.index, value.generation),
                 .position = world_position(transform),
                 .color = effective_light_color(light.color, light.use_color_temperature, light.temperature_kelvin),
                 .intensity = light.intensity,
                 .range = light.range,
                 .casts_shadows = light.casts_shadows,
                 .enabled = light.enabled,
                 .use_color_temperature = light.use_color_temperature,
                 .temperature_kelvin = light.temperature_kelvin,
                 .intensity_unit = light.intensity_unit,
                 .cookie_texture = light.cookie_texture,
                 .shadow = light.shadow,
                 .mobility = entity_mobility(scene, value),
                 .label = entity_label(scene, value),
                 .source_radius = light.source_radius,
                 .source_length = light.source_length,
                 .ies_texture = light.ies_texture,
                 .direction = world_forward_direction(transform),
                 .tangent =
                     math::normalize(math::cross(world_forward_direction(transform), world_up_direction(transform)))});
            ++result.point_light_count;
        });

    scene.view<transform_component, spot_light_component>().each(
        [&](entity value, const transform_component& transform, const spot_light_component& light)
        {
            if (!entity_is_active(scene, value) || !light.enabled) return;
            world_packet.spot_lights.push_back(
                {.object_id = render::make_render_object_id(value.index, value.generation),
                 .position = world_position(transform),
                 .direction = world_forward_direction(transform),
                 .color = effective_light_color(light.color, light.use_color_temperature, light.temperature_kelvin),
                 .intensity = light.intensity,
                 .range = light.range,
                 .inner_angle = light.inner_angle,
                 .outer_angle = light.outer_angle,
                 .casts_shadows = light.casts_shadows,
                 .enabled = light.enabled,
                 .use_color_temperature = light.use_color_temperature,
                 .temperature_kelvin = light.temperature_kelvin,
                 .intensity_unit = light.intensity_unit,
                 .cookie_texture = light.cookie_texture,
                 .shadow = light.shadow,
                 .mobility = entity_mobility(scene, value),
                 .label = entity_label(scene, value),
                 .source_radius = light.source_radius,
                 .source_length = light.source_length,
                 .ies_texture = light.ies_texture,
                 .tangent =
                     math::normalize(math::cross(world_forward_direction(transform), world_up_direction(transform)))});
            ++result.spot_light_count;
        });

    scene.view<transform_component, area_light_component>().each(
        [&](entity value, const transform_component& transform, const area_light_component& light)
        {
            if (!entity_is_active(scene, value) || !light.enabled) return;
            const auto direction = world_forward_direction(transform);
            const auto up = world_up_direction(transform);
            const auto tangent = math::normalize(math::cross(direction, up));
            world_packet.area_lights.push_back(
                {.object_id = render::make_render_object_id(value.index, value.generation),
                 .position = world_position(transform),
                 .direction = direction,
                 .tangent = tangent,
                 .color = effective_light_color(light.color, light.use_color_temperature, light.temperature_kelvin),
                 .intensity = light.intensity,
                 .width = light.width,
                 .height = light.height,
                 .shape = light.shape,
                 .two_sided = light.two_sided,
                 .casts_shadows = light.casts_shadows,
                 .enabled = light.enabled,
                 .use_color_temperature = light.use_color_temperature,
                 .temperature_kelvin = light.temperature_kelvin,
                 .intensity_unit = light.intensity_unit,
                 .shadow = light.shadow,
                 .mobility = entity_mobility(scene, value),
                 .label = entity_label(scene, value)});
            ++result.area_light_count;
        });

    scene.view<transform_component, reflection_probe_component>().each(
        [&](entity value, const transform_component& transform, const reflection_probe_component& probe)
        {
            if (!entity_is_active(scene, value) || !probe.enabled) return;
            world_packet.reflection_probes.push_back({.position = transform.position,
                                                      .box_extents = probe.box_extents,
                                                      .radius = probe.radius,
                                                      .blend_distance = probe.blend_distance,
                                                      .intensity = probe.intensity,
                                                      .priority = probe.priority,
                                                      .cubemap = probe.cubemap,
                                                      .resolution = probe.resolution,
                                                      .shape = static_cast<std::uint8_t>(probe.shape),
                                                      .update_policy = static_cast<std::uint8_t>(probe.update_policy),
                                                      .label = entity_label(scene, value)});
            ++result.reflection_probe_count;
        });

    scene.view<transform_component, irradiance_probe_component>().each(
        [&](entity value, const transform_component& transform, const irradiance_probe_component& probe)
        {
            if (!entity_is_active(scene, value) || !probe.enabled) return;
            world_packet.irradiance_probes.push_back({.position = transform.position,
                                                      .radius = probe.radius,
                                                      .visibility = probe.visibility,
                                                      .intensity = probe.intensity,
                                                      .priority = probe.priority,
                                                      .spherical_harmonics = probe.spherical_harmonics,
                                                      .label = entity_label(scene, value)});
            ++result.irradiance_probe_count;
        });

    scene.view<transform_component, irradiance_probe_volume_component>().each(
        [&](entity value, const transform_component& transform, const irradiance_probe_volume_component& probe)
        {
            if (!entity_is_active(scene, value) || !probe.enabled || !probe.runtime_volume) return;
            const math::matrix4f world = transform.dirty ? local_matrix(transform) : transform.world;
            world_packet.irradiance_probe_volumes.push_back(
                {.stable_id =
                     (static_cast<std::uint64_t>(value.generation) << 32u) | static_cast<std::uint64_t>(value.index),
                 .world_bounds = transform_bounds(probe.runtime_volume->local_bounds, world),
                 .volume = probe.runtime_volume,
                 .intensity = probe.intensity,
                 .priority_bias = probe.priority_bias,
                 .label = entity_label(scene, value)});
        });

    scene.view<baked_lighting_component>().each(
        [&](entity value, const baked_lighting_component& baked)
        {
            if (!entity_is_active(scene, value) || !baked.enabled) return;
            world_packet.baked_lighting.push_back(
                {.object_id = render::make_render_object_id(value.index, value.generation),
                 .lightmap = baked.lightmap,
                 .directional_lightmap = baked.directional_lightmap,
                 .uv_channel = baked.uv_channel,
                 .scale_offset = baked.scale_offset,
                 .intensity = baked.intensity});
        });

    const auto lighting = render::pack_scene_lighting(world_packet.directional_lights, world_packet.point_lights,
                                                      world_packet.spot_lights, nullptr, render::max_point_lights,
                                                      render::max_spot_lights, world_packet.area_lights);
    result.skipped_directional_light_count = lighting.skipped_directional_count;
    result.skipped_point_light_count = lighting.skipped_point_count;
    result.skipped_spot_light_count = lighting.skipped_spot_count;
    result.skipped_area_light_count = lighting.skipped_area_count;

    result.environment = world_packet.environment;
    // Classify the final material after LOD/section overrides, before sorting,
    // batching and GPU scene flags. Blended surfaces cannot enter the G-buffer.
    for (auto& item : world_packet.items)
        if (const auto* material = renderer.material_data_for(item.material))
            item.transparent = item.transparent || material->alpha_mode == render::material_alpha_mode::blend;
    const bool gpu_driven = renderer.resolved_config().features.gpu_driven_rendering;
    render::prepare_render_world(world_packet, {.gpu_driven = gpu_driven});
    result.submitted_draw_count = gpu_driven
                                      ? world_packet.items.size() + world_packet.virtual_items.size()
                                      : world_packet.visible_items.size() + world_packet.visible_virtual_items.size();
    result.culled_count = world_packet.culled_item_count;
    result.culled_virtual_cluster_count = world_packet.culled_virtual_cluster_count;
    result.instance_batch_count = world_packet.instance_batches.size();
    result.indirect_draw_count = world_packet.indirect_draws.size();

    render::render_event_buffer buffer;
    render::render_event_writer writer(buffer);
    writer.render_world(std::make_shared<render::render_world_packet>(std::move(world_packet)), "scene");
    renderer.frame_queue().submit(std::move(buffer));
    return result;
}

} // namespace arc::scene
