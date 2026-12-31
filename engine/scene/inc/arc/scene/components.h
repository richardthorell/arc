#pragma once

#include <arc/assets/assets.h>
#include <arc/assets/water_types.h>
#include <arc/render/handles.h>
#include <arc/render/lighting.h>
#include <arc/render/lighting_scene.h>
#include <arc/render/render_backend.h>
#include <arc/render/virtual_mesh.h>
#include <arc/ecs/entity.h>
#include <arc/ecs/identity.h>
#include <arc/ecs/hierarchy.h>
#include <arc/ecs/partition.h>
#include <arc/ecs/prefab.h>
#include <arc/geometric/box.h>
#include <arc/math/math.h>
#include <arc/water/water_types.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace arc::scene
{

/**
 * @brief Human-readable entity name for editor and diagnostics.
 */
struct name_component
{
    std::string value;
};

using persistent_id_component = ecs::persistent_id_component;
using hierarchy_component = ecs::hierarchy_component;
using prefab_instance_component = ecs::prefab_instance_component;
using world_region_component = ecs::world_region_component;

/**
 * @brief Local/world transform for a scene entity.
 */
struct transform_component
{
    math::vector3f position{};
    math::quatf rotation{};
    math::vector3f scale = math::vector3f::one;
    math::matrix4f world{math::identity<float, 4>()};
    bool dirty{true};

    /**
     * @brief Mark the cached world matrix as stale.
     */
    void mark_dirty() noexcept
    {
        dirty = true;
    }

    /**
     * @brief Set local position and invalidate cached world data.
     */
    void set_position(const math::vector3f& value) noexcept
    {
        position = value;
        mark_dirty();
    }

    /**
     * @brief Set local rotation and invalidate cached world data.
     */
    void set_rotation(const math::quatf& value) noexcept
    {
        rotation = value;
        mark_dirty();
    }

    /**
     * @brief Set local scale and invalidate cached world data.
     */
    void set_scale(const math::vector3f& value) noexcept
    {
        scale = value;
        mark_dirty();
    }
};

/**
 * @brief Editor/game tag used for grouping or lightweight labels.
 */
struct tag_component
{
    std::string value;
};

/**
 * @brief Runtime active flag used to filter scene extraction and updates.
 */
struct active_component
{
    bool active{true};
};

/**
 * @brief Authored gameplay Flow Graph binding instantiated for this entity in Play.
 *
 * graph uses a stable asset GUID as its authority and retains a project-relative path
 * hint for recovery. The editor compiles the graph once per unique asset when a Play
 * World starts while each entity owns its own Flow VM state.
 */
struct flow_component
{
    assets::asset_reference graph{.expected_type = assets::asset_types::flow_graph};
    bool enabled{true};
};

/**
 * @brief Editor selection state for an entity.
 */
struct selection_component
{
    bool selected{true};
};

/**
 * @brief Local and world axis-aligned bounds for culling, picking, and editor display.
 */
struct bounds_component
{
    geometric::box3f local_bounds{};
    geometric::box3f world_bounds{};
    bool dirty{true};
};

/**
 * @brief Camera projection type.
 */
enum class camera_projection
{
    perspective,
    orthographic
};

/**
 * @brief Camera component using right-handed +Y-up, -Z-forward scene space.
 */
struct camera_component
{
    camera_projection projection{camera_projection::perspective};
    float fov_y_radians{1.0471975512f};
    float near_plane{0.01f};
    float far_plane{1000.0f};
    float orthographic_height{10.0f};
    bool active{true};
    math::vector4f clear_color{0.10f, 0.22f, 0.34f, 1.0f};
    render::exposure_settings exposure{};
    render::camera_anti_aliasing_override anti_aliasing{render::camera_anti_aliasing_override::inherit};
};

/** @brief Per-renderer motion-vector authoring policy. */
enum class mesh_motion_vector_mode : std::uint8_t
{
    automatic,
    always,
    disabled
};

/**
 * @brief Renderable static mesh component.
 */
struct mesh_renderer_component
{
    /** Conventional LODs and virtual pages realized from the serialized mesh asset reference. */
    render::geometry_resource_handle mesh{};
    render::material_handle material{};
    render::geometry_representation_policy representation{render::geometry_representation_policy::auto_select};
    bool visible{true};
    bool casts_shadows{true};
    bool receives_shadows{true};
    float shadow_lod_bias{};
    float maximum_shadow_distance{};
    mesh_motion_vector_mode motion_vectors{mesh_motion_vector_mode::automatic};
    bool receive_decals{true};
    bool occlusion_culling{true};
    float bounds_scale{1.0f};
    float minimum_draw_distance{};
    float maximum_draw_distance{};
    std::int32_t forced_lod{-1};
    float lod_bias{};
    bool affects_indirect_lighting{true};
    float surface_card_density_bias{};
    float distance_field_resolution_bias{};
    bool visible_in_hardware_tracing{true};
};

/**
 * @brief Legacy persisted virtual renderer accepted only for document migration.
 *
 * New runtime and authored data
 * uses @ref mesh_renderer_component.
 */
struct virtual_mesh_renderer_component
{
    render::virtual_mesh_handle mesh{};
    render::material_handle material{};
    bool visible{true};
    bool casts_shadows{true};
    bool receives_shadows{true};
    float shadow_lod_bias{};
    float maximum_shadow_distance{};
    math::vector4f base_color_tint = math::vector4f::one;
};

/**
 * @brief Renderable skinned mesh component. Animation data can fill the skin palette later.
 */
struct skinned_mesh_renderer_component
{
    render::mesh_handle mesh{};
    render::material_handle material{};
    render::buffer_handle skin_matrices{};
    std::uint32_t joint_count{};
    bool visible{true};
    bool casts_shadows{true};
    bool receives_shadows{true};
    float shadow_lod_bias{};
    float maximum_shadow_distance{};
};

/**
 * @brief One mesh/material choice in a screen-size LOD chain.
 */
struct lod_level
{
    float screen_coverage{1.0f};
    render::mesh_handle mesh{};
    render::material_handle material{};
};

/**
 * @brief LOD settings for render extraction.
 */
struct lod_component
{
    std::vector<lod_level> levels;
    bool enabled{true};
};

/**
 * @brief Simple instance group using one mesh/material pair.
 */
struct instance_group_component
{
    render::mesh_handle mesh{};
    render::material_handle material{};
    std::uint32_t instance_count{1};
    bool visible{true};
};

/**
 * @brief Scene render layer mask used by extraction and culling.
 */
struct render_layer_component
{
    std::uint32_t mask{1u};
};

/** @brief Expected runtime mobility used by shadow caching and editor tools. */
struct mobility_component
{
    render::render_mobility value{render::render_mobility::movable};
};

/**
 * @brief Directional light. Direction is the owning transform's local -Z axis.
 */
struct directional_light_component
{
    math::vector3f color = math::vector3f::one;
    float intensity{100000.0f};
    bool casts_shadows{false};
    bool enabled{true};
    bool use_color_temperature{};
    float temperature_kelvin{6500.0f};
    render::light_intensity_unit intensity_unit{render::light_intensity_unit::lux};
    render::texture_handle cookie_texture{};
    render::shadow_settings shadow{};
    render::directional_shadow_settings cascades{};
    /** Angular diameter of the directional emitter in radians (Source Angle). Zero is an ideal sun/directional source.
     */
    float source_angle{0.0f};
    /** Optional authored 2D cookie texture used by directional projection. */
    assets::asset_reference cookie_asset{.expected_type = assets::asset_types::texture_2d};
    float cookie_size{10.0f};
};

/**
 * @brief Omnidirectional point light.
 */
struct point_light_component
{
    math::vector3f color = math::vector3f::one;
    float intensity{800.0f};
    float range{10.0f};
    bool casts_shadows{false};
    bool enabled{true};
    bool use_color_temperature{};
    float temperature_kelvin{6500.0f};
    render::light_intensity_unit intensity_unit{render::light_intensity_unit::lumen};
    render::texture_handle cookie_texture{};
    render::shadow_settings shadow{.enabled = false};
    /** Radius of the physical emitter in metres. Zero preserves punctual behavior. */
    float source_radius{0.0f};
    /** Optional emitter length in metres for elongated source semantics. */
    float source_length{0.0f};
    /** Optional authored IES photometric profile. Point cookies remain explicitly unsupported. */
    assets::asset_reference ies_profile{.expected_type = assets::asset_types::photometric_profile};
    /** Transient renderer-generation handle, never serialized. */
    render::texture_handle ies_texture{};
};

/**
 * @brief Cone light. Direction is the owning transform's local -Z axis.
 */
struct spot_light_component
{
    math::vector3f color = math::vector3f::one;
    float intensity{1000.0f};
    float range{10.0f};
    float inner_angle{0.35f};
    float outer_angle{0.75f};
    bool casts_shadows{false};
    bool enabled{true};
    bool use_color_temperature{};
    float temperature_kelvin{6500.0f};
    render::light_intensity_unit intensity_unit{render::light_intensity_unit::lumen};
    render::texture_handle cookie_texture{};
    render::shadow_settings shadow{.enabled = false};
    /** Radius of the physical emitter in metres. Zero preserves punctual behavior. */
    float source_radius{0.0f};
    /** Optional emitter length in metres for elongated source semantics. */
    float source_length{0.0f};
    /** Optional authored 2D cookie texture projected through the spotlight cone. */
    assets::asset_reference cookie_asset{.expected_type = assets::asset_types::texture_2d};
    /** Optional authored IES photometric profile. */
    assets::asset_reference ies_profile{.expected_type = assets::asset_types::photometric_profile};
    /** Transient renderer-generation handle, never serialized. */
    render::texture_handle ies_texture{};
};

/**
 * @brief Rectangle/disk emitter. Direction is local -Z and tangent is local +X.
 */
struct area_light_component
{
    math::vector3f color = math::vector3f::one;
    float intensity{1000.0f};
    float width{1.0f};
    float height{1.0f};
    render::area_light_shape shape{render::area_light_shape::rectangle};
    bool two_sided{};
    bool casts_shadows{};
    bool enabled{true};
    bool use_color_temperature{};
    float temperature_kelvin{6500.0f};
    render::light_intensity_unit intensity_unit{render::light_intensity_unit::lumen};
    render::shadow_settings shadow{.enabled = false};
};

/** @brief Shape used to blend a local reflection probe. */
enum class reflection_probe_shape : std::uint8_t
{
    sphere,
    box
};

/** @brief When a local reflection probe refreshes its captured radiance. */
enum class probe_update_policy : std::uint8_t
{
    authored,
    on_load,
    on_demand,
    realtime
};

/** @brief Local specular environment capture and influence. */
struct reflection_probe_component
{
    float radius{5.0f};
    float intensity{1.0f};
    bool enabled{true};
    reflection_probe_shape shape{reflection_probe_shape::sphere};
    math::vector3f box_extents{5.0f};
    float blend_distance{1.0f};
    std::int32_t priority{};
    render::texture_handle cubemap{};
    std::uint32_t resolution{128};
    probe_update_policy update_policy{probe_update_policy::authored};
};

/** @brief Local spherical-harmonic diffuse lighting sample. */
struct irradiance_probe_component
{
    float radius{5.0f};
    float intensity{1.0f};
    bool enabled{true};
    float visibility{1.0f};
    std::int32_t priority{};
    std::array<math::vector3f, 9> spherical_harmonics{};
};

/** @brief Authored instance of one baked irradiance probe-volume asset. */
struct irradiance_probe_volume_component
{
    assets::asset_reference asset{.expected_type = assets::asset_types::irradiance_probe_volume};
    /** Last resolved asset generation. Runtime-only. */
    std::uint64_t asset_generation{};
    /** Loaded backend-neutral probe data. Runtime-only; not serialized. */
    std::shared_ptr<const render::irradiance_probe_volume_descriptor> runtime_volume;
    /** Authoring half-extents in local metres used when baking a new/rebaked volume. */
    math::vector3f bake_extents{5.0f, 3.0f, 5.0f};
    /** Target probe spacing in local metres; dimensions are derived deterministically. */
    float probe_spacing{2.0f};
    /** Equal-priority overlap blend distance stored into the baked asset. */
    float blend_distance{1.0f};
    /** Deterministic spherical samples per probe. */
    std::uint32_t bake_samples{128u};
    float intensity{1.0f};
    std::int32_t priority_bias{};
    bool enabled{true};
};

/** @brief Authored lightmap assigned to one renderable entity. */
struct baked_lighting_component
{
    render::texture_handle lightmap{};
    render::texture_handle directional_lightmap{};
    std::uint32_t uv_channel{1};
    math::vector4f scale_offset{1.0f, 1.0f, 0.0f, 0.0f};
    float intensity{1.0f};
    bool enabled{true};
};

/** @brief Scene-wide dynamic indirect-lighting and reflection policy. */
struct indirect_lighting_component
{
    render::indirect_lighting_method method{render::indirect_lighting_method::auto_select};
    bool enabled{true};
    float diffuse_intensity{1.0f};
    float reflection_intensity{1.0f};
    float emissive_contribution{1.0f};
    float maximum_trace_distance{100.0f};
    float surface_cache_detail{1.0f};
    bool allow_hardware_ray_tracing{true};
};

/**
 * @brief Source used to draw the background sky.
 */
enum class sky_source : std::uint8_t
{
    physical_atmosphere,
    hdri,
    solid_color
};

/**
 * @brief Source used for diffuse and specular environment lighting.
 */
enum class environment_lighting_source : std::uint8_t
{
    follow_sky,
    hdri,
    constant_color
};

/**
 * @brief Scene-wide world environment selection and visibility policy.
 */
struct world_environment_component
{
    bool enabled{true};
    bool sky_visible{true};
    bool affect_lighting{true};
    sky_source source{sky_source::physical_atmosphere};
    math::vector3f solid_color{0.08f, 0.13f, 0.22f};
    render::texture_handle hdri_texture{};
    float hdri_rotation_degrees{};
    float radiance_intensity{1.0f};
};

/**
 * @brief Procedural outdoor sky atmosphere settings.
 */
struct sky_atmosphere_component
{
    bool enabled{true};
    float planet_radius{6360.0f};
    float atmosphere_radius{6420.0f};
    float rayleigh_strength{1.0f};
    float mie_strength{0.35f};
    float ozone_strength{0.15f};
    math::vector3f tint{0.56f, 0.72f, 1.0f};
    math::vector3f ground_albedo{0.18f, 0.18f, 0.18f};
    float mie_anisotropy{0.8f};
    float rayleigh_scale_height{8.0f};
    float mie_scale_height{1.2f};
    float multi_scattering_factor{1.0f};
    float exposure{1.0f};
    float sun_disk_size{0.025f};
    float sun_disk_intensity{1.4f};
};

enum class sun_position_mode : std::uint8_t
{
    manual_light,
    geographic
};

enum class celestial_time_mode : std::uint8_t
{
    fixed,
    simulated,
    system_clock
};

/**
 * @brief Geographic clock and celestial appearance for an outdoor sky.
 */
struct celestial_sky_component
{
    bool enabled{true};
    sun_position_mode sun_mode{sun_position_mode::manual_light};
    celestial_time_mode time_mode{celestial_time_mode::fixed};
    ecs::entity sun_light{};
    float latitude_degrees{46.8f};
    float longitude_degrees{8.2f};
    float north_offset_degrees{};
    std::int32_t year{2026};
    std::int32_t month{7};
    std::int32_t day{14};
    float local_time_hours{10.5f};
    float utc_offset_hours{2.0f};
    bool playing{};
    bool loop_day{true};
    float time_scale{60.0f};
    float animation_time_seconds{};
    bool automatic_sun_light{true};
    float sun_intensity_multiplier{1.0f};
    float sun_temperature_multiplier{1.0f};
    bool moon_enabled{true};
    bool automatic_moon_phase{true};
    float moon_phase{0.65f};
    float moon_intensity{0.22f};
    float moon_angular_radius_degrees{0.2725f};
    bool stars_enabled{true};
    float star_density{0.42f};
    float star_intensity{0.75f};
    float star_twinkle{0.08f};
};

/**
 * @brief One artist-authored cloud deck.
 */
struct cloud_layer_settings
{
    bool enabled{true};
    float coverage{0.28f};
    float density{0.58f};
    float altitude{1800.0f};
    float thickness{450.0f};
    float scale{0.00045f};
    float detail{0.55f};
    float softness{0.18f};
    math::vector2f wind_direction{0.8f, 0.35f};
    float wind_speed{8.0f};
    float lighting_strength{1.0f};
    float silver_lining{0.35f};
};

/**
 * @brief Scalable lower and upper procedural cloud decks.
 */
struct cloud_layers_component
{
    bool enabled{true};
    bool cast_shadows{true};
    cloud_layer_settings cumulus{};
    cloud_layer_settings cirrus{.coverage = 0.12f,
                                .density = 0.28f,
                                .altitude = 6200.0f,
                                .thickness = 180.0f,
                                .scale = 0.00018f,
                                .detail = 0.72f,
                                .softness = 0.32f,
                                .wind_direction = {-0.4f, 0.9f},
                                .wind_speed = 18.0f,
                                .lighting_strength = 0.75f,
                                .silver_lining = 0.12f};
};

/**
 * @brief Ambient environment lighting source independent of sky visibility.
 */
struct environment_lighting_component
{
    bool enabled{true};
    environment_lighting_source source{environment_lighting_source::follow_sky};
    render::environment_handle environment{};
    render::texture_handle hdri_texture{};
    math::vector3f constant_color{0.18f, 0.23f, 0.29f};
    float diffuse_intensity{1.0f};
    float specular_intensity{1.0f};
};

/**
 * @brief Distance and altitude based fog settings.
 */
struct height_fog_component
{
    bool enabled{true};
    math::vector3f color{0.58f, 0.67f, 0.76f};
    float density{0.035f};
    float height_falloff{0.12f};
    float start_distance{8.0f};
    float max_opacity{0.55f};
    float sun_scattering_strength{0.25f};
};

/**
 * @brief Generated terrain surface settings for the editor/world foundation.
 */
struct terrain_component
{
    /** Authored unified terrain definition. Empty references identify legacy inline terrain. */
    assets::asset_reference asset;
    /** Last loaded terrain-asset generation. Runtime-only compatibility state. */
    std::uint64_t asset_generation{};
    /** Authoring revision of the last loaded terrain asset. Runtime-only compatibility state. */
    std::uint64_t asset_authoring_revision{};
    bool enabled{true};
    float size{32.0f};
    std::uint32_t subdivisions{256};
    std::uint32_t chunk_quads{128};
    std::uint32_t patch_quads{32};
    std::uint32_t maximum_hierarchy_depth{};
    float geometric_error_multiplier{1.0f};
    float height_scale{1.45f};
    math::vector3f base_color = math::vector3f::one;
    render::material_handle material{};
    bool receive_shadows{true};
    bool cast_shadows{true};
    float shadow_lod_bias{};
    float maximum_shadow_distance{};
    std::vector<float> heights;
    std::vector<std::array<std::uint8_t, 4>> layer_weights;
    std::uint64_t content_revision{};
};

/** @brief One authored point in a finite Water Body shape contract. */
struct water_shape_point
{
    math::vector3f position{};
    float width{6.0f};
    float depth{2.0f};
    float flow_speed{};
};

/**
 * @brief Persisted finite Water Body shape. Lake boundaries are closed; River paths are open.
 *
 * This is an authoring contract only. Terrain carving, shoreline generation, and production
 * Lake/River surface geometry consume it in later Water/Terrain milestones.
 */
struct water_shape_contract
{
    bool closed{};
    std::vector<water_shape_point> points;
};

enum class water_preset_override : std::uint32_t
{
    wind_speed = 1u << 0u,
    wind_direction = 1u << 1u,
    fetch_length = 1u << 2u,
    wave_amplitude = 1u << 3u,
    choppiness = 1u << 4u,
    foam_enabled = 1u << 5u,
    foam_threshold = 1u << 6u,
    foam_decay = 1u << 7u,
    absorption = 1u << 8u,
    scattering = 1u << 9u,
    roughness = 1u << 10u,
    refraction_strength = 1u << 11u,
    quality = 1u << 12u
};

inline constexpr std::uint32_t water_preset_override_mask(water_preset_override value) noexcept
{
    return static_cast<std::uint32_t>(value);
}

inline constexpr std::uint32_t water_preset_override_all = (1u << 13u) - 1u;

/** @brief Persistent first-class Water authoring intent. Runtime/GPU state lives in the Water systems. */
struct water_component
{
    water::water_body_type type{water::water_body_type::ocean};
    assets::asset_reference preset{.expected_type = assets::asset_types::water_preset};
    assets::asset_reference material{.expected_type = assets::asset_types::material};
    water::water_runtime_settings settings;
    std::uint32_t preset_overrides{};
    water_shape_contract shape;
    float water_level{};
    bool enabled{true};
    bool follow_camera{true};
    float visible_distance{20000.0f};
    bool shoreline_enabled{true};
    float shoreline_foam_width{2.0f};
    float shallow_wave_damping_distance{20.0f};
    float runup_distance{1.5f};
    bool underwater_enabled{true};
    bool caustics_enabled{true};
    bool queries_enabled{true};
    bool buoyancy_enabled{true};
    std::int32_t priority{};
};

/**
 * @brief Simple generated vegetation patch settings.
 */
struct vegetation_component
{
    bool enabled{true};
    std::uint32_t density{96};
    float patch_size{8.0f};
    math::vector3f color{0.22f, 0.46f, 0.18f};
    float wind_strength{0.25f};
    float wind_speed{0.8f};
    bool cast_shadows{true};
    float shadow_lod_bias{1.0f};
    float maximum_shadow_distance{120.0f};
};

/**
 * @brief Decal projection scaffold for editor-authored surface detail.
 */
struct decal_component
{
    bool enabled{true};
    geometric::box3f local_bounds{geometric::point3f{-0.5f, -0.5f, -0.5f}, geometric::point3f{0.5f, 0.5f, 0.5f}};
    math::vector4f color{1.0f, 1.0f, 1.0f, 0.75f};
    render::texture_handle texture{};
    float opacity{0.75f};
};

/** Authored simplified static collision; geometry is loaded from a cooked asset. */
struct static_collider_component
{
    assets::asset_reference shape{.expected_type = assets::asset_types::collision};
    bool enabled{true};
};

/** Upright capsule with feet at the entity origin. Runtime handles are not serialized. */
struct character_controller_component
{
    float height{1.8f};
    float radius{0.3f};
    float max_slope_degrees{45.0f};
    float step_height{0.3f};
    float ground_snap_distance{0.3f};
    float jump_speed{5.0f};
    bool enabled{true};
};

} // namespace arc::scene

#include <arc/scene/generated_component_metadata.h>
