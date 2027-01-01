#pragma once

#include <arc/framework/module.h>
#include <arc/render/events.h>
#include <arc/render/gpu_scene.h>
#include <arc/render/handles.h>
#include <arc/render/lighting.h>
#include <arc/render/material.h>
#include <arc/render/mesh.h>
#include <arc/render/render_backend.h>
#include <arc/render/render_graph.h>
#include <arc/render/renderer_profile.h>
#include <arc/render/virtual_mesh.h>
#include <arc/render/virtual_geometry.h>
#include <arc/render/texture_streaming.h>

#include <chrono>
#include <optional>
#include <memory>
#include <string>
#include <unordered_map>

namespace arc::render
{

/**
 * @brief Runtime renderer configuration.
 */
struct renderer_config
{
    render_backend_type preferred_backend{render_backend_type::vulkan};
    bool enable_validation{};
    render_quality_tier quality{render_quality_tier::auto_select};
    render_path path{render_path::auto_select};
    anti_aliasing_method anti_aliasing{anti_aliasing_method::auto_select};
    temporal_settings temporal{};
    std::uint32_t adapter_index{resource_handle::invalid_index};
    /** Zero selects the target defined by the resolved quality profile. */
    float target_frame_time_ms{};
    bool enable_dynamic_resolution{true};
    bool force_disable_optional_features{};
    bool force_cpu_submission{};
    bool force_disable_gpu_driven{};
    bool force_disable_async_compute{};
    bool force_disable_temporal{};
    bool force_disable_dynamic_gi{};
    bool force_disable_hardware_ray_tracing{};
    bool force_disable_texture_streaming{};
    bool force_disable_virtual_textures{};
    /** Select one raster implementation for validation; auto prefers mesh, indexed hardware, then compute. */
    virtual_geometry_raster_override virtual_geometry_raster{virtual_geometry_raster_override::auto_select};
    /** Zero selects the quality- and adapter-resolved budget. */
    std::uint64_t texture_gpu_budget_bytes{};
    /** Zero selects min(256 MiB, GPU budget / 4). */
    std::uint64_t texture_cpu_cache_budget_bytes{};
    /** Zero selects the resolved quality-tier frame upload cap. */
    std::uint64_t texture_upload_budget_per_frame{};
    /** Optional target/device and project policy loaded from Config/Renderer.json. */
    renderer_profile_document profiles;
    /** Final explicit runtime/editor layer. */
    renderer_profile_overrides profile_overrides;
    /** Optional explicit profile identity; capability predicates are still enforced. */
    std::string requested_profile_id;
};

/** @brief Raw adapter support available to future hardware virtual-geometry raster paths. */
struct virtual_geometry_hardware_support
{
    bool indexed_indirect{};
    bool mesh_shader{};
};

/**
 * @brief Resolve hardware raster support exclusively from backend-neutral adapter facts.
 *
 * This does not enable either path. Executable renderer paths remain represented
 * by render_feature_set and are introduced by the owning raster milestone.
 */
[[nodiscard]] virtual_geometry_hardware_support
query_virtual_geometry_hardware_support(const render_capabilities& capabilities) noexcept;

/**
 * @brief Resolve project rendering policy against immutable adapter support.
 */
[[nodiscard]] resolved_render_config resolve_render_config(const renderer_config& config,
                                                           const render_capabilities& capabilities,
                                                           const framework::platform_capabilities& platform = {});

/** @brief Resolve one requested AA mode against the active path, scale, and executable backend features. */
[[nodiscard]] anti_aliasing_method resolve_anti_aliasing(anti_aliasing_method requested, render_path path,
                                                         float render_scale,
                                                         const render_capabilities& capabilities) noexcept;

/**
 * @brief Per-frame quality controls emitted by the frame-budget controller.
 */
struct frame_budget_settings
{
    float render_scale{1.0f};
    float geometry_error_threshold{1.0f};
    float shadow_resolution_scale{1.0f};
    float volumetric_resolution_scale{1.0f};
    std::uint32_t gi_trace_budget{1};
    std::uint32_t reflection_ray_budget{1};
    float lighting_trace_scale{0.5f};
    std::uint32_t surface_cache_update_budget{128};
    std::uint32_t radiance_probe_update_budget{32};
};

/** @brief Quality control most recently adjusted to meet the frame target. */
enum class frame_budget_change : std::uint8_t
{
    none,
    render_scale,
    geometry_error,
    shadow_resolution,
    gi_traces,
    reflection_rays,
    lighting_trace_resolution,
    surface_cache_updates,
    radiance_probe_updates,
    volumetric_resolution
};

/**
 * @brief Smoothed frame-time controller shared by all scalable render systems.
 */
class frame_budget_controller
{
public:
    void reset(const render_quality_profile& profile, float target_frame_time_ms) noexcept;
    const frame_budget_settings& update(float gpu_frame_time_ms) noexcept;
    [[nodiscard]] const frame_budget_settings& settings() const noexcept;
    [[nodiscard]] frame_budget_change last_change() const noexcept;
    [[nodiscard]] float smoothed_frame_time_ms() const noexcept;

private:
    float target_frame_time_ms_{default_target_frame_time_ms};
    float minimum_scale_{low_render_quality_profile.minimum_render_scale};
    float maximum_scale_{1.0f};
    float minimum_geometry_error_{0.5f};
    float maximum_geometry_error_{4.0f};
    float minimum_shadow_scale_{0.5f};
    float maximum_shadow_scale_{1.0f};
    float minimum_volumetric_scale_{0.5f};
    float maximum_volumetric_scale_{1.0f};
    std::uint32_t maximum_gi_trace_budget_{1};
    std::uint32_t maximum_reflection_ray_budget_{1};
    float maximum_lighting_trace_scale_{0.5f};
    std::uint32_t maximum_surface_cache_update_budget_{128};
    std::uint32_t maximum_radiance_probe_update_budget_{32};
    frame_budget_settings settings_{};
    frame_budget_change last_change_{frame_budget_change::none};
    float smoothed_frame_time_ms_{default_target_frame_time_ms};
    std::uint32_t over_budget_frames_{};
    std::uint32_t under_budget_frames_{};
};

/**
 * @brief Backend-neutral renderer facade.
 */
class renderer
{
public:
    explicit renderer(renderer_config config = {});

    /**
     * @brief Attach a backend implementation.
     */
    void set_backend(std::unique_ptr<render_backend> backend);

    /**
     * @brief Return the active backend, if any.
     */
    [[nodiscard]] render_backend* backend() noexcept;
    [[nodiscard]] const render_backend* backend() const noexcept;

    /**
     * @brief Return the immutable renderer configuration.
     */
    [[nodiscard]] const renderer_config& config() const noexcept;

    /** @brief Update backend-neutral platform facts used for device-profile selection. */
    void set_platform_capabilities(framework::platform_capabilities capabilities);

    /** @brief Replace project renderer policy and re-resolve the active backend atomically. */
    void set_profile_document(renderer_profile_document profiles);

    /**
     * @brief Return the concrete path and feature set selected for the backend.
     */
    [[nodiscard]] const resolved_render_config& resolved_config() const noexcept;

    /** @return Renderer-owned stable GPU resource tables and shared geometry heaps. */
    [[nodiscard]] gpu_resource_tables& gpu_resources() noexcept;
    /** @return Read-only renderer-owned stable GPU resource tables and shared geometry heaps. */
    [[nodiscard]] const gpu_resource_tables& gpu_resources() const noexcept;

    /**
     * @brief Resolve a per-view anti-aliasing request against the active backend.
     * @param requested
     * Requested view policy.
     * @return Executable method after capability fallback.
     */
    [[nodiscard]] anti_aliasing_method resolve_view_anti_aliasing(anti_aliasing_method requested) const noexcept;

    /**
     * @brief Return the queue used by producers to submit render events.
     */
    [[nodiscard]] render_frame_queue& frame_queue() noexcept;

    /**
     * @brief Create a renderer-owned mesh resource and enqueue its upload.
     */
    [[nodiscard]] mesh_handle create_mesh(mesh_data mesh);

    /** @brief Replace mesh vertices while retaining its handle and topology. */
    bool update_mesh_vertices(mesh_handle handle, std::vector<mesh_vertex> vertices);

    /** @brief Retire a mesh handle and enqueue backend cleanup. */
    bool destroy_mesh(mesh_handle handle);

    /** @brief Create a renderer-owned current/previous joint palette. */
    [[nodiscard]] buffer_handle create_skin_palette(skin_palette_data palette);

    /** @brief Replace joint transforms while retaining a stable palette handle. */
    bool update_skin_palette(buffer_handle handle, skin_palette_data palette);

    /** @brief Retire a skin palette and its stable GPU table entry. */
    bool destroy_skin_palette(buffer_handle handle);

    /** @brief Return whether a skin-palette handle is live. */
    [[nodiscard]] bool skin_palette_alive(buffer_handle handle) const noexcept;

    /** @brief Return retained joint transforms for tooling and CPU fallback. */
    [[nodiscard]] const skin_palette_data* skin_palette_data_for(buffer_handle handle) const noexcept;

    /**
     * @brief Create a renderer-owned virtual mesh resource and enqueue its upload.
     */
    [[nodiscard]] virtual_mesh_handle create_virtual_mesh(virtual_mesh_data mesh);

    /** @brief Replace virtual-geometry metadata and pages while retaining its handle. */
    bool update_virtual_mesh(virtual_mesh_handle handle, virtual_mesh_data mesh);

    /** @brief Retire a virtual-geometry resource and all of its streamed pages. */
    bool destroy_virtual_mesh(virtual_mesh_handle handle);

    /** @brief Realize conventional LODs and virtual pages from one cooked geometry artifact. */
    [[nodiscard]] geometry_resource_handle create_geometry_resource(virtual_mesh_data geometry,
                                                                    std::uint32_t asset_generation = 1);

    /** @brief Retire every renderer resource owned by a unified geometry binding. */
    bool destroy_geometry_resource(const geometry_resource_handle& geometry);

    /**
     * @brief Create a renderer-owned texture resource and enqueue its upload.
     */
    [[nodiscard]] texture_handle create_texture(texture_data texture);

    /**
     * @brief Replace an existing renderer texture without changing its handle.
     */
    bool update_texture(texture_handle handle, texture_data texture);

    /**
     * @brief Create a streamable 2D, cube, or 3D texture from a validated artifact index.
     *
     * Cube mips are published as complete six-face units and 3D mips as complete
     * volumes. Virtual-tile streaming remains limited to ordinary 2D textures.
     */
    [[nodiscard]] texture_handle create_streamed_texture(streamed_texture_descriptor descriptor);

    /** @brief Replace a streamable texture generation while retaining its handle. */
    bool update_streamed_texture(texture_handle handle, streamed_texture_descriptor descriptor);

    /** @brief Retire a resident or streamed texture and reject its outstanding work. */
    bool destroy_texture(texture_handle handle);

    [[nodiscard]] texture_residency_manager& texture_residency() noexcept;
    [[nodiscard]] const texture_residency_manager& texture_residency() const noexcept;
    void submit_texture_feedback(const texture_feedback_readback& feedback);
    [[nodiscard]] std::vector<texture_stream_load>
    take_texture_stream_loads(std::uint32_t maximum_requests = std::numeric_limits<std::uint32_t>::max());
    [[nodiscard]] bool publish_texture_subresource(texture_stream_upload upload);
    void fail_texture_subresource(const texture_stream_load& load);
    void report_texture_streaming_io(texture_streaming_io_snapshot snapshot) noexcept;

    /**
     * @brief Create a renderer-owned material resource and enqueue its upload.
     */
    [[nodiscard]] material_handle create_material(material_descriptor material);
    /** Retire a material and its GPU program resources after in-flight frames. */
    bool destroy_material(material_handle handle);

    /**
     * @brief Replace an existing renderer material description without changing its handle.
     */
    bool update_material(material_handle handle, material_descriptor material);

    /**
     * @brief Create a renderer-owned environment resource.
     */
    [[nodiscard]] environment_handle create_environment(environment_descriptor environment);

    /** @brief Replace an existing environment without changing its handle. */
    bool update_environment(environment_handle handle, environment_descriptor environment);

    /** @brief Retire an environment handle and enqueue backend cleanup. */
    bool destroy_environment(environment_handle handle);

    /**
     * @brief Return whether a mesh handle still references a live renderer mesh.
     */
    [[nodiscard]] bool mesh_alive(mesh_handle handle) const;

    /**
     * @brief Return retained CPU mesh data for tooling and backend-neutral queries.
     */
    [[nodiscard]] const mesh_data* mesh_data_for(mesh_handle handle) const;

    /** @brief Return the lighting representation generated for a static mesh. */
    [[nodiscard]] lighting_geometry_handle lighting_geometry_for(mesh_handle handle) const noexcept;

    /** @brief Return retained cards and SDF metadata for a lighting geometry handle. */
    [[nodiscard]] const lighting_geometry_descriptor*
    lighting_geometry_data_for(lighting_geometry_handle handle) const noexcept;

    /**
     * @brief Return whether a virtual mesh handle still references a live renderer virtual mesh.
     */
    [[nodiscard]] bool virtual_mesh_alive(virtual_mesh_handle handle) const;

    /**
     * @brief Return CPU-side virtual mesh metadata needed for cluster extraction.
     */
    [[nodiscard]] const virtual_mesh_data* virtual_mesh_data_for(virtual_mesh_handle handle) const;

    /** @brief Current content generation used to reject stale asynchronous page completions. */
    [[nodiscard]] std::uint32_t virtual_mesh_content_generation(virtual_mesh_handle handle) const noexcept;

    /** @return Renderer-owned virtual-geometry residency authority. */
    [[nodiscard]] virtual_geometry_residency_manager& virtual_geometry_residency() noexcept;
    /** @return Read-only renderer-owned virtual-geometry residency authority. */
    [[nodiscard]] const virtual_geometry_residency_manager& virtual_geometry_residency() const noexcept;

    /** @brief Validate feedback copied from a completed GPU traversal frame. */
    void submit_virtual_geometry_feedback(const virtual_geometry_feedback_readback& feedback);

    /** @brief Take prioritized range requests for the asset/IO streaming service. */
    [[nodiscard]] std::vector<virtual_geometry_page_load> take_virtual_geometry_page_loads();

    /** @brief Publish a decoded page after asynchronous range IO and worker decompression. */
    [[nodiscard]] bool publish_virtual_geometry_page(virtual_geometry_page_upload upload);

    /** @brief Mark an asynchronous page load as failed without invalidating resident parents. */
    void fail_virtual_geometry_page(virtual_mesh_handle resource, std::uint32_t generation, std::uint32_t page_index);

    /** @return Renderer-owned Lighting Scene authority shared by all views of a world. */
    [[nodiscard]] lighting_scene& indirect_lighting_scene() noexcept;
    /** @return Read-only renderer-owned Lighting Scene authority. */
    [[nodiscard]] const lighting_scene& indirect_lighting_scene() const noexcept;

    /**
     * @brief Return whether a texture handle still references a live renderer texture.
     */
    [[nodiscard]] bool texture_alive(texture_handle handle) const;

    /**
     * @brief Return whether a material handle still references a live renderer material.
     */
    [[nodiscard]] bool material_alive(material_handle handle) const;
    /** @brief Return retained CPU material data for tooling and deterministic baking. */
    [[nodiscard]] const material_descriptor* material_data_for(material_handle handle) const noexcept;

    /**
     * @brief Return whether an environment handle still references a live renderer environment.
     */
    [[nodiscard]] bool environment_alive(environment_handle handle) const;

    /**
     * @brief Resize the backend-owned viewport render target.
     */
    void resize_viewport(std::uint32_t width, std::uint32_t height);

    /**
     * @brief Return the current backend-owned viewport texture.
     */
    [[nodiscard]] render_viewport_texture viewport_texture() const noexcept;

    /**
     * @brief Return the latest backend frame profile, if any.
     */
    [[nodiscard]] render_backend_frame_profile last_frame_profile() const;

    /**
     * @brief Request an async ObjectID readback at viewport pixel coordinates.
     */
    void request_object_pick(std::uint64_t request_id, std::uint32_t x, std::uint32_t y);

    /**
     * @brief Return the latest async ObjectID readback result.
     */
    [[nodiscard]] render_object_pick_result last_object_pick() const;

    void request_frame_capture(const render_frame_capture_request& request);
    [[nodiscard]] render_frame_capture_result last_frame_capture() const;
    /** Drop temporal history and retire scene instances before an ECS world dies. */
    void release_world(std::uint64_t gpu_scene_world_id);

    /**
     * @brief Build and submit one frame.
     */
    [[nodiscard]] render_submit_result render_frame(std::uint64_t frame_index, const render_graph& graph,
                                                    std::optional<float> presentation_delta_seconds = std::nullopt);

private:
    void configure_backend();
    lighting_geometry_handle ensure_lighting_geometry(mesh_handle handle, render_event_buffer& uploads);

    struct temporal_view_state
    {
        math::matrix4f view_projection{math::identity<float, 4>()};
        math::matrix4f projection{math::identity<float, 4>()};
        math::vector3f position{};
        math::vector3f forward{0.0f, 0.0f, -1.0f};
        std::uint64_t world_id{};
        std::uint64_t world_epoch{};
        std::uint32_t width{};
        std::uint32_t height{};
        std::uint32_t render_width{};
        std::uint32_t render_height{};
        bool valid{};
    };

    renderer_config config_{};
    framework::platform_capabilities platform_capabilities_{};
    resolved_render_config resolved_config_{};
    std::unique_ptr<render_backend> backend_;
    render_frame_queue frame_queue_;
    gpu_resource_tables gpu_resources_;
    gpu_scene gpu_scene_;
    virtual_geometry_residency_manager virtual_geometry_residency_;
    texture_residency_manager texture_residency_;
    lighting_scene lighting_scene_;
    handle_pool mesh_handles_;
    handle_pool skin_palette_handles_;
    handle_pool virtual_mesh_handles_;
    handle_pool lighting_geometry_handles_;
    handle_pool texture_handles_;
    handle_pool material_handles_;
    handle_pool environment_handles_;
    std::uint32_t viewport_width_{};
    std::uint32_t viewport_height_{};
    std::uint64_t resource_frame_index_{};
    std::optional<std::chrono::steady_clock::time_point> previous_presentation_time_;
    frame_budget_controller frame_budget_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const virtual_mesh_data>> virtual_mesh_data_;
    std::unordered_map<std::uint64_t, std::uint32_t> virtual_mesh_content_generations_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const mesh_data>> mesh_data_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const material_descriptor>> material_data_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const skin_palette_data>> skin_palette_data_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const streamed_texture_descriptor>> streamed_texture_data_;
    texture_streaming_io_snapshot texture_streaming_io_;
    std::unordered_map<std::uint64_t, lighting_geometry_handle> mesh_lighting_geometry_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const lighting_geometry_descriptor>> lighting_geometry_data_;
    std::unordered_map<std::uint64_t, temporal_view_state> temporal_views_;
};

/**
 * @brief Engine module that owns renderer lifecycle.
 */
class renderer_module final : public framework::module
{
public:
    explicit renderer_module(renderer_config config = {});

    /**
     * @brief Return the renderer service.
     */
    [[nodiscard]] renderer& service() noexcept;

    std::string_view name() const override;
    void on_start(framework::module_context& context) override;
    void on_update(framework::module_context& context, const framework::frame_time& time) override;
    void on_shutdown(framework::module_context& context) override;

private:
    renderer renderer_;
    render_graph graph_;
    bool missing_backend_reported_{};
};

} // namespace arc::render
