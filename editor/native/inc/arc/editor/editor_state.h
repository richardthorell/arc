#pragma once

#include <arc/render/render.h>
#include <arc/scene/scene.h>
#include <arc/jobs/jobs.h>
#include <arc/assets/assets.h>
#include <arc/persistence/persistence.h>
#include <arc/editor/material_library.h>

#include <array>
#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace arc::editor
{

struct editor_asset_state
{
    std::filesystem::path root;
    std::vector<std::filesystem::path> builtin_roots;
    std::filesystem::path default_mesh_path;
    std::filesystem::path default_vertex_shader_path;
    std::filesystem::path default_fragment_shader_path;
    render::mesh_data default_mesh;
    std::vector<render::texture_data> default_textures;
    std::vector<render::material_import> default_materials;
    std::string default_mesh_message;
    bool default_mesh_loaded{};
};

editor_asset_state load_default_editor_assets(const std::filesystem::path& asset_root);

struct editor_scene_state
{
    ecs::world scene;
    render::mesh_handle default_mesh;
    render::material_handle default_material;
    render::material_handle primitive_material;
    render::material_handle floor_material;
    render::material_handle error_material;
    assets::asset_reference primitive_material_asset;
    assets::asset_reference floor_material_asset;
    std::string floor_material_error;
    render::material_handle terrain_material;
    render::material_descriptor terrain_material_descriptor;
    std::array<std::filesystem::path, 4> terrain_layer_paths{};
    render::material_handle water_material;
    render::material_handle vegetation_material;
    render::environment_handle environment_lighting_resource;
    std::filesystem::path world_environment_hdri_path;
    std::vector<render::texture_handle> default_textures;
    ecs::entity camera_entity;
    ecs::entity game_camera_entity;
    ecs::entity sun_entity;
    ecs::entity world_environment_entity;
    ecs::entity mesh_entity;
    ecs::entity terrain_entity;
    ecs::entity water_entity;
    ecs::entity vegetation_entity;
    ecs::entity selected_entity;
    std::vector<ecs::entity> primitive_entities;
    std::vector<ecs::entity> imported_scene_entities;
    struct imported_skeleton_binding
    {
        ecs::entity_guid entity;
        render::skeleton_asset skeleton;
    };
    std::vector<imported_skeleton_binding> imported_skeletons;
    std::vector<ecs::entity> world_feature_entities;
    struct asset_binding
    {
        ecs::entity_guid entity;
        std::string source_kind;
        assets::asset_reference source;
        std::string subresource;
        assets::asset_reference material;
        std::string material_error;
    };
    ecs::entity_guid scene_guid{};
    std::string scene_name{"Untitled"};
    std::filesystem::path active_scene_path;
    std::vector<asset_binding> asset_bindings;
    /** Explicit document-level references. Entity-owned bindings are regenerated from current components. */
    std::vector<persistence::dependency_manifest_entry> document_dependencies;
    std::vector<std::pair<ecs::entity_guid, std::string>> unknown_component_records;
    struct preserved_component_record
    {
        ecs::entity_guid entity;
        std::string component_name;
        std::string json;
    };
    // Original known-component objects are retained so future fields survive
    // editing, history, duplication, prefab operations, and resaving.
    std::vector<preserved_component_record> preserved_component_records;
    /** Active authoring asset registry. Non-owning; lifetime is managed by the host project state. */
    assets::asset_manager* asset_registry{};
    /** Active project root used to resolve project-relative authored asset references. */
    std::filesystem::path project_root;
    /** Writable project asset roots used to resolve content-root-relative authored asset references. */
    std::vector<std::filesystem::path> project_asset_roots;
    /** Built-in asset roots retained so world-feature helpers can resolve authored engine assets. */
    std::vector<std::filesystem::path> builtin_asset_roots;
    /** Per-Water authored material bases used to preserve compiled pass programs across appearance updates. */
    std::vector<std::pair<render::material_handle, render::material_descriptor>> water_material_bases;
    editor_material_library material_library;
    material_editor_state material_editor;
    scene::render_scene_result last_render;
    scene::terrain_render_proxy_cache terrain_render_proxies;
    std::uint32_t primitive_serial{};
    bool mesh_uploaded{};
    bool focus_imported_scene_requested{};
    bool recovered_document{};
};

render::material_handle create_default_primitive_material(editor_scene_state& scene, render::renderer& renderer,
                                                          const editor_asset_state& assets);

render::material_handle create_default_floor_material(editor_scene_state& scene, render::renderer& renderer,
                                                      const editor_asset_state& assets);

void ensure_scene_authoring_metadata(editor_scene_state& scene);
ecs::entity find_entity_by_guid(const editor_scene_state& scene, ecs::entity_guid guid) noexcept;
ecs::entity_guid entity_guid_of(const editor_scene_state& scene, ecs::entity entity) noexcept;
editor_scene_state::asset_binding* find_asset_binding(editor_scene_state& scene, ecs::entity_guid guid) noexcept;
const editor_scene_state::asset_binding* find_asset_binding(const editor_scene_state& scene,
                                                            ecs::entity_guid guid) noexcept;
const render::skeleton_asset* find_imported_skeleton(const editor_scene_state& scene, ecs::entity entity) noexcept;

enum class editor_scene_open_mode : std::uint8_t
{
    replace,
    append
};

struct editor_scene_open_result
{
    bool succeeded{};
    std::size_t entity_count{};
    std::string message;
};

enum class editor_scene_import_status : std::uint8_t
{
    idle,
    running,
    succeeded,
    failed,
    cancelled
};

struct editor_scene_import_shared_state
{
    mutable std::mutex mutex;
    float progress{};
    render::scene_import_stage stage{render::scene_import_stage::loading};
    std::string message;
    std::vector<std::string> diagnostics;
    std::atomic_bool cancel_requested{};
};

struct editor_scene_import_state
{
    editor_scene_import_status status{editor_scene_import_status::idle};
    editor_scene_open_mode mode{editor_scene_open_mode::replace};
    std::filesystem::path source_path;
    std::shared_ptr<editor_scene_import_shared_state> shared;
    jobs::cancellation_source cancellation;
    jobs::job_future<render::scene_import_result> task;
    render::scene_import_result result;
    bool modal_open{};
    bool result_ready{};
};

enum class editor_primitive_type : std::uint8_t
{
    plane,
    cube,
    sphere,
    cylinder,
    cone,
    capsule
};

struct editor_project_state
{
    std::string name;
    std::filesystem::path root;
};

struct editor_build_state
{
    std::string configuration;
    std::string platform;
    bool background_job_running{};
    float background_job_progress{};
};

struct editor_source_control_state
{
    std::string branch;
    bool has_changes{};
    bool available{};
};

struct editor_metrics_state
{
    float fps{};
    float frame_ms{};
    std::size_t draw_calls{};
    bool gpu_time_available{};
    float gpu_ms{};
};

const char* selected_entity_name(const editor_scene_state& scene, const char* fallback = "None");

const char* primitive_type_name(editor_primitive_type type) noexcept;

ecs::entity add_primitive_to_scene(editor_scene_state& scene, render::renderer& renderer, editor_primitive_type type);

ecs::entity add_default_floor_to_scene(editor_scene_state& scene, render::renderer& renderer);

ecs::entity add_world_environment_to_scene(editor_scene_state& scene);

ecs::entity add_terrain_to_scene(editor_scene_state& scene, render::renderer& renderer,
                                 render::material_handle material = {});

render::material_handle create_default_terrain_material(editor_scene_state& scene, render::renderer& renderer,
                                                        const std::filesystem::path& asset_root);

bool synchronize_terrain_render_resource(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity,
                                         const scene::terrain_dirty_region* dirty_region = nullptr);

bool synchronize_water_render_material(editor_scene_state& scene, render::renderer& renderer, ecs::entity entity);

ecs::entity add_water_to_scene(editor_scene_state& scene, render::renderer& renderer,
                               water::water_body_type type = water::water_body_type::ocean);

ecs::entity add_grass_patch_to_scene(editor_scene_state& scene, render::renderer& renderer);

ecs::entity add_decal_to_scene(editor_scene_state& scene);

editor_scene_open_result open_scene_asset_in_editor(editor_scene_state& scene, render::renderer& renderer,
                                                    const std::filesystem::path& asset_root,
                                                    const std::filesystem::path& path, editor_scene_open_mode mode);

editor_scene_open_result apply_scene_import_result_to_editor(editor_scene_state& scene, render::renderer& renderer,
                                                             const std::filesystem::path& source_path,
                                                             render::scene_import_result imported,
                                                             editor_scene_open_mode mode);

/** Release editor-only imported scene entities and skin palettes. */
void clear_imported_scene_content(editor_scene_state& scene, render::renderer& renderer);

bool start_scene_import(editor_scene_import_state& state, jobs::job_system& jobs,
                        const std::filesystem::path& asset_root, const std::filesystem::path& path,
                        editor_scene_open_mode mode);

bool poll_scene_import(editor_scene_import_state& state);

void reset_scene_import(editor_scene_import_state& state);

const char* scene_import_stage_label(render::scene_import_stage stage) noexcept;

} // namespace arc::editor
