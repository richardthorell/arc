#pragma once

#include <arc/math/matrix.h>
#include <arc/math/quaternion.h>
#include <arc/math/vector.h>
#include <arc/render/material.h>
#include <arc/jobs/jobs.h>

#include <cstdint>
#include <atomic>
#include <filesystem>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace arc::render
{

enum class mesh_usage : std::uint8_t
{
    static_gpu,
    dynamic_per_frame
};

/**
 * @brief Static mesh vertex used by the first renderer mesh path.
 */
struct mesh_vertex
{
    float position[3]{};
    float normal[3]{};
    float tangent[4]{1.0f, 0.0f, 0.0f, 1.0f};
    float texcoord[2]{};
    float color[4]{1.0f, 1.0f, 1.0f, 1.0f};
};

/**
 * @brief Four-joint linear-blend skinning input associated with one mesh vertex.
 *
 * Meshes without skinning data leave @ref mesh_data::skin_vertices empty. Keeping
 * the stream separate preserves the conventional vertex ABI and lets static and
 * skinned instances share the same immutable source geometry.
 */
struct mesh_skin_vertex
{
    std::uint32_t joint_indices[4]{};
    float joint_weights[4]{1.0f, 0.0f, 0.0f, 0.0f};
};

static_assert(sizeof(mesh_skin_vertex) == 32);

/** @brief One joint in an imported model skeleton. */
struct skeleton_joint
{
    std::string name;
    /** Parent joint index inside the owning skeleton, or -1 for a root joint. */
    std::int32_t parent{-1};
    /** Local bind-pose transform relative to the parent joint. */
    math::vector3f bind_position{};
    math::quatf bind_rotation{};
    math::vector3f bind_scale = math::vector3f::one;
    /** Transform from skinned mesh space into this joint's bind-pose space. */
    math::matrix4f inverse_bind_matrix{math::identity<float, 4>()};
};

/**
 * @brief Backend-neutral skeleton imported as a model sub-resource.
 *
 * Joint order is stable for the imported skin and is the index space consumed by
 * @ref mesh_skin_vertex. Animation can later evaluate a pose into a renderer skin
 * palette without coupling skeleton authoring data to a graphics backend.
 */
struct skeleton_asset
{
    static constexpr std::uint32_t invalid_joint = std::numeric_limits<std::uint32_t>::max();

    std::string name;
    std::vector<skeleton_joint> joints;
    std::uint32_t root_joint{invalid_joint};

    [[nodiscard]] bool valid() const noexcept
    {
        return !joints.empty() && (root_joint == invalid_joint || root_joint < joints.size());
    }
};

/** @brief Current and previous joint transforms owned by one renderer palette. */
struct skin_palette_data
{
    std::string name;
    std::vector<math::matrix4f> current;
    std::vector<math::matrix4f> previous;
    std::uint64_t content_revision{};

    [[nodiscard]] bool valid() const noexcept
    {
        return !current.empty() && (previous.empty() || previous.size() == current.size());
    }
};

/**
 * @brief CPU-side mesh data ready for GPU upload.
 */
struct mesh_data
{
    std::string name;
    mesh_usage usage{mesh_usage::static_gpu};
    std::vector<mesh_vertex> vertices;
    /** Optional one-to-one skinning stream. */
    std::vector<mesh_skin_vertex> skin_vertices;
    std::vector<std::uint32_t> indices;
    std::size_t material_index{std::numeric_limits<std::size_t>::max()};
    /** Stable source geometry/section identity, independent of instance names. */
    std::string source_id;
    /** Previous instance-based names retained for authored subresource bindings. */
    std::vector<std::string> aliases;
};

/**
 * @brief Apply four-weight linear-blend skinning on the CPU.
 *
 * This is the portable reference implementation and the correctness fallback
 * used when a render backend cannot execute compute skinning. Invalid joint
 * indices and non-positive weights are ignored; usable weights are normalized.
 */
[[nodiscard]] bool skin_mesh_vertices(std::span<const mesh_vertex> source, std::span<const mesh_skin_vertex> skin,
                                      std::span<const math::matrix4f> joints,
                                      std::span<mesh_vertex> destination) noexcept;

/**
 * @brief Texture indices referenced by one imported glTF material.
 */
struct material_texture_indices
{
    static constexpr std::size_t invalid = std::numeric_limits<std::size_t>::max();

    std::size_t base_color{invalid};
    std::size_t metallic_roughness{invalid};
    std::size_t normal{invalid};
    std::size_t occlusion{invalid};
    std::size_t emissive{invalid};
    std::size_t clear_coat{invalid};
    std::size_t clear_coat_roughness{invalid};
    std::size_t clear_coat_normal{invalid};
    std::size_t anisotropy{invalid};
    std::size_t thickness{invalid};
    std::size_t transmission{invalid};
};

/**
 * @brief Asset-root-relative texture paths for an imported material.
 */
struct material_texture_paths
{
    std::string base_color;
    std::string metallic_roughness;
    std::string normal;
    std::string occlusion;
    std::string emissive;
    std::string clear_coat;
    std::string clear_coat_roughness;
    std::string clear_coat_normal;
    std::string anisotropy;
    std::string thickness;
    std::string transmission;
};

/**
 * @brief Imported material plus texture index references before renderer handles exist.
 */
struct material_import
{
    material_descriptor material;
    material_texture_indices textures;
    material_texture_paths texture_paths;
    std::filesystem::path asset_path;
};

/**
 * @brief High-level scene import stage for progress reporting.
 */
enum class scene_import_stage : std::uint8_t
{
    loading,
    extracting_textures,
    building_materials,
    building_meshes,
    finalizing
};

/**
 * @brief Progress snapshot reported by a scene importer.
 */
struct scene_import_progress
{
    scene_import_stage stage{scene_import_stage::loading};
    float progress{};
    std::string message;
};

/**
 * @brief Callback invoked by long-running scene importers.
 *
 * Return false to request cancellation.
 */
using scene_import_progress_callback = std::function<bool(const scene_import_progress&)>;

/**
 * @brief Scene import settings.
 */
struct scene_import_options
{
    std::filesystem::path asset_root;
    std::filesystem::path import_directory;
    bool copy_assets{true};
    bool normalize_axes{true};
    bool normalize_units{true};
    const std::atomic_bool* cancel_requested{};
    /** Publish extracted files/materials/manifest. Disable for read-only inspection and cooking. */
    bool publish_assets{true};
    /** Resolve texture references without decoding their payloads when false. */
    bool load_textures{true};
};

/**
 * @brief Result from loading a mesh file.
 */
struct [[nodiscard]] mesh_load_result
{
    mesh_data mesh;
    std::vector<texture_data> textures;
    std::vector<material_import> materials;
    /** Skeleton sub-resources discovered in the source model. */
    std::vector<skeleton_asset> skeletons;
    /** Skeleton used by @ref mesh when it contains skin vertices. */
    std::size_t skin_index{std::numeric_limits<std::size_t>::max()};
    std::string message;

    /**
     * @brief Return whether mesh data was loaded.
     */
    bool succeeded() const noexcept
    {
        return !mesh.vertices.empty() && !mesh.indices.empty();
    }
};

/**
 * @brief Imported scene node that references CPU mesh/material/skeleton records.
 */
struct scene_import_node
{
    std::string name;
    std::size_t mesh_index{std::numeric_limits<std::size_t>::max()};
    std::size_t material_index{std::numeric_limits<std::size_t>::max()};
    std::size_t skin_index{std::numeric_limits<std::size_t>::max()};
    std::int32_t parent_index{-1};
    math::vector3f position{};
    math::quatf rotation{};
    math::vector3f scale = math::vector3f::one;
    /** Stable source hierarchy path; mesh-less nodes preserve authored grouping. */
    std::string source_id;
};

/**
 * @brief Imported scene data before renderer handles are created.
 */
struct [[nodiscard]] scene_import_result
{
    std::vector<mesh_data> meshes;
    std::vector<texture_data> textures;
    std::vector<material_import> materials;
    std::vector<skeleton_asset> skeletons;
    std::vector<scene_import_node> nodes;
    std::vector<std::string> diagnostics;
    std::filesystem::path import_directory;
    std::filesystem::path manifest_path;
    std::string message;

    /**
     * @brief Return whether any renderable nodes were imported.
     */
    bool succeeded() const noexcept
    {
        return !meshes.empty() && !nodes.empty();
    }
};

/**
 * @brief Load the first triangle mesh and model skeleton data from a glTF binary file.
 */
mesh_load_result load_gltf_mesh(const std::filesystem::path& path);

jobs::job_future<mesh_load_result> load_gltf_mesh_async(jobs::job_system& jobs, std::filesystem::path path,
                                                        jobs::cancellation_token cancellation = {});

/**
 * @brief Load a supported scene asset by extension.
 *
 * GLB and FBX imports preserve basic skeleton hierarchy and bind data when present.
 * FBX files require the optional ufbx dependency; without it this returns a clear
 * unsupported-format diagnostic.
 */
scene_import_result load_scene_asset(const std::filesystem::path& path, const scene_import_options& options,
                                     scene_import_progress_callback progress = {});

/**
 * @brief Load a supported scene asset by extension with default options.
 */
scene_import_result load_scene_asset(const std::filesystem::path& path);

jobs::job_future<scene_import_result> load_scene_asset_async(jobs::job_system& jobs, std::filesystem::path path,
                                                             scene_import_options options = {},
                                                             scene_import_progress_callback progress = {},
                                                             jobs::cancellation_token cancellation = {});

} // namespace arc::render
