#pragma once

#include <arc/core/result.h>
#include <arc/render/handles.h>
#include <arc/render/shader.h>
#include <arc/math/matrix.h>
#include <arc/math/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace arc::render
{

enum class material_domain : std::uint8_t
{
    surface,
    terrain
};

/**
 * @brief Physically based surface model selected by an authored material.
 */
enum class material_shading_model : std::uint8_t
{
    standard,
    skin,
    transmission,
    unlit,
    custom_lit
};

/** @brief Renderer path selected after validating a material contract. */
enum class material_render_path : std::uint8_t
{
    deferred,
    clustered_forward
};

/** @brief Runtime value accepted by a reflected material parameter. */
using material_parameter_value = std::variant<bool, std::int32_t, std::uint32_t, float, math::vector2f, math::vector3f,
                                              math::vector4f, math::matrix4x4f, resource_handle>;

/** @brief Stable material parameter value overriding a shader default. */
struct material_parameter_override
{
    shader_parameter_id id{};
    std::string name;
    material_parameter_value value{0.0f};
};

/**
 * @brief Declared transfer function for decoded texture values.
 */
enum class texture_color_space : std::uint8_t
{
    linear,
    srgb
};

/**
 * @brief Intended use of a texture. The semantic determines validation and
 * the default color-space interpretation when importing an asset.
 */
enum class texture_semantic : std::uint8_t
{
    generic_color,
    base_color,
    emissive,
    normal,
    metallic_roughness,
    occlusion,
    clear_coat,
    anisotropy,
    thickness,
    transmission,
    lightmap,
    environment
};

struct terrain_layer_descriptor
{
    std::string name;
    texture_handle base_color_texture{};
    texture_handle normal_texture{};
    texture_handle packed_surface_texture{};
    math::vector4f tint = math::vector4f::one;
    float world_scale{4.0f};
    float roughness{0.8f};
};

/**
 * @brief Alpha/material queue mode used for sorting and pass selection.
 */
enum class material_alpha_mode : std::uint8_t
{
    opaque,
    masked,
    blend
};

/**
 * @brief CPU texture format understood by the renderer facade.
 */
enum class texture_format : std::uint8_t
{
    rgba8_unorm,
    rgba8_srgb,
    rgba16f,
    rgba32f,
    bc1_rgba_unorm,
    bc1_rgba_srgb,
    bc2_rgba_unorm,
    bc2_rgba_srgb,
    bc3_rgba_unorm,
    bc3_rgba_srgb,
    bc4_r_unorm,
    bc5_rg_unorm,
    bc6h_rgb_ufloat,
    bc7_rgba_unorm,
    bc7_rgba_srgb,
    astc_4x4_unorm,
    astc_4x4_srgb,
    astc_5x5_unorm,
    astc_5x5_srgb,
    astc_6x6_unorm,
    astc_6x6_srgb,
    astc_8x8_unorm,
    astc_8x8_srgb,
    etc2_rgb8_unorm,
    etc2_rgb8_srgb,
    etc2_rgba8_unorm,
    etc2_rgba8_srgb,
    eac_r11_unorm,
    eac_r11_snorm,
    eac_rg11_unorm,
    eac_rg11_snorm
};

/** @brief Physical compression family used by a renderer texture format. */
enum class texture_format_family : std::uint8_t
{
    uncompressed,
    bc,
    astc,
    etc2_eac
};

/** @brief Backend-neutral physical layout and interpretation of a texture format. */
struct texture_format_info
{
    texture_format_family family{texture_format_family::uncompressed};
    std::uint8_t block_width{1};
    std::uint8_t block_height{1};
    std::uint8_t bytes_per_block{};
    std::uint8_t channels{};
    bool compressed{};
    bool srgb{};
    bool hdr{};
    bool signed_normalized{};
};

/** @brief Return the physical block layout and interpretation for a texture format. */
[[nodiscard]] constexpr texture_format_info texture_format_metadata(texture_format format) noexcept
{
    switch (format)
    {
        case texture_format::rgba8_unorm:
            return {.bytes_per_block = 4, .channels = 4};
        case texture_format::rgba8_srgb:
            return {.bytes_per_block = 4, .channels = 4, .srgb = true};
        case texture_format::rgba16f:
            return {.bytes_per_block = 8, .channels = 4, .hdr = true};
        case texture_format::rgba32f:
            return {.bytes_per_block = 16, .channels = 4, .hdr = true};
        case texture_format::bc1_rgba_unorm:
            return {texture_format_family::bc, 4, 4, 8, 4, true};
        case texture_format::bc1_rgba_srgb:
            return {texture_format_family::bc, 4, 4, 8, 4, true, true};
        case texture_format::bc2_rgba_unorm:
        case texture_format::bc3_rgba_unorm:
        case texture_format::bc7_rgba_unorm:
            return {texture_format_family::bc, 4, 4, 16, 4, true};
        case texture_format::bc2_rgba_srgb:
        case texture_format::bc3_rgba_srgb:
        case texture_format::bc7_rgba_srgb:
            return {texture_format_family::bc, 4, 4, 16, 4, true, true};
        case texture_format::bc4_r_unorm:
            return {texture_format_family::bc, 4, 4, 8, 1, true};
        case texture_format::bc5_rg_unorm:
            return {texture_format_family::bc, 4, 4, 16, 2, true};
        case texture_format::bc6h_rgb_ufloat:
            return {texture_format_family::bc, 4, 4, 16, 3, true, false, true};
        case texture_format::astc_4x4_unorm:
            return {texture_format_family::astc, 4, 4, 16, 4, true};
        case texture_format::astc_4x4_srgb:
            return {texture_format_family::astc, 4, 4, 16, 4, true, true};
        case texture_format::astc_5x5_unorm:
            return {texture_format_family::astc, 5, 5, 16, 4, true};
        case texture_format::astc_5x5_srgb:
            return {texture_format_family::astc, 5, 5, 16, 4, true, true};
        case texture_format::astc_6x6_unorm:
            return {texture_format_family::astc, 6, 6, 16, 4, true};
        case texture_format::astc_6x6_srgb:
            return {texture_format_family::astc, 6, 6, 16, 4, true, true};
        case texture_format::astc_8x8_unorm:
            return {texture_format_family::astc, 8, 8, 16, 4, true};
        case texture_format::astc_8x8_srgb:
            return {texture_format_family::astc, 8, 8, 16, 4, true, true};
        case texture_format::etc2_rgb8_unorm:
            return {texture_format_family::etc2_eac, 4, 4, 8, 3, true};
        case texture_format::etc2_rgb8_srgb:
            return {texture_format_family::etc2_eac, 4, 4, 8, 3, true, true};
        case texture_format::etc2_rgba8_unorm:
            return {texture_format_family::etc2_eac, 4, 4, 16, 4, true};
        case texture_format::etc2_rgba8_srgb:
            return {texture_format_family::etc2_eac, 4, 4, 16, 4, true, true};
        case texture_format::eac_r11_unorm:
            return {texture_format_family::etc2_eac, 4, 4, 8, 1, true};
        case texture_format::eac_r11_snorm:
            return {texture_format_family::etc2_eac, 4, 4, 8, 1, true, false, false, true};
        case texture_format::eac_rg11_unorm:
            return {texture_format_family::etc2_eac, 4, 4, 16, 2, true};
        case texture_format::eac_rg11_snorm:
            return {texture_format_family::etc2_eac, 4, 4, 16, 2, true, false, false, true};
    }
    return {};
}

[[nodiscard]] constexpr bool valid_texture_format(texture_format format) noexcept
{
    return texture_format_metadata(format).bytes_per_block != 0;
}

/** @brief Backend-neutral texture dimensionality. */
enum class texture_dimension : std::uint8_t
{
    texture_2d,
    texture_3d,
    cube
};

/**
 * @brief Byte range for one texture mip level in the encoded payload.
 */
struct texture_mip_data
{
    std::uint32_t width{};
    std::uint32_t height{};
    std::size_t offset{};
    std::size_t size{};
};

/**
 * @brief Renderer texture payload.
 *
 * Pixels are expected to be tightly packed RGBA8 when present. When `mips` is
 * populated, it describes packed offsets in `pixels` (decoded images) or
 * `encoded` (native DDS payloads). Encoded bytes are otherwise preserved for
 * asset import paths that can parse metadata before image decoding is available.
 */
struct texture_data
{
    std::string name;
    std::filesystem::path source_path;
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t depth{1};
    texture_dimension dimension{texture_dimension::texture_2d};
    texture_format format{texture_format::rgba8_srgb};
    texture_color_space color_space{texture_color_space::srgb};
    texture_semantic semantic{texture_semantic::generic_color};
    std::vector<std::byte> pixels;
    std::vector<std::byte> encoded;
    std::vector<texture_mip_data> mips;
    std::string mime_type;
    std::uint32_t array_layers{1};
    std::uint32_t mip_levels{1};
    bool compressed{};
    bool dds{};

    /**
     * @brief Return whether this texture has decoded pixels ready for upload.
     */
    bool has_pixels() const noexcept
    {
        return width != 0 && height != 0 && !pixels.empty();
    }

    /**
     * @brief Return whether this texture carries encoded mip payloads.
     */
    bool has_encoded_mips() const noexcept
    {
        return width != 0 && height != 0 && !encoded.empty() && !mips.empty();
    }
};

/**
 * @brief Texture creation metadata.
 */
struct texture_descriptor
{
    std::string name;
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t depth{1};
    texture_dimension dimension{texture_dimension::texture_2d};
    std::uint32_t mip_levels{1};
    texture_format format{texture_format::rgba8_srgb};
    texture_color_space color_space{texture_color_space::srgb};
    texture_semantic semantic{texture_semantic::generic_color};
};

/**
 * @brief Future displacement evaluation policy.
 */
enum class material_displacement_mode : std::uint8_t
{
    none,
    parallax,
    tessellated
};

/** @brief One executable fragment program produced for a Material ABI render pass. */
struct material_runtime_pass
{
    material_pass pass{material_pass::forward};
    shader_permutation_id permutation{};
    shader_compile_output compiled;
    bool virtual_shadow_sampling{};
};

/**
 * @brief Backend-neutral executable material data attached to a renderer material.
 *
 * Authoring/tool processes compile Material Graphs and handwritten Material Shaders into this structure. Runtime
 * backends only consume already-compiled shader bytecode and reflected parameter/default data; they never depend on
 * render-tools or source authoring formats.
 */
struct material_runtime_texture_binding
{
    std::uint32_t slot{};
    shader_parameter_id parameter_id{};
    shader_parameter_type type{shader_parameter_type::texture_2d};
    std::uint32_t dimension_slot{};
    texture_semantic semantic{texture_semantic::generic_color};
};

/** @brief Engine-owned pass/resource ABI; v5 defines texture-space motion including deformed previous positions. */
inline constexpr std::uint32_t material_pass_contract_version = 5;

struct material_runtime_program
{
    std::uint32_t contract_version{material_pass_contract_version};
    std::uint32_t material_abi{2};
    std::uint64_t generation{1};
    std::vector<material_runtime_pass> passes;
    std::vector<shader_parameter_descriptor> parameters;
    std::vector<material_runtime_texture_binding> texture_bindings;
    std::uint32_t parameter_block_size{};
    std::vector<std::byte> parameter_defaults;
    bool uses_time{};
    bool uses_texture_sampling{};
};

/** Immutable, precompiled alternatives for one texture-controlled coat-normal branch. */
struct material_coat_normal_variants
{
    shader_parameter_id texture_parameter{};
    bool default_bound{};
    std::shared_ptr<const material_runtime_program> neutral;
    std::shared_ptr<const material_runtime_program> independent;
};

/**
 * @brief Renderer material description used by scene rendering.
 *
 * Materials are backed by a cooked Material ABI program. The scalar and texture
 * fields below describe pass routing and renderer resource bindings; they are not
 * an alternate material implementation.
 */
struct material_descriptor
{
    material_handle handle{};
    std::string name;
    material_domain domain{material_domain::surface};
    material_shading_model shading_model{material_shading_model::standard};
    material_render_path render_path{material_render_path::deferred};
    shader_package_id shader_package{};
    shader_permutation_id shader_permutation{};
    bool deferred_compatible{true};
    bool independent_clear_coat_normal{};

    /** Compiled Material ABI programs used by runtime backends when present. */
    std::shared_ptr<const material_runtime_program> runtime_program;
    std::shared_ptr<const material_coat_normal_variants> coat_normal_variants;
    std::vector<texture_handle> runtime_textures;

    math::vector4f base_color = math::vector4f::one;
    float metallic{};
    float roughness{0.6f};
    float alpha_cutoff{0.5f};
    material_alpha_mode alpha_mode{material_alpha_mode::opaque};
    bool double_sided{};
    bool cast_shadows{true};

    texture_handle base_color_texture{};
    texture_handle metallic_roughness_texture{};
    texture_handle normal_texture{};
    texture_handle occlusion_texture{};
    texture_handle emissive_texture{};
    texture_handle clear_coat_texture{};
    texture_handle clear_coat_roughness_texture{};
    texture_handle clear_coat_normal_texture{};
    texture_handle anisotropy_texture{};
    texture_handle subsurface_texture{};
    texture_handle thickness_texture{};
    texture_handle transmission_texture{};

    float normal_scale{1.0f};
    float occlusion_strength{1.0f};
    math::vector3f emissive_factor{};
    float emissive_strength{1.0f};
    float emissive_luminance_nits{};

    float clear_coat_factor{};
    float clear_coat_roughness{};
    float clear_coat_normal_scale{1.0f};
    float sheen_factor{};
    math::vector3f sheen_color{};
    float transmission_factor{};
    float index_of_refraction{1.5f};
    float thickness_factor{};
    math::vector3f attenuation_color = math::vector3f::one;
    float attenuation_distance{1.0f};
    float subsurface_factor{};
    math::vector3f subsurface_color{1.0f, 0.35f, 0.2f};
    math::vector3f subsurface_radius{1.0f, 0.35f, 0.2f};
    float anisotropy_factor{};
    float anisotropy_rotation{};
    float parallax_height_scale{};
    material_displacement_mode displacement_mode{material_displacement_mode::none};

    resource_handle material_graph{};
    std::vector<material_parameter_override> parameters;
    std::array<terrain_layer_descriptor, 4> terrain_layers{};
};

/** @brief Runtime material definition produced from an authored `.arcmat`. */
struct material_definition_descriptor
{
    material_descriptor material;
    std::vector<shader_static_switch> static_switches;
    std::vector<shader_parameter_descriptor> parameter_layout;
};

/**
 * @brief Reusable Material Instance resolved from a cooked `.arcmatinst`.
 *
 * Parameter-only instances leave `specialized_runtime_program` empty and reuse
 * the parent program. Function Slot specializations provide their cooked program
 * and reflected layout here; the renderer still receives one normal material.
 */
struct material_instance_descriptor
{
    material_handle parent{};
    std::string name;
    std::vector<material_parameter_override> overrides;
    std::uint64_t function_specialization_key{};
    std::shared_ptr<const material_runtime_program> specialized_runtime_program;
    std::vector<shader_parameter_descriptor> specialized_parameter_layout;
};

/** @brief Material-instance resolution failure categories. */
enum class material_instance_error_code : std::uint8_t
{
    invalid_parent,
    duplicate_override,
    unknown_parameter,
    incompatible_type,
    out_of_range
};

/** @brief Structured failure while applying instance overrides. */
struct material_instance_error
{
    material_instance_error_code code{material_instance_error_code::unknown_parameter};
    shader_parameter_id parameter{};
    std::string message;
};

using material_instance_result = core::result<material_descriptor, material_instance_error>;

/** @brief Resolve parameter-only overrides without changing the shader permutation. */
[[nodiscard]] material_instance_result resolve_material_instance(const material_definition_descriptor& definition,
                                                                 const material_instance_descriptor& instance);

/** @brief Resolve deferred versus clustered-forward routing for a material. */
[[nodiscard]] material_render_path resolve_material_render_path(const material_descriptor& material) noexcept;

/**
 * @brief Compact shader permutation key for material and debug variants.
 */
struct shader_permutation_key
{
    material_alpha_mode alpha_mode{material_alpha_mode::opaque};
    std::uint8_t debug_view{};
    bool has_base_color_texture{};
    bool has_metallic_roughness_texture{};
    bool has_normal_texture{};
    bool has_occlusion_texture{};
    bool has_emissive_texture{};
    bool has_clear_coat_texture{};
    bool has_clear_coat_roughness_texture{};
    bool has_clear_coat_normal_texture{};
    bool has_anisotropy_texture{};
    bool has_subsurface_texture{};
    bool has_thickness_texture{};
    bool has_transmission_texture{};
    bool double_sided{};
    bool wireframe{};
    bool clear_coat{};
    bool sheen{};
    bool transmission{};
    bool subsurface{};
    bool anisotropy{};
    bool parallax{};

    friend bool operator==(const shader_permutation_key& lhs, const shader_permutation_key& rhs) noexcept = default;
};

/**
 * @brief Build a shader permutation key from a material and viewport mode.
 */
shader_permutation_key make_shader_permutation_key(const material_descriptor& material, std::uint8_t debug_view = 0,
                                                   bool wireframe = false) noexcept;

/**
 * @brief Return a stable hash for a shader permutation key.
 */
[[nodiscard]] std::size_t hash_shader_permutation_key(const shader_permutation_key& key) noexcept;

/** @brief Return the required color space for a material texture semantic. */
constexpr texture_color_space required_color_space(texture_semantic semantic) noexcept
{
    return semantic == texture_semantic::base_color || semantic == texture_semantic::emissive ||
                   semantic == texture_semantic::generic_color
               ? texture_color_space::srgb
               : texture_color_space::linear;
}

/** @brief Return whether a texture declaration matches its semantic. */
[[nodiscard]] constexpr bool valid_texture_color_space(texture_semantic semantic,
                                                       texture_color_space color_space) noexcept
{
    return required_color_space(semantic) == color_space;
}

[[nodiscard]] constexpr bool texture_semantic_accepts(texture_semantic semantic,
                                                      texture_color_space color_space) noexcept
{
    return valid_texture_color_space(semantic, color_space);
}

[[nodiscard]] float srgb_to_linear(float value) noexcept;
[[nodiscard]] float linear_to_srgb(float value) noexcept;
math::vector3f srgb_to_linear(const math::vector3f& value) noexcept;
math::vector3f linear_to_srgb(const math::vector3f& value) noexcept;

/** @brief CPU reference helpers used by validation and deterministic tests. */
[[nodiscard]] float ggx_distribution(float n_dot_h, float roughness) noexcept;
[[nodiscard]] float smith_ggx_correlated(float n_dot_v, float n_dot_l, float roughness) noexcept;
math::vector3f fresnel_schlick(float cos_theta, const math::vector3f& f0) noexcept;
math::vector3f beer_lambert_attenuation(const math::vector3f& attenuation_color, float attenuation_distance,
                                        float thickness) noexcept;

inline math::vector3f beer_lambert(const math::vector3f& attenuation_color, float attenuation_distance,
                                   float thickness) noexcept
{
    return beer_lambert_attenuation(attenuation_color, attenuation_distance, thickness);
}

} // namespace arc::render
