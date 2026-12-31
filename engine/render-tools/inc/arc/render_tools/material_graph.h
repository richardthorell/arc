#pragma once

/**
 * @file arc/render_tools/material_graph.h
 * @brief Backend-neutral native material graph IR, reusable functions, descriptor compiler, and shader code generation.
 */

#include <arc/render/material.h>
#include <arc/render/material_abi.h>
#include <arc/render/shader.h>

#include <array>
#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace arc::render::tools
{

/** @brief Version of the native material graph IR emitted by ARC tooling. */
inline constexpr std::uint32_t material_ir_version = 1;

/** @brief Version of the deterministic Material IR to Slang generator. */
inline constexpr std::uint32_t material_shader_codegen_version = 7;

/** @brief Version of first-class reusable Material/Shader Function documents. */
inline constexpr std::uint32_t material_function_version = 1;

/** @brief Operation represented by one normalized material IR node. */
enum class material_ir_node_kind : std::uint8_t
{
    constant,
    vector2,
    vector3,
    vector4,
    world_position,
    world_normal,
    vertex_color,
    tex_coord,
    time,
    texture_sample,
    normal_map,
    saturate,
    clamp,
    lerp,
    add,
    subtract,
    multiply,
    divide,
    math,
    function_call,
    output
};

/** @brief Extended component-wise math operation represented by a `math` IR node. */
enum class material_math_operation : std::uint8_t
{
    none,
    absolute,
    ceil,
    floor,
    round,
    truncate,
    fraction,
    modulo,
    minimum,
    maximum,
    one_minus,
    power,
    square_root,
    logarithm,
    logarithm2,
    logarithm10,
    sine,
    cosine,
    arcsine,
    arccosine,
    arctangent,
    arctangent2,
    smooth_step,
    step,
    if_else,
    sign,
    distance,
    length,
    dot
};

/** @brief Numeric literal carried by a material IR node or function-pin default. */
struct material_ir_literal
{
    std::array<float, 4> values{};
    std::uint8_t components{};

    friend constexpr auto operator<=>(const material_ir_literal&, const material_ir_literal&) noexcept = default;
};

/** @brief One typed public input or output in a reusable Material/Shader Function signature. */
struct material_function_pin
{
    std::string id;
    std::string name;
    shader_parameter_type type{shader_parameter_type::float32};
    bool has_default{};
    material_ir_literal default_value;

    friend auto operator<=>(const material_function_pin&, const material_function_pin&) = default;
};

/** @brief Validated public metadata for one reusable Material/Shader Function asset. */
struct material_function_descriptor
{
    std::string name;
    std::string description;
    std::vector<material_function_pin> inputs;
    std::vector<material_function_pin> outputs;
    bool shader_backed{};

    friend auto operator<=>(const material_function_descriptor&, const material_function_descriptor&) = default;
};

/** @brief Authored reusable function source supplied to the native Material Graph compiler. */
struct material_function_source
{
    std::string path;
    /** Stable asset identity when available (normally the Material Function GUID string). */
    std::string identity;
    std::string source;
};

/** @brief Compile-time replacement selected for one authored Material Function Slot. */
struct material_function_slot_override
{
    std::string slot_id;
    std::string function_path;

    friend auto operator<=>(const material_function_slot_override&, const material_function_slot_override&) = default;
};

/** @brief Reflected parameter introduced by a selected function beyond the slot's base signature. */
struct material_function_slot_parameter
{
    std::string pin_id;
    shader_parameter_id parameter_id{};

    friend auto operator<=>(const material_function_slot_parameter&, const material_function_slot_parameter&) = default;
};

/** @brief Resolved metadata for one authored Material Function Slot. */
struct material_function_slot_descriptor
{
    std::string id;
    std::string name;
    std::string default_function_path;
    std::string selected_function_path;
    std::string selected_function_identity;
    std::vector<material_function_pin> inputs;
    std::vector<material_function_pin> outputs;
    std::vector<material_function_slot_parameter> selected_parameters;

    friend auto operator<=>(const material_function_slot_descriptor&,
                            const material_function_slot_descriptor&) = default;
};

/** @brief One normalized authored material graph node. */
struct material_ir_node
{
    std::string id;
    material_ir_node_kind kind{material_ir_node_kind::constant};
    material_math_operation math_operation{material_math_operation::none};
    material_ir_literal literal;
    shader_parameter_type texture_type{shader_parameter_type::texture_2d};
    texture_semantic texture_semantic_value{texture_semantic::generic_color};
    float strength{1.0f};
    /** Decode two-channel normal maps (BC5), reconstructing positive tangent Z. */
    bool reconstruct_normal_z{};
    float minimum{};
    float maximum{1.0f};
    bool has_range{};
    bool exposed_parameter{};
    shader_parameter_id parameter_id{};
    std::string parameter_name;

    // Populated only for shader-backed Material Function calls. Graph-backed
    // functions are deterministically inlined before native IR is emitted.
    std::string function_path;
    std::string function_entry_point;
    std::string function_source;
    std::vector<material_function_pin> function_inputs;
    std::vector<material_function_pin> function_outputs;

    friend auto operator<=>(const material_ir_node&, const material_ir_node&) = default;
};

/** @brief One normalized directed connection between material graph pins. */
struct material_ir_connection
{
    std::string source_node;
    std::string source_pin;
    std::string target_node;
    std::string target_pin;

    friend auto operator<=>(const material_ir_connection&, const material_ir_connection&) = default;
};

/** @brief Backend-neutral material graph representation used by shader code-generation stages. */
struct material_ir
{
    std::uint32_t version{material_ir_version};
    std::vector<material_ir_node> nodes;
    std::vector<material_ir_connection> connections;
    std::string output_node_id;
};

/** @brief Stable surface output semantic exposed by material graph v1. */
enum class material_surface_output : std::uint8_t
{
    base_color,
    metallic,
    roughness,
    normal,
    clear_coat_normal,
    tangent,
    ambient_occlusion,
    emissive,
    opacity,
    alpha_cutoff,
    index_of_refraction,
    clear_coat,
    clear_coat_roughness,
    sheen,
    sheen_color,
    sheen_roughness,
    anisotropy,
    anisotropy_rotation,
    transmission,
    thickness,
    attenuation_color,
    attenuation_distance,
    subsurface_color,
    subsurface
};

/** @brief Connection selected for one material surface output. */
struct material_surface_output_binding
{
    material_surface_output output{material_surface_output::base_color};
    bool connected{};
    std::string source_node;
    std::string source_pin;
    bool has_expected_range{};
    float minimum{};
    float maximum{};
};

/** @brief Deterministic texture slot assigned to one reachable texture-sample node. */
struct material_texture_binding
{
    std::string node_id;
    std::uint32_t slot{};
    shader_parameter_id parameter_id{};
    std::string parameter_name;
    shader_parameter_type type{shader_parameter_type::texture_2d};
    std::uint32_t dimension_slot{};
    texture_semantic semantic{texture_semantic::generic_color};
    /** Saved authoring locator after function expansion; not part of the shader ABI. */
    std::string default_source;
};

/** @brief Runtime/input capabilities required by a compiled material graph. */
struct material_feature_requirements
{
    bool uses_time{};
    bool uses_position_ws{};
    bool uses_normal_ws{};
    bool uses_vertex_color{};
    bool uses_uv0{};
    bool uses_texture_sampling{};
    bool uses_normal_mapping{};
};

/** @brief Backend-neutral descriptor emitted alongside native material IR. */
struct material_graph_descriptor
{
    std::uint32_t material_abi{arc::render::material_abi_version};
    std::vector<shader_parameter_descriptor> parameters;
    std::vector<material_texture_binding> textures;
    std::vector<material_surface_output_binding> outputs;
    std::vector<material_function_slot_descriptor> function_slots;
    material_feature_requirements requirements;
};

/** @brief Authoring-only presentation; never participates in GPU parameter layout. */
struct material_parameter_presentation
{
    shader_parameter_id id{};
    std::string editor_kind;
    std::string group_id;
    std::string group_label;
    std::optional<double> group_order;
    std::optional<double> order;
};

/** @brief Native material graph compilation output prior to shader code generation. */
struct material_graph_compilation
{
    material_ir ir;
    material_graph_descriptor descriptor;
    /**
     * Hash of resolved Function Slot selections only. Callers combine this with the
     * parent Material identity when caching reusable Material Instance specializations.
     */
    std::uint64_t function_specialization_key{};
    std::vector<shader_diagnostic> diagnostics;
    std::vector<material_parameter_presentation> parameter_presentation;
};

/** @brief Deterministic generated Slang source implementing the Material ABI v1 evaluator. */
struct material_shader_source
{
    std::string source;
    std::unordered_map<std::uint32_t, std::string> generated_line_nodes;
    std::vector<shader_parameter_descriptor> parameters;
    std::vector<shader_diagnostic> diagnostics;
};

using material_graph_compile_result = core::result<material_graph_compilation, shader_compile_error>;
using material_shader_codegen_result = core::result<material_shader_source, shader_compile_error>;
using material_function_validation_result = core::result<std::vector<material_function_pin>, shader_compile_error>;

/**
 * @brief Validate and normalize authored material graph JSON into native IR and descriptor data.
 *
 * This overload accepts graphs that do not reference reusable function assets.
 */
[[nodiscard]] material_graph_compile_result compile_material_graph_json(std::string_view graph_json);

/**
 * @brief Compile a material graph with a deterministic library of reusable Material/Shader Functions.
 *
 * Graph-backed functions are recursively inlined before Material IR is emitted. Shader-backed
 * functions remain typed `function_call` IR nodes and are namespaced by code generation. Missing
 * functions, recursive dependencies, invalid boundary pins, and incomplete required inputs fail
 * native compilation rather than being deferred to the renderer.
 */
[[nodiscard]] material_graph_compile_result
compile_material_graph_json(std::string_view graph_json, std::span<const material_function_source> functions);

/**
 * @brief Compile a material graph with compile-time Material Function Slot replacements.
 *
 * Function Slot selections specialize graph topology before Material IR generation.
 * Ordinary material parameter values are intentionally absent from this API and do not
 * participate in `function_specialization_key`.
 */
[[nodiscard]] material_graph_compile_result
compile_material_graph_json(std::string_view graph_json, std::span<const material_function_source> functions,
                            std::span<const material_function_slot_override> slot_overrides);

/** @brief Validate one first-class Material/Shader Function document and return its public pins. */
[[nodiscard]] material_function_validation_result validate_material_function_json(std::string_view function_json,
                                                                                  std::string_view source_path = {});

/** @brief Return true when the authored JSON document identifies itself as a reusable material function. */
[[nodiscard]] bool is_material_function_json(std::string_view source) noexcept;

/**
 * @brief Deterministically generate Slang from validated native Material IR.
 *
 * The generated source implements `arc_evaluate_material(ArcSurfaceInput)` against Material ABI v1.
 * Shader-backed reusable functions are emitted once in stable namespaces before the evaluator.
 */
/** @brief Shader variant contract for independently authored clear-coat normals. */
struct material_shader_codegen_options
{
    // Neutral instances inherit the base normal. Active coat-normal instances evaluate
    // the authored clearCoatNormal output. The caller owns permutation selection.
    bool independent_clear_coat_normal = true;
};

/** @brief Resolved instance binding state, keyed by compiler-assigned texture parameter identity. */
struct material_texture_binding_state
{
    shader_parameter_id parameter_id{};
    bool bound{};
};

/**
 * @brief Select coat-normal specialization from expanded native IR and resolved instance bindings.
 *
 * Missing overrides use authored texture sources. Explicit empty bindings override those sources.
 * Only the direct normal-map/texture pattern can be stripped; arbitrary authored expressions remain
 * independent. Coat weight is deliberately irrelevant: parameter-only weight changes must not
 * require a new shader. Callers must reselect after texture or function topology changes.
 */
[[nodiscard]] material_shader_codegen_options
resolve_material_shader_codegen_options(const material_graph_compilation& compilation,
                                        std::span<const material_texture_binding_state> bindings = {});

[[nodiscard]] material_shader_codegen_result generate_material_slang(const material_graph_compilation& compilation,
                                                                     material_shader_codegen_options options);

[[nodiscard]] material_shader_codegen_result generate_material_slang(const material_graph_compilation& compilation);

} // namespace arc::render::tools
