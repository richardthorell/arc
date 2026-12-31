#include "material_processor.h"
#include "material_shader_dependency.h"
#include "material_texture_manifest.h"
#include "material_parameter_layout.h"

#include <arc/render_tools/render_tools.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace arc::tools
{
namespace
{
using json = nlohmann::json;

constexpr std::array material_passes{
    // Establish the real uniform layout before depth/ID passes that may not
    // consume material parameters at all.
    std::pair{render::material_pass::forward, false},   std::pair{render::material_pass::forward, true},
    std::pair{render::material_pass::gbuffer, false},   std::pair{render::material_pass::depth, false},
    std::pair{render::material_pass::shadow, false},    std::pair{render::material_pass::motion, false},
    std::pair{render::material_pass::object_id, false}, std::pair{render::material_pass::selection, false}};

std::string_view pass_name(render::material_pass pass) noexcept
{
    switch (pass)
    {
        case render::material_pass::depth:
            return "depth";
        case render::material_pass::shadow:
            return "shadow";
        case render::material_pass::gbuffer:
            return "gbuffer";
        case render::material_pass::forward:
            return "forward";
        case render::material_pass::motion:
            return "motion";
        case render::material_pass::object_id:
            return "object-id";
        case render::material_pass::selection:
            return "selection";
        case render::material_pass::ray_hit:
            return "ray-hit";
    }
    return "unknown";
}

std::string compile_error_message(const render::shader_compile_error& error)
{
    std::string message = error.message;
    for (const auto& diagnostic : error.diagnostics)
        message += "\n" + diagnostic.location.path + ":" + std::to_string(diagnostic.location.line) + ":" +
                   std::to_string(diagnostic.location.column) + ": " + diagnostic.message;
    return message;
}

std::string normalized_path(const std::filesystem::path& path)
{
    auto text = path.lexically_normal().generic_string();
    while (text.starts_with("./"))
        text.erase(0, 2);
    return text;
}

core::result<std::string, std::string> read_text_file(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return core::result<std::string, std::string>::failure("source could not be opened: " + path.generic_string());
    std::ostringstream source;
    source << input.rdbuf();
    if (!input.eof() && input.fail())
        return core::result<std::string, std::string>::failure("source could not be read: " + path.generic_string());
    return core::result<std::string, std::string>::success(std::move(source).str());
}

std::vector<std::string> nested_function_paths(std::string_view source)
{
    const auto document = json::parse(source, nullptr, false);
    if (document.is_discarded()) return {};

    std::vector<std::string> paths;
    const auto visit = [&](const auto& self, const json& value) -> void
    {
        if (value.is_object())
        {
            if (value.value("type", "") == "functionCall" || value.value("type", "") == "functionSlot")
            {
                const auto values = value.value("values", json::object());
                const auto path = values.value("path", "");
                if (!path.empty()) paths.push_back(path);
                // Function Calls can expose a list of compatible selectable
                // functions. Every declared option must be present for graph
                // validation even when the default/selected path is different.
                const auto choices = values.value("functions", json::array());
                if (choices.is_array())
                    for (const auto& choice : choices)
                        if (choice.is_object())
                        {
                            const auto selected = choice.value("path", "");
                            if (!selected.empty()) paths.push_back(selected);
                        }
            }
            for (const auto& [key, child] : value.items())
            {
                static_cast<void>(key);
                self(self, child);
            }
        }
        else if (value.is_array())
        {
            for (const auto& child : value)
                self(self, child);
        }
    };
    visit(visit, document);
    std::ranges::sort(paths);
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    return paths;
}

std::filesystem::path assets_root_for(const std::filesystem::path& source_path)
{
    auto current = source_path.parent_path();
    while (!current.empty())
    {
        if (current.filename() == "assets") return current;
        const auto parent = current.parent_path();
        if (parent == current) break;
        current = parent;
    }
    return {};
}

std::filesystem::path resolve_function_path(const std::filesystem::path& owner, std::string_view authored)
{
    const std::filesystem::path authored_path(authored);
    if (authored_path.is_absolute()) return authored_path.lexically_normal();
    const auto text = normalized_path(authored_path);
    const auto root = assets_root_for(owner);
    if (text.starts_with("assets/"))
    {
        if (!root.empty()) return (root.parent_path() / authored_path).lexically_normal();
    }
    // Material and Material Function documents author references relative to
    // their asset root (e.g. "material_functions/checker.arcmatfn"), not to
    // the directory containing the parent material. Match the Asset Database
    // dependency resolver so cooker discovery and compilation agree.
    else if (text.starts_with("material_functions/"))
    {
        if (!root.empty()) return (root / authored_path).lexically_normal();
    }
    return (owner.parent_path() / authored_path).lexically_normal();
}

using function_source_result = core::result<std::vector<render::tools::material_function_source>, std::string>;

function_source_result material_function_sources(const assets::asset_cook_context& context,
                                                 std::string_view owner_source = {})
{
    std::map<std::string, std::pair<std::filesystem::path, std::string>> pending;
    std::map<std::string, std::string> identities;
    for (const auto& dependency : context.dependencies)
    {
        if (dependency.type != assets::asset_types::material_function) continue;
        auto source = read_text_file(dependency.source_path);
        if (!source) return function_source_result::failure(source.error());
        if (!render::tools::is_material_function_json(source.value())) continue;
        const auto key = normalized_path(dependency.source_path);
        pending.emplace(key, std::pair{dependency.source_path, std::move(source).value()});
        identities.emplace(key, to_string(dependency.guid));
    }

    if (!owner_source.empty())
    {
        for (const auto& nested : nested_function_paths(owner_source))
        {
            const auto nested_path = resolve_function_path(context.source.source_path, nested);
            const auto nested_key = normalized_path(nested_path);
            if (pending.contains(nested_key)) continue;
            auto nested_source = read_text_file(nested_path);
            if (!nested_source)
                return function_source_result::failure(
                    "Material Function '" + nested +
                    "' could not be loaded from parent Material: " + nested_source.error());
            if (!render::tools::is_material_function_json(nested_source.value()))
                return function_source_result::failure("Material Function dependency is not a function document: " +
                                                       nested_key);
            pending.emplace(nested_key, std::pair{nested_path, std::move(nested_source).value()});
        }
    }

    std::map<std::string, render::tools::material_function_source> functions;
    while (!pending.empty())
    {
        auto entry = pending.extract(pending.begin());
        auto path = std::move(entry.mapped().first);
        auto source = std::move(entry.mapped().second);
        const auto key = normalized_path(path);
        if (functions.contains(key)) continue;
        const auto identity = identities.find(key);
        functions.emplace(
            key, render::tools::material_function_source{
                     .path = key, .identity = identity == identities.end() ? key : identity->second, .source = source});

        for (const auto& nested : nested_function_paths(source))
        {
            const auto nested_path = resolve_function_path(path, nested);
            const auto nested_key = normalized_path(nested_path);
            if (functions.contains(nested_key) || pending.contains(nested_key)) continue;
            auto nested_source = read_text_file(nested_path);
            if (!nested_source)
            {
                std::string message = "Material Function '";
                message.append(nested);
                message.append("' referenced by '");
                message.append(key);
                message.append("' could not be loaded: ");
                message.append(nested_source.error());
                return function_source_result::failure(std::move(message));
            }
            if (!render::tools::is_material_function_json(nested_source.value()))
                return function_source_result::failure("Material Function dependency is not a function document: " +
                                                       nested_key);
            pending.emplace(nested_key, std::pair{nested_path, std::move(nested_source).value()});
        }
    }

    std::vector<render::tools::material_function_source> result;
    result.reserve(functions.size());
    for (auto& [path, source] : functions)
    {
        static_cast<void>(path);
        result.push_back(std::move(source));
    }
    return function_source_result::success(std::move(result));
}

bool same_parameter_layout(const std::vector<render::shader_parameter_descriptor>& lhs,
                           const std::vector<render::shader_parameter_descriptor>& rhs)
{
    if (lhs.size() != rhs.size()) return false;
    for (std::size_t index = 0; index < lhs.size(); ++index)
        if (lhs[index].id != rhs[index].id || lhs[index].type != rhs[index].type ||
            lhs[index].offset != rhs[index].offset || lhs[index].size != rhs[index].size)
            return false;
    return true;
}

render::material_descriptor authored_pass_material(const render::tools::material_authoring_document& authored)
{
    return {.domain = authored.domain,
            .shading_model = authored.shading_model,
            .alpha_mode = authored.alpha_mode,
            .double_sided = authored.double_sided,
            .cast_shadows = authored.cast_shadows};
}

bool graph_output_connected(const render::tools::material_graph_descriptor& graph,
                            render::tools::material_surface_output output) noexcept
{
    const auto binding =
        std::ranges::find(graph.outputs, output, &render::tools::material_surface_output_binding::output);
    return binding != graph.outputs.end() && binding->connected;
}

void apply_graph_render_features(render::material_descriptor& material,
                                 const render::tools::material_graph_descriptor& graph) noexcept
{
    if (graph_output_connected(graph, render::tools::material_surface_output::clear_coat_normal))
        material.deferred_compatible = false;
    material.sheen_factor = graph_output_connected(graph, render::tools::material_surface_output::sheen) ? 1.0f : 0.0f;
    material.transmission_factor =
        graph_output_connected(graph, render::tools::material_surface_output::transmission) ? 1.0f : 0.0f;
    material.subsurface_factor =
        graph_output_connected(graph, render::tools::material_surface_output::subsurface) ? 1.0f : 0.0f;
    material.anisotropy_factor =
        graph_output_connected(graph, render::tools::material_surface_output::anisotropy) ? 1.0f : 0.0f;
}

class material_function_processor final : public assets::asset_cook_processor
{
public:
    material_function_processor()
    {
        descriptor_.id = assets::cook_processor_ids::material_function;
        descriptor_.name = "ARC Material Function";
        descriptor_.schema = assets::artifact_schemas::material_function;
        descriptor_.version = 1;
        descriptor_.schema_version = render::tools::material_function_version;
        descriptor_.input_types = {assets::asset_types::material_function};
    }

    const assets::asset_cook_processor_descriptor& descriptor() const noexcept override
    {
        return descriptor_;
    }

    std::string toolchain_fingerprint() const override
    {
        return "arc.material-function-cooker/1;arc-material-function/1;arc-material-ir/1";
    }

    assets::asset_cook_result cook(const assets::asset_cook_context& context) override
    {
        const std::string source(reinterpret_cast<const char*>(context.source.bytes.data()),
                                 context.source.bytes.size());
        auto validated =
            render::tools::validate_material_function_json(source, context.source.source_path.generic_string());
        if (!validated)
            return {.error = {.code = assets::asset_error_code::import_failed,
                              .guid = context.asset.guid,
                              .path = context.source.source_path,
                              .message = validated.error().message}};

        return {.artifacts = {{.name = context.source.source_path.stem().string(),
                               .extension = ".arcmatfnc",
                               .schema = descriptor_.schema,
                               .schema_version = descriptor_.schema_version,
                               .bytes = context.source.bytes}},
                .diagnostics = {{.severity = assets::asset_diagnostic_severity::information,
                                 .guid = context.asset.guid,
                                 .category = "material.function",
                                 .message = "Validated Material Function v" +
                                            std::to_string(render::tools::material_function_version)}}};
    }

private:
    assets::asset_cook_processor_descriptor descriptor_;
};

bool instance_value_matches_parameter(std::string_view value_json, render::shader_parameter_type type)
{
    const auto value = json::parse(value_json, nullptr, false);
    if (value.is_discarded()) return false;
    const auto numeric_array = [&](std::size_t count)
    {
        if (!value.is_array() || value.size() != count) return false;
        return std::ranges::all_of(value, [](const json& component) { return component.is_number(); });
    };

    switch (type)
    {
        case render::shader_parameter_type::boolean:
            return value.is_boolean();
        case render::shader_parameter_type::int32:
            return value.is_number_integer();
        case render::shader_parameter_type::uint32:
            return value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>() >= 0);
        case render::shader_parameter_type::float32:
            return value.is_number();
        case render::shader_parameter_type::float2:
            return numeric_array(2);
        case render::shader_parameter_type::float3:
            return numeric_array(3);
        case render::shader_parameter_type::float4:
            return numeric_array(4);
        case render::shader_parameter_type::matrix4x4:
            return numeric_array(16);
        case render::shader_parameter_type::texture_2d:
        case render::shader_parameter_type::texture_cube:
        case render::shader_parameter_type::texture_3d:
            return value.is_string() || (value.is_object() && value.contains("guid") && value["guid"].is_string() &&
                                         value.contains("pathHint") && value["pathHint"].is_string());
        default:
            return false;
    }
}

const assets::asset_snapshot* find_instance_parent(const assets::asset_cook_context& context,
                                                   const render::tools::material_instance_authoring_document& instance)
{
    const auto found = std::ranges::find_if(context.dependencies,
                                            [&](const assets::asset_snapshot& dependency)
                                            {
                                                return dependency.type == assets::asset_types::material &&
                                                       assets::to_string(dependency.guid) == instance.parent.guid;
                                            });
    return found == context.dependencies.end() ? nullptr : &*found;
}

class material_instance_processor final : public assets::asset_cook_processor
{
public:
    material_instance_processor()
    {
        descriptor_.id = assets::cook_processor_ids::material_instance;
        descriptor_.name = "ARC Material Instance";
        descriptor_.schema = assets::artifact_schemas::material_instance;
        descriptor_.version = 2;
        descriptor_.schema_version = render::tools::material_instance_package_version;
        descriptor_.input_types = {assets::asset_types::material_instance};
    }

    const assets::asset_cook_processor_descriptor& descriptor() const noexcept override
    {
        return descriptor_;
    }

    std::string toolchain_fingerprint() const override
    {
        return "arc.material-instance-cooker/" + std::to_string(descriptor_.version) + ";arc-material-instance/" +
               std::to_string(render::tools::material_instance_package_version) + ";arc-material-package/" +
               std::to_string(render::tools::material_package_version) + ";arc-material-function/" +
               std::to_string(render::tools::material_function_version) + ";arc-material-pass-contract/" +
               std::to_string(render::material_pass_contract_version) + ";arc-material-pass-codegen/" +
               std::to_string(render::tools::material_pass_codegen_version) + ";" +
               std::string(compiler_.fingerprint());
    }

    assets::asset_cook_result cook(const assets::asset_cook_context& context) override
    {
        const std::string source(reinterpret_cast<const char*>(context.source.bytes.data()),
                                 context.source.bytes.size());
        auto instance = render::tools::parse_material_instance_authoring_json(source);
        if (!instance) return failure(context, instance.error().message);

        const auto* parent = find_instance_parent(context, instance.value());
        if (!parent)
            return failure(
                context, "Material Instance parent is missing, is not a Material, or does not match the authored GUID");

        auto parent_source = read_text_file(parent->source_path);
        if (!parent_source)
            return failure(context, "Material Instance parent could not be read: " + parent_source.error());

        auto authored = render::tools::parse_material_authoring_json(parent_source.value());
        if (!authored) return failure(context, "Material Instance parent is invalid: " + authored.error().message);

        // Value/resource-only instances must reuse the exact cooked parent program.
        // They never participate in shader specialization or compilation.
        if (instance.value().function_overrides.empty()) return cook_parent_reuse(context, *parent, instance.value());

        std::vector<render::tools::material_function_slot_override> slot_overrides;
        slot_overrides.reserve(instance.value().function_overrides.size());
        for (const auto& override_value : instance.value().function_overrides)
            slot_overrides.push_back(
                {.slot_id = override_value.slot_id, .function_path = override_value.function.path_hint});

        if (authored.value().graph_json.empty())
            return failure(context, "Handwritten Material parents cannot expose Material Function Slots");

        assets::asset_cook_context graph_context = context;
        graph_context.source.source_path = parent->source_path;

        auto functions = material_function_sources(graph_context, parent_source.value());
        if (!functions) return failure(context, functions.error());

        auto compiled_graph =
            render::tools::compile_material_graph_json(authored.value().graph_json, functions.value(), slot_overrides);
        if (!compiled_graph) return failure(context, compiled_graph.error().message);

        if (auto error = validate_overrides(instance.value(), compiled_graph.value().descriptor); !error.empty())
            return failure(context, std::move(error));

        auto evaluator = render::tools::make_graph_material_evaluator(compiled_graph.value());
        if (!evaluator) return failure(context, evaluator.error().message);

        auto parameters = evaluator.value().parameters;
        bool parameter_layout_initialized{};

        auto pass_material = authored_pass_material(authored.value());
        apply_graph_render_features(pass_material, compiled_graph.value().descriptor);

        std::vector<assets::cooked_artifact> artifacts;
        render::material_compiled_program program;
        program.package = {.high = context.asset.guid.high, .low = context.asset.guid.low};

        for (const auto& [pass, virtual_shadows] : material_passes)
        {
            if (!render::material_supports_pass(pass_material, pass)) continue;

            auto generated = render::tools::generate_material_pass_slang(evaluator.value(), pass_material, pass, 0,
                                                                         false, virtual_shadows);
            if (!generated) return failure(context, generated.error().message);

            const std::string pass_label = std::string{pass_name(pass)} + (virtual_shadows ? ".vsm" : "");
            render::shader_compile_request request{
                .source_path = context.source.source_path.string() + "." + pass_label + ".generated.slang",
                .source_override = generated.value().source,
                .entry_point = generated.value().entry_point,
                .profile = "spirv_1_5",
                .library_version = "arc-material-pass/2",
                .domain = render::shader_domain::surface,
                .stage = render::shader_stage::fragment,
                .target = render::shader_target::spirv,
                .optimization = context.target.configuration == assets::cook_configuration::shipping
                                    ? render::shader_optimization::performance
                                    : render::shader_optimization::development,
                .required_passes = {pass},
                .generated_line_nodes = generated.value().generated_line_nodes,
                .generate_debug_information = context.target.configuration != assets::cook_configuration::shipping};

            auto compiled = cache_.compile_or_get(compiler_, request);
            if (!compiled) return failure(context, compile_error_message(compiled.error()));

            for (const auto& [line, node] : request.generated_line_nodes)
                compiled.value().source_map.push_back(
                    {.generated_line = line,
                     .source = {.path = parent->source_path.generic_string(), .line = line, .graph_node_id = node}});
            std::ranges::sort(compiled.value().source_map, {}, &render::shader_source_map_entry::generated_line);
            if (auto error = detail::apply_graph_parameter_layout(parameters, compiled.value().reflection,
                                                                  parameter_layout_initialized);
                !error.empty())
                return failure(context, std::move(error));

            const auto entry_point =
                render::make_shader_entry_point_id(request.entry_point, render::shader_stage::fragment);
            program.passes.push_back({.pass = pass,
                                      .permutation = generated.value().permutation,
                                      .entry_point = entry_point,
                                      .build_hash = compiled.value().build_hash});

            render::shader_package package{.id = program.package,
                                           .generation = {std::max<std::uint64_t>(context.asset.generation, 1)},
                                           .target = render::shader_target::spirv,
                                           .permutation = generated.value().permutation,
                                           .compiled = std::move(compiled).value()};
            auto bytes = render::serialize_shader_package(package);
            if (!bytes) return failure(context, bytes.error().message);
            artifacts.push_back({.name = context.source.source_path.stem().string() + "." + pass_label,
                                 .extension = ".arcshader",
                                 .schema = assets::artifact_schemas::shader,
                                 .schema_version = render::shader_package::current_version,
                                 .bytes = std::move(bytes).value()});
        }

        render::tools::material_package_v4 specialized_material{.compiled = std::move(program),
                                                                .parameters = std::move(parameters),
                                                                .canonical_document_json =
                                                                    authored.value().canonical_json};
        render::tools::material_instance_package_v1 package{.parent_guid = instance.value().parent.guid,
                                                            .function_specialization_key =
                                                                compiled_graph.value().function_specialization_key,
                                                            .material = std::move(specialized_material),
                                                            .canonical_instance_json = instance.value().canonical_json};
        artifacts.push_back({.name = context.source.source_path.stem().string(),
                             .extension = ".arcmatinstc",
                             .schema = descriptor_.schema,
                             .schema_version = descriptor_.schema_version,
                             .bytes = render::tools::serialize_material_instance_package_v1(package)});

        return {.artifacts = std::move(artifacts),
                .diagnostics = {{.severity = assets::asset_diagnostic_severity::information,
                                 .guid = context.asset.guid,
                                 .category = "material.instance",
                                 .message = "Cooked Material Instance specialization " +
                                            std::to_string(package.function_specialization_key)}}};
    }

private:
    static assets::asset_cook_result failure(const assets::asset_cook_context& context, std::string message)
    {
        return {.error = {.code = assets::asset_error_code::import_failed,
                          .guid = context.asset.guid,
                          .path = context.source.source_path,
                          .message = std::move(message)}};
    }

    static std::string validate_overrides(const render::tools::material_instance_authoring_document& instance,
                                          const render::tools::material_graph_descriptor& descriptor)
    {
        for (const auto& override_value : instance.parameter_overrides)
        {
            const auto parameter = std::ranges::find(descriptor.parameters, override_value.parameter_id,
                                                     &render::shader_parameter_descriptor::id);
            if (parameter == descriptor.parameters.end())
                return "Material Instance references a parameter absent from the specialized parent";
            if (!instance_value_matches_parameter(override_value.value_json, parameter->type))
                return "Material Instance parameter override has an incompatible value type";
        }

        for (const auto& function_override : instance.function_overrides)
        {
            const auto slot = std::ranges::find(descriptor.function_slots, function_override.slot_id,
                                                &render::tools::material_function_slot_descriptor::id);
            if (slot == descriptor.function_slots.end()) return "Material Instance references an unknown Function Slot";
            for (const auto& input_override : function_override.input_overrides)
            {
                const auto selected = std::ranges::find(slot->selected_parameters, input_override.pin_id,
                                                        &render::tools::material_function_slot_parameter::pin_id);
                if (selected == slot->selected_parameters.end())
                    return "Material Instance references an input not exposed by the selected Function";
                const auto parameter = std::ranges::find(descriptor.parameters, selected->parameter_id,
                                                         &render::shader_parameter_descriptor::id);
                if (parameter == descriptor.parameters.end() ||
                    !instance_value_matches_parameter(input_override.value_json, parameter->type))
                    return "Material Instance Function input override has an incompatible value type";
            }
        }
        return {};
    }

    assets::asset_cook_result
    cook_parent_reuse(const assets::asset_cook_context& context, const assets::asset_snapshot& parent,
                      const render::tools::material_instance_authoring_document& instance) const
    {
        const auto artifact = std::ranges::find_if(
            context.cooked_dependencies, [&](const assets::cooked_dependency_artifact& value)
            { return value.asset == parent.guid && value.schema == assets::artifact_schemas::material; });
        if (artifact == context.cooked_dependencies.end())
            return failure(context, "Material Instance parent has no cooked Material artifact to reuse");

        auto parent_package = render::tools::deserialize_material_package_v4(artifact->bytes);
        if (!parent_package) return failure(context, parent_package.error().message);

        for (const auto& override_value : instance.parameter_overrides)
        {
            const auto parameter = std::ranges::find(parent_package.value().parameters, override_value.parameter_id,
                                                     &render::shader_parameter_descriptor::id);
            if (parameter == parent_package.value().parameters.end())
                return failure(context, "Material Instance references a parameter absent from its parent");
            if (!instance_value_matches_parameter(override_value.value_json, parameter->type))
                return failure(context, "Material Instance parameter override has an incompatible value type");
        }

        render::tools::material_instance_package_v1 package{.parent_guid = instance.parent.guid,
                                                            .function_specialization_key = 0,
                                                            .material = std::move(parent_package).value(),
                                                            .canonical_instance_json = instance.canonical_json};
        return {.artifacts = {{.name = context.source.source_path.stem().string(),
                               .extension = ".arcmatinstc",
                               .schema = descriptor_.schema,
                               .schema_version = descriptor_.schema_version,
                               .bytes = render::tools::serialize_material_instance_package_v1(package)}}};
    }

    assets::asset_cook_processor_descriptor descriptor_;
    render::tools::slang_shader_compiler compiler_;
    render::shader_library_cache cache_;
};

class material_processor final : public assets::asset_cook_processor
{
public:
    material_processor()
    {
        descriptor_.id = assets::cook_processor_ids::material;
        descriptor_.name = "ARC Material";
        descriptor_.schema = assets::artifact_schemas::material;
        descriptor_.version = 16;
        descriptor_.schema_version = render::tools::material_package_version;
        descriptor_.input_types = {assets::asset_types::material};
    }

    const assets::asset_cook_processor_descriptor& descriptor() const noexcept override
    {
        return descriptor_;
    }

    std::string toolchain_fingerprint() const override
    {
        return "arc.material-cooker/" + std::to_string(descriptor_.version) + ";arc-material-package/" +
               std::to_string(render::tools::material_package_version) + ";arc-material-authoring/" +
               std::to_string(render::tools::material_authoring_version) + ";arc-material-ir/" +
               std::to_string(render::tools::material_ir_version) + ";arc-material-codegen/" +
               std::to_string(render::tools::material_shader_codegen_version) + ";arc-material-function/" +
               std::to_string(render::tools::material_function_version) + ";arc-material-pass-contract/" +
               std::to_string(render::material_pass_contract_version) + ";arc-material-pass-codegen/" +
               std::to_string(render::tools::material_pass_codegen_version) + ";arc-custom-material-shader/" +
               std::to_string(render::tools::custom_material_shader_version) + ";" +
               std::string(compiler_.fingerprint());
    }

    assets::asset_cook_result cook(const assets::asset_cook_context& context) override
    {
        const std::string source(reinterpret_cast<const char*>(context.source.bytes.data()),
                                 context.source.bytes.size());

        auto authored = render::tools::parse_material_authoring_json(source);
        if (!authored)
            return {.error = {.code = assets::asset_error_code::import_failed,
                              .guid = context.asset.guid,
                              .path = context.source.source_path,
                              .message = authored.error().message}};

        std::vector<assets::cooked_artifact> artifacts;
        std::vector<assets::asset_diagnostic> diagnostics;
        render::material_compiled_program program;
        std::vector<render::shader_parameter_descriptor> parameters;
        render::tools::material_evaluator_source evaluator;
        render::cooked_material_texture_manifest texture_manifest;
        texture_manifest.material = {.high = context.asset.guid.high, .low = context.asset.guid.low};
        auto pass_material = authored_pass_material(authored.value());
        bool handwritten{};
        std::filesystem::path custom_shader_path;

        if (!authored.value().graph_json.empty())
        {
            auto functions = material_function_sources(context, source);
            if (!functions)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = functions.error()}};
            auto compiled_graph =
                render::tools::compile_material_graph_json(authored.value().graph_json, functions.value());
            if (!compiled_graph)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = compiled_graph.error().message}};

            apply_graph_render_features(pass_material, compiled_graph.value().descriptor);
            auto texture_bindings = detail::make_material_texture_manifest(
                context.asset.guid, compiled_graph.value().descriptor, context.dependencies);
            if (!texture_bindings)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = texture_bindings.error()}};
            texture_manifest = std::move(texture_bindings).value();
            auto generated_evaluator = render::tools::make_graph_material_evaluator(compiled_graph.value());
            if (!generated_evaluator)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = generated_evaluator.error().message}};
            evaluator = std::move(generated_evaluator).value();
            parameters = evaluator.parameters;
        }
        else
        {
            const auto dependency =
                detail::find_material_shader_dependency(context.dependencies, authored.value().shader_path);
            if (!dependency.dependency)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = "Material Shader '" + authored.value().shader_path +
                                             (dependency.ambiguous ? "' matches multiple shader dependencies"
                                                                   : "' is not a registered shader dependency")}};
            custom_shader_path = dependency.dependency->source_path;
            auto custom_source = read_text_file(custom_shader_path);
            if (!custom_source)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = custom_shader_path,
                                  .message = custom_source.error()}};
            auto custom_evaluator = render::tools::make_custom_material_evaluator(custom_source.value(),
                                                                                  custom_shader_path.generic_string());
            if (!custom_evaluator)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = custom_shader_path,
                                  .message = custom_evaluator.error().message}};
            evaluator = std::move(custom_evaluator).value();
            handwritten = true;
            pass_material.deferred_compatible = false;
            diagnostics.push_back({.severity = assets::asset_diagnostic_severity::information,
                                   .guid = context.asset.guid,
                                   .category = "material.shader",
                                   .message = "Compiled handwritten Material Shader '" + authored.value().shader_path +
                                              "' through Material ABI v" +
                                              std::to_string(render::material_abi_version)});
        }

        program.package = {.high = context.asset.guid.high, .low = context.asset.guid.low};

        // In addition to the authoritative existing pass set, bake a neutral
        // clear-coat normal variant for the future instance-aware Deferred path.
        // Do not publish this alternative into program.passes until runtime variant
        // selection is implemented (otherwise pass lookup becomes ambiguous).
        std::optional<render::tools::material_evaluator_source> neutral_coat_evaluator;
        if (!handwritten && !authored.value().graph_json.empty())
        {
            auto functions = material_function_sources(context, source);
            if (!functions)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = functions.error()}};
            auto graph = render::tools::compile_material_graph_json(authored.value().graph_json, functions.value());
            if (!graph)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = graph.error().message}};
            if (graph_output_connected(graph.value().descriptor,
                                       render::tools::material_surface_output::clear_coat_normal))
            {
                auto neutral = render::tools::make_graph_material_evaluator(graph.value(),
                                                                            {.independent_clear_coat_normal = false});
                if (!neutral)
                    return {.error = {.code = assets::asset_error_code::import_failed,
                                      .guid = context.asset.guid,
                                      .path = context.source.source_path,
                                      .message = neutral.error().message}};
                neutral_coat_evaluator = std::move(neutral).value();
                neutral_coat_evaluator->parameters = parameters;
            }
        }

        bool parameter_layout_initialized{};
        for (const auto& [pass, virtual_shadows] : material_passes)
        {
            if (!render::material_supports_pass(pass_material, pass)) continue;

            auto generated =
                render::tools::generate_material_pass_slang(evaluator, pass_material, pass, 0, false, virtual_shadows);
            if (!generated)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = generated.error().message}};

            const std::string pass_label = std::string(pass_name(pass)) + (virtual_shadows ? ".vsm" : "");
            render::shader_compile_request request{
                .source_path = handwritten
                                   ? custom_shader_path.generic_string()
                                   : context.source.source_path.string() + "." + pass_label + ".generated.slang",
                .source_override = generated.value().source,
                .entry_point = generated.value().entry_point,
                .profile = "spirv_1_5",
                .library_version = handwritten ? "arc-custom-material/1" : "arc-material-pass/2",
                .domain = render::shader_domain::surface,
                .stage = render::shader_stage::fragment,
                .target = render::shader_target::spirv,
                .optimization = context.target.configuration == assets::cook_configuration::shipping
                                    ? render::shader_optimization::performance
                                    : render::shader_optimization::development,
                .required_passes = {pass},
                .generated_line_nodes = generated.value().generated_line_nodes,
                .generate_debug_information = context.target.configuration != assets::cook_configuration::shipping};
            if (handwritten && !custom_shader_path.empty())
                request.include_directories.push_back(custom_shader_path.parent_path());

            auto compiled = cache_.compile_or_get(compiler_, request);
            if (!compiled)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = handwritten ? custom_shader_path : context.source.source_path,
                                  .message = compile_error_message(compiled.error())}};

            if (handwritten)
            {
                if (parameters.empty())
                    parameters = compiled.value().reflection.parameters;
                else if (!same_parameter_layout(parameters, compiled.value().reflection.parameters))
                    return {.error = {.code = assets::asset_error_code::import_failed,
                                      .guid = context.asset.guid,
                                      .path = custom_shader_path,
                                      .message = "Material Shader parameter layout differs between render passes"}};
            }
            else
            {
                for (const auto& [line, node] : request.generated_line_nodes)
                    compiled.value().source_map.push_back(
                        {.generated_line = line,
                         .source = {.path = context.source.source_path.generic_string(),
                                    .line = line,
                                    .graph_node_id = node}});
                std::ranges::sort(compiled.value().source_map, {}, &render::shader_source_map_entry::generated_line);
                if (auto error = detail::apply_graph_parameter_layout(parameters, compiled.value().reflection,
                                                                      parameter_layout_initialized);
                    !error.empty())
                    return {.error = {.code = assets::asset_error_code::import_failed,
                                      .guid = context.asset.guid,
                                      .path = context.source.source_path,
                                      .message = std::move(error)}};
            }

            const auto entry_point =
                render::make_shader_entry_point_id(request.entry_point, render::shader_stage::fragment);
            program.passes.push_back({.pass = pass,
                                      .permutation = generated.value().permutation,
                                      .entry_point = entry_point,
                                      .build_hash = compiled.value().build_hash});

            render::shader_package package{.id = program.package,
                                           .generation = {std::max<std::uint64_t>(context.asset.generation, 1)},
                                           .target = render::shader_target::spirv,
                                           .permutation = generated.value().permutation,
                                           .compiled = std::move(compiled).value()};
            auto bytes = render::serialize_shader_package(package);
            if (!bytes)
                return {.error = {.code = assets::asset_error_code::import_failed,
                                  .guid = context.asset.guid,
                                  .path = context.source.source_path,
                                  .message = bytes.error().message}};
            artifacts.push_back({.name = context.source.source_path.stem().string() + "." + pass_label,
                                 .extension = ".arcshader",
                                 .schema = assets::artifact_schemas::shader,
                                 .schema_version = render::shader_package::current_version,
                                 .bytes = std::move(bytes).value()});
        }
        // Cook neutral passes independently: the default authored material is
        // forward-only, but its neutral variant also needs a G-buffer shader.
        if (neutral_coat_evaluator)
        {
            auto neutral_material = pass_material;
            neutral_material.deferred_compatible = true;
            for (const auto& [pass, virtual_shadows] : material_passes)
            {
                if (!render::material_supports_pass(neutral_material, pass)) continue;
                const std::string pass_label = std::string(pass_name(pass)) + (virtual_shadows ? ".vsm" : "");
                {
                    auto neutral_pass = render::tools::generate_material_pass_slang(
                        *neutral_coat_evaluator, neutral_material, pass, 0, false, virtual_shadows);
                    if (!neutral_pass)
                        return {.error = {.code = assets::asset_error_code::import_failed,
                                          .guid = context.asset.guid,
                                          .path = context.source.source_path,
                                          .message = neutral_pass.error().message}};
                    // Generic evaluator pass composition does not carry the authored graph
                    // variant bit; tag it explicitly before entering the shader cache.
                    auto neutral_key =
                        render::make_material_pass_permutation_key(neutral_material, pass, 0, false, virtual_shadows);
                    neutral_key.independent_clear_coat_normal = false;
                    neutral_pass.value().permutation = render::make_material_pass_permutation_id(neutral_key);

                    render::shader_compile_request neutral_request{
                        .source_path =
                            context.source.source_path.string() + "." + pass_label + ".neutral.generated.slang",
                        .source_override = neutral_pass.value().source,
                        .entry_point = neutral_pass.value().entry_point,
                        .profile = "spirv_1_5",
                        .library_version = "arc-material-pass/2",
                        .domain = render::shader_domain::surface,
                        .stage = render::shader_stage::fragment,
                        .target = render::shader_target::spirv,
                        .optimization = context.target.configuration == assets::cook_configuration::shipping
                                            ? render::shader_optimization::performance
                                            : render::shader_optimization::development,
                        .required_passes = {pass},
                        .generated_line_nodes = neutral_pass.value().generated_line_nodes,
                        .generate_debug_information =
                            context.target.configuration != assets::cook_configuration::shipping};
                    auto neutral_compiled = cache_.compile_or_get(compiler_, neutral_request);
                    if (!neutral_compiled)
                        return {.error = {.code = assets::asset_error_code::import_failed,
                                          .guid = context.asset.guid,
                                          .path = context.source.source_path,
                                          .message = compile_error_message(neutral_compiled.error())}};
                    for (const auto& [line, node] : neutral_request.generated_line_nodes)
                        neutral_compiled.value().source_map.push_back(
                            {.generated_line = line,
                             .source = {.path = context.source.source_path.generic_string(),
                                        .line = line,
                                        .graph_node_id = node}});
                    std::ranges::sort(neutral_compiled.value().source_map, {},
                                      &render::shader_source_map_entry::generated_line);
                    if (auto error = detail::apply_graph_parameter_layout(
                            parameters, neutral_compiled.value().reflection, parameter_layout_initialized);
                        !error.empty())
                        return {.error = {.code = assets::asset_error_code::import_failed,
                                          .guid = context.asset.guid,
                                          .path = context.source.source_path,
                                          .message = std::move(error)}};
                    render::shader_package neutral_package{
                        .id = program.package,
                        .generation = {std::max<std::uint64_t>(context.asset.generation, 1)},
                        .target = render::shader_target::spirv,
                        .permutation = neutral_pass.value().permutation,
                        .compiled = std::move(neutral_compiled).value()};
                    auto neutral_bytes = render::serialize_shader_package(neutral_package);
                    if (!neutral_bytes)
                        return {.error = {.code = assets::asset_error_code::import_failed,
                                          .guid = context.asset.guid,
                                          .path = context.source.source_path,
                                          .message = neutral_bytes.error().message}};
                    artifacts.push_back(
                        {.name = context.source.source_path.stem().string() + "." + pass_label + ".coat-neutral",
                         .extension = ".arcshader",
                         .schema = assets::artifact_schemas::shader,
                         .schema_version = render::shader_package::current_version,
                         .bytes = std::move(neutral_bytes).value()});
                }
            }
        }

        render::tools::material_package_v4 material_package{.compiled = std::move(program),
                                                            .parameters = std::move(parameters),
                                                            .canonical_document_json = authored.value().canonical_json};
        auto texture_bytes = render::encode_cooked_material_texture_manifest(texture_manifest);
        if (!texture_bytes)
            return {.error = {.code = assets::asset_error_code::import_failed,
                              .guid = context.asset.guid,
                              .path = context.source.source_path,
                              .message = texture_bytes.error()}};
        artifacts.push_back({.name = context.source.source_path.stem().string(),
                             .extension = ".arcmattex",
                             .schema = assets::artifact_schemas::material_textures,
                             .schema_version = 1,
                             .bytes = std::move(texture_bytes).value()});

        auto material_bytes = render::tools::serialize_material_package_v4(material_package);
        artifacts.push_back({.name = context.source.source_path.stem().string(),
                             .extension = ".arcmatc",
                             .schema = descriptor_.schema,
                             .schema_version = descriptor_.schema_version,
                             .bytes = std::move(material_bytes)});
        return {.artifacts = std::move(artifacts), .diagnostics = std::move(diagnostics)};
    }

private:
    assets::asset_cook_processor_descriptor descriptor_;
    render::tools::slang_shader_compiler compiler_;
    render::shader_library_cache cache_;
};

} // namespace

std::unique_ptr<assets::asset_cook_processor> make_material_processor()
{
    return std::make_unique<material_processor>();
}

std::unique_ptr<assets::asset_cook_processor> make_material_function_processor()
{
    return std::make_unique<material_function_processor>();
}

std::unique_ptr<assets::asset_cook_processor> make_material_instance_processor()
{
    return std::make_unique<material_instance_processor>();
}

} // namespace arc::tools
