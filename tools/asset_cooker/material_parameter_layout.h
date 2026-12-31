#pragma once

#include <arc/render/shader.h>

#include <algorithm>
#include <string>
#include <vector>

namespace arc::tools::detail
{
// Authored IDs/defaults describe the material; Slang owns the executable buffer
// layout. Resource parameters remain addressable by instances but occupy no
// uniform bytes. Passes that do not evaluate the graph reuse the same contract.
inline std::string apply_graph_parameter_layout(std::vector<render::shader_parameter_descriptor>& parameters,
                                                render::shader_reflection& reflection, bool& initialized)
{
    using type = render::shader_parameter_type;
    const bool has_buffer = std::ranges::any_of(reflection.resources, [](const auto& resource)
                                                { return resource.name == "arcMaterialParameters"; });
    auto resolved = parameters;
    std::uint32_t block_size{};
    for (auto& parameter : resolved)
    {
        if (parameter.type == type::texture_2d || parameter.type == type::texture_cube ||
            parameter.type == type::texture_3d || parameter.type == type::sampler)
        {
            parameter.offset = parameter.size = 0;
            parameter.default_value.clear();
            continue;
        }
        if (has_buffer)
        {
            const auto name = "arc_param_" + std::to_string(parameter.id.representation());
            const auto found =
                std::ranges::find(reflection.parameters, name, &render::shader_parameter_descriptor::name);
            if (found == reflection.parameters.end() || found->type != parameter.type ||
                found->size < parameter.default_value.size())
                return "Compiled material parameter is missing or incompatible: " + parameter.name;
            if (initialized && (parameter.offset != found->offset || parameter.size != found->size))
                return "Compiled material parameter layout differs between passes: " + parameter.name;
            parameter.offset = found->offset;
            parameter.size = found->size;
        }
        else if (!initialized)
            return "Compile an evaluating material pass before a pass without material parameters";
        block_size = std::max(block_size, parameter.offset + parameter.size);
    }
    parameters = std::move(resolved);
    reflection.parameters = parameters;
    reflection.parameter_block_size = block_size;
    initialized = true;
    return {};
}
} // namespace arc::tools::detail
