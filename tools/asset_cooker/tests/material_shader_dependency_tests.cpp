#include "../material_shader_dependency.h"
#include "../material_texture_manifest.h"
#include "../material_parameter_layout.h"
#include <arc/render_tools/render_tools.h>

#include <catch2/catch_test_macros.hpp>

#include <string_view>
#include <vector>
#include <algorithm>

TEST_CASE("Cooked graph parameters use compiled offsets and exclude resource slots")
{
    using namespace arc::render;
    const auto graph = tools::compile_material_graph_json(R"({"version":1,"nodes":[
      {"id":"color","type":"vector3","values":{"value":[0.2,0.4,0.8]},"parameter":{"exposed":true,"name":"Tint"}},
      {"id":"uv","type":"vector2","values":{"value":[0.25,0.75]},"parameter":{"exposed":true,"name":"UV"}},
      {"id":"texture","type":"textureSample2D","values":{},"parameter":{"exposed":true,"name":"Texture"}},
      {"id":"mix","type":"multiply","values":{}},
      {"id":"out","type":"output","values":{}}],"connections":[
      {"from":{"nodeId":"uv","pin":"value"},"to":{"nodeId":"texture","pin":"uv"}},
      {"from":{"nodeId":"texture","pin":"rgb"},"to":{"nodeId":"mix","pin":"a"}},
      {"from":{"nodeId":"color","pin":"value"},"to":{"nodeId":"mix","pin":"b"}},
      {"from":{"nodeId":"mix","pin":"result"},"to":{"nodeId":"out","pin":"baseColor"}}]})");
    REQUIRE(graph);
    const auto evaluator = tools::make_graph_material_evaluator(graph.value());
    REQUIRE(evaluator);
    tools::slang_shader_compiler compiler;
    if (!compiler.available()) SKIP("Pinned Slang is required for executable cooker layout coverage");
    auto parameters = evaluator.value().parameters;
    bool initialized{};
    for (const auto pass : {material_pass::forward, material_pass::gbuffer, material_pass::depth})
    {
        const auto source = tools::generate_material_pass_slang(evaluator.value(), {}, pass);
        REQUIRE(source);
        auto compiled = compiler.compile({.source_path = "cooker-layout.generated.slang",
                                          .source_override = source.value().source,
                                          .entry_point = "main",
                                          .profile = "spirv_1_5",
                                          .domain = shader_domain::surface,
                                          .stage = shader_stage::fragment,
                                          .target = shader_target::spirv,
                                          .required_passes = {pass}});
        REQUIRE(compiled);
        const auto original = compiled.value().reflection;
        const auto error =
            arc::tools::detail::apply_graph_parameter_layout(parameters, compiled.value().reflection, initialized);
        INFO(error);
        REQUIRE(error.empty());
        for (const auto& p : parameters)
        {
            if (p.type == shader_parameter_type::texture_2d)
            {
                CHECK(p.size == 0);
                CHECK(p.default_value.empty());
                continue;
            }
            const auto field =
                std::ranges::find(original.parameters, "arc_param_" + std::to_string(p.id.representation()),
                                  &shader_parameter_descriptor::name);
            if (field != original.parameters.end())
            {
                CHECK(p.offset == field->offset);
                CHECK(p.size == field->size);
            }
            CHECK_FALSE(p.default_value.empty());
        }
        if (pass == material_pass::forward)
        {
            auto corrupt = original;
            REQUIRE_FALSE(corrupt.parameters.empty());
            corrupt.parameters.front().offset += 16;
            CHECK_FALSE(arc::tools::detail::apply_graph_parameter_layout(parameters, corrupt, initialized).empty());
        }
    }
}

namespace
{
arc::assets::asset_snapshot shader(std::string_view path)
{
    arc::assets::asset_snapshot asset;
    asset.type = arc::assets::asset_types::shader;
    asset.source_path = path;
    return asset;
}
} // namespace

TEST_CASE("Material Shader dependency resolution uses the authored path")
{
    const std::vector dependencies{shader("assets/Shaders/other.slang"), shader("assets/Shaders/custom.slang")};
    const auto result = arc::tools::detail::find_material_shader_dependency(dependencies, "Shaders/custom.slang");
    REQUIRE_FALSE(result.ambiguous);
    REQUIRE(result.dependency == &dependencies[1]);

    const auto prefixed =
        arc::tools::detail::find_material_shader_dependency(dependencies, "assets/Shaders/custom.slang");
    REQUIRE_FALSE(prefixed.ambiguous);
    REQUIRE(prefixed.dependency == &dependencies[1]);
}

TEST_CASE("Material Shader missing dependency cannot fall back to an unrelated shader")
{
    auto unrelated = shader("assets/Shaders/other.slang");
    auto non_shader = shader("assets/Shaders/custom.slang");
    non_shader.type = arc::assets::asset_types::texture_2d;
    const std::vector dependencies{unrelated, non_shader};
    const auto result = arc::tools::detail::find_material_shader_dependency(dependencies, "Shaders/custom.slang");
    REQUIRE_FALSE(result.ambiguous);
    REQUIRE(result.dependency == nullptr);
}

TEST_CASE("Material Shader duplicate suffixes fail instead of depending on registration order")
{
    const std::vector dependencies{
        shader("project-a/assets/Shaders/custom.slang"),
        shader("project-b/assets/Shaders/custom.slang"),
    };
    const auto first = arc::tools::detail::find_material_shader_dependency(dependencies, "Shaders/custom.slang");
    REQUIRE(first.ambiguous);
    REQUIRE(first.dependency == nullptr);

    const std::vector reversed{dependencies[1], dependencies[0]};
    const auto second = arc::tools::detail::find_material_shader_dependency(reversed, "Shaders/custom.slang");
    REQUIRE(second.ambiguous);
    REQUIRE(second.dependency == nullptr);
}

TEST_CASE("Material Shader exact path wins over a suffix match")
{
    const std::vector dependencies{shader("other/assets/Shaders/custom.slang"), shader("Shaders/custom.slang")};
    const auto result = arc::tools::detail::find_material_shader_dependency(dependencies, "Shaders/custom.slang");
    REQUIRE_FALSE(result.ambiguous);
    REQUIRE(result.dependency == &dependencies[1]);
}

TEST_CASE("Material Shader duplicate exact paths are ambiguous")
{
    const std::vector dependencies{shader("Shaders/custom.slang"), shader("Shaders/custom.slang")};
    const auto result = arc::tools::detail::find_material_shader_dependency(dependencies, "Shaders/custom.slang");
    REQUIRE(result.ambiguous);
    REQUIRE(result.dependency == nullptr);
}

TEST_CASE("Material texture bindings map compiler-assigned slots to exact registered asset GUIDs")
{
    arc::render::tools::material_graph_descriptor graph;
    arc::render::tools::material_texture_binding albedo_binding;
    albedo_binding.node_id = "albedo";
    albedo_binding.slot = 0;
    albedo_binding.type = arc::render::shader_parameter_type::texture_2d;
    albedo_binding.dimension_slot = 0;
    albedo_binding.default_source = "Textures/albedo.png";
    graph.textures.push_back(albedo_binding);

    arc::render::tools::material_texture_binding normal_binding;
    normal_binding.node_id = "normal";
    normal_binding.slot = 1;
    normal_binding.type = arc::render::shader_parameter_type::texture_2d;
    normal_binding.dimension_slot = 1;
    normal_binding.default_source = "Textures/normal.png";
    graph.textures.push_back(normal_binding);

    arc::render::tools::material_texture_binding unbound;
    unbound.node_id = "unbound";
    unbound.slot = 2;
    unbound.type = arc::render::shader_parameter_type::texture_2d;
    unbound.dimension_slot = 2;
    graph.textures.push_back(unbound);
    auto albedo = shader("project/assets/Textures/albedo.png");
    albedo.type = arc::assets::asset_types::texture_2d;
    albedo.guid = {1, 2};
    auto normal = shader("project/assets/Textures/normal.png");
    normal.type = arc::assets::asset_types::texture_2d;
    normal.guid = {3, 4};
    const std::vector dependencies{normal, albedo};
    const auto manifest = arc::tools::detail::make_material_texture_manifest({9, 10}, graph, dependencies);
    REQUIRE(manifest);
    REQUIRE(manifest.value().textures.size() == 3);
    CHECK(manifest.value().textures[0].asset == albedo.guid);
    CHECK(manifest.value().textures[1].asset == normal.guid);
    CHECK_FALSE(manifest.value().textures[2].asset.valid());

    const std::vector ambiguous{albedo, albedo, normal};
    CHECK_FALSE(arc::tools::detail::make_material_texture_manifest({9, 10}, graph, ambiguous));
    const std::vector missing{normal};
    CHECK_FALSE(arc::tools::detail::make_material_texture_manifest({9, 10}, graph, missing));
}
