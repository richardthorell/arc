#include <arc/render_tools/render_tools.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <set>
#include <string>
#include <string_view>

TEST_CASE("Material IR codegen deterministically implements the full material ABI")
{
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"material-output","type":"output","values":{}},
        {"id":"z-texture","type":"textureSample","values":{}},
        {"id":"a-texture","type":"textureSample","values":{}},
        {"id":"clock","type":"time","values":{}},
        {"id":"tint","type":"vector3","values":{"value":[0.2,0.4,0.8]},
         "parameter":{"exposed":true,"name":"Tint"}},
        {"id":"tinted","type":"multiply","values":{}},
        {"id":"clear-coat","type":"constant","values":{"value":0.35}},
        {"id":"transmission","type":"constant","values":{"value":0.2}}
      ],
      "connections":[
        {"id":"1","from":{"nodeId":"z-texture","pin":"rgb"},
         "to":{"nodeId":"tinted","pin":"a"}},
        {"id":"2","from":{"nodeId":"tint","pin":"value"},
         "to":{"nodeId":"tinted","pin":"b"}},
        {"id":"3","from":{"nodeId":"tinted","pin":"result"},
         "to":{"nodeId":"material-output","pin":"baseColor"}},
        {"id":"4","from":{"nodeId":"a-texture","pin":"rgb"},
         "to":{"nodeId":"material-output","pin":"emissive"}},
        {"id":"5","from":{"nodeId":"clock","pin":"time"},
         "to":{"nodeId":"material-output","pin":"metallic"}},
        {"id":"6","from":{"nodeId":"clear-coat","pin":"value"},
         "to":{"nodeId":"material-output","pin":"clearCoat"}},
        {"id":"7","from":{"nodeId":"transmission","pin":"value"},
         "to":{"nodeId":"material-output","pin":"transmission"}}
      ]
    })";

    const auto compilation = arc::render::tools::compile_material_graph_json(graph);
    REQUIRE(compilation);
    REQUIRE(compilation.value().descriptor.outputs.size() == 24);
    const auto first = arc::render::tools::generate_material_slang(compilation.value());
    const auto second = arc::render::tools::generate_material_slang(compilation.value());
    REQUIRE(first);
    REQUIRE(second);
    REQUIRE(first.value().source == second.value().source);
    REQUIRE(first.value().generated_line_nodes == second.value().generated_line_nodes);

    const auto& source = first.value().source;
    REQUIRE(source.find("ARC_MATERIAL_ABI_VERSION = 2") != std::string::npos);
    REQUIRE(source.find("float4 arcSampleTexture2D") != std::string::npos);
    REQUIRE(source.find("ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input)") != std::string::npos);
    REQUIRE(source.find("surface.clearCoatNormalWS = surface.normalWS") != std::string::npos);
    REQUIRE(source.find("surface.clearCoatRoughness = 0.1") != std::string::npos);
    REQUIRE(source.find("surface.ambientOcclusion") != std::string::npos);
    REQUIRE(source.find("surface.emissiveRadiance") != std::string::npos);
    REQUIRE(source.find("surface.clearCoat = arc_node_clear_coat_value") != std::string::npos);
    REQUIRE(source.find("surface.transmission = arc_node_transmission_value") != std::string::npos);
    REQUIRE(source.find("arcFrame.timeSeconds") != std::string::npos);
    REQUIRE(source.find("ConstantBuffer<ArcMaterialParameters> arcMaterialParameters;") != std::string::npos);
    REQUIRE(source.find("ConstantBuffer<ArcFrame> arcFrame;") != std::string::npos);
    REQUIRE(source.find("ParameterBlock<ArcMaterialParameters>") == std::string::npos);
    REQUIRE(source.find("ParameterBlock<ArcFrame>") == std::string::npos);
    REQUIRE(source.find("Texture2D<float4> arcMaterialTextures2D[2];") != std::string::npos);
    REQUIRE(source.find("float3 arc_node_a_texture_rgb = arcSampleTexture2D(arcMaterialTextures2D[0]") !=
            std::string::npos);
    REQUIRE(source.find("float3 arc_node_z_texture_rgb = arcSampleTexture2D(arcMaterialTextures2D[1]") !=
            std::string::npos);
    REQUIRE(source.find("float3 arc_node_tinted_result =") != std::string::npos);
    REQUIRE(source.find("float arc_node_clock_time = arcFrame.timeSeconds") != std::string::npos);
    REQUIRE(source.find("input.uv0") != std::string::npos);

    REQUIRE(first.value().parameters.size() == compilation.value().descriptor.parameters.size());
    REQUIRE(first.value().parameters.front().id == compilation.value().descriptor.parameters.front().id);
    REQUIRE(first.value().generated_line_nodes.size() == 7);
    REQUIRE(std::ranges::any_of(first.value().generated_line_nodes,
                                [](const auto& entry) { return entry.second == "a-texture"; }));
    REQUIRE(std::ranges::any_of(first.value().generated_line_nodes,
                                [](const auto& entry) { return entry.second == "z-texture"; }));
}

TEST_CASE("Material IR codegen transforms tangent-space normal maps into world space")
{
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"normal-texture","type":"textureSample2D","values":{"semantic":"normal"}},
        {"id":"normal-map","type":"normalMap","values":{"strength":1.0}}
      ],
      "connections":[
        {"id":"1","from":{"nodeId":"normal-texture","pin":"rgb"},
         "to":{"nodeId":"normal-map","pin":"texture"}},
        {"id":"2","from":{"nodeId":"normal-map","pin":"normal"},
         "to":{"nodeId":"out","pin":"normal"}}
      ]
    })";

    const auto compilation = arc::render::tools::compile_material_graph_json(graph);
    REQUIRE(compilation);
    const auto generated = arc::render::tools::generate_material_slang(compilation.value());
    REQUIRE(generated);
    REQUIRE(generated.value().source.find("float3 arcNormalMapToWorld") != std::string::npos);
    REQUIRE(generated.value().source.find("arcNormalMapToWorld(") != std::string::npos);
    REQUIRE(generated.value().source.find("surface.normalWS = arc_node_normal_map_normal") != std::string::npos);
}

TEST_CASE("Two-channel normal maps reconstruct positive Z instead of reading the absent BC5 blue channel")
{
    const auto graph = [](std::string_view encoding)
    {
        return std::string{R"({"version":1,"nodes":[
            {"id":"out","type":"output","values":{}},
            {"id":"normal","type":"normalMap","values":{"encoding":)"} +
               std::string(encoding) +
               R"(}}],"connections":[{"from":{"nodeId":"normal","pin":"normal"},
            "to":{"nodeId":"out","pin":"normal"}}]})";
    };
    const auto xy = arc::render::tools::compile_material_graph_json(graph("\"xy\""));
    REQUIRE(xy);
    const auto generated = arc::render::tools::generate_material_slang(xy.value());
    REQUIRE(generated);
    CHECK(generated.value().source.find("arcDecodeNormalXY((float3(0.5,0.5,1.0)).xy)") != std::string::npos);
    CHECK(generated.value().source.find("sqrt(max(0.0, 1.0 - dot(xy, xy)))") != std::string::npos);
    const auto rgb = arc::render::tools::compile_material_graph_json(graph("\"rgb\""));
    REQUIRE(rgb);
    const auto rgb_generated = arc::render::tools::generate_material_slang(rgb.value());
    REQUIRE(rgb_generated);
    CHECK(rgb_generated.value().source.find("float3(0.5,0.5,1.0)*2.0-1.0") != std::string::npos);
    CHECK_FALSE(arc::render::tools::compile_material_graph_json(graph("\"invalid\"")));
    CHECK_FALSE(arc::render::tools::compile_material_graph_json(graph("42")));
}

TEST_CASE("Material IR generated source compiles with the pinned Slang toolchain")
{
    arc::render::tools::slang_shader_compiler compiler;
    if (!compiler.available())
    {
        SUCCEED("Pinned slangc is optional for this unit test environment");
        return;
    }

    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"base-color","type":"textureSample","values":{}},
        {"id":"roughness","type":"constant","values":{"value":0.35},
         "parameter":{"exposed":true,"name":"Roughness"}},
        {"id":"clock","type":"time","values":{}},
        {"id":"material-output","type":"output","values":{}}
      ],
      "connections":[
        {"id":"1","from":{"nodeId":"base-color","pin":"rgb"},
         "to":{"nodeId":"material-output","pin":"baseColor"}},
        {"id":"2","from":{"nodeId":"roughness","pin":"value"},
         "to":{"nodeId":"material-output","pin":"roughness"}},
        {"id":"3","from":{"nodeId":"clock","pin":"time"},
         "to":{"nodeId":"material-output","pin":"metallic"}}
      ]
    })";

    const auto compilation = arc::render::tools::compile_material_graph_json(graph);
    REQUIRE(compilation);
    const auto generated = arc::render::tools::generate_material_slang(compilation.value());
    REQUIRE(generated);

    arc::render::shader_compile_request request{.source_path = "material_codegen_test.generated.slang",
                                                .source_override = generated.value().source,
                                                .entry_point = "main",
                                                .profile = "spirv_1_5",
                                                .domain = arc::render::shader_domain::surface,
                                                .stage = arc::render::shader_stage::fragment,
                                                .target = arc::render::shader_target::spirv,
                                                .optimization = arc::render::shader_optimization::development,
                                                .generated_line_nodes = generated.value().generated_line_nodes};
    const auto result = compiler.compile(request);
    if (!result)
    {
        std::string failure = result.error().message;
        for (const auto& diagnostic : result.error().diagnostics)
        {
            failure += "\n" + diagnostic.location.path + ':' + std::to_string(diagnostic.location.line) + ':' +
                       std::to_string(diagnostic.location.column) + ' ' + diagnostic.message;
        }
        FAIL(failure);
    }
    REQUIRE_FALSE(result.value().bytecode.empty());

    const auto find_resource = [&](std::string_view name)
    {
        return std::ranges::find_if(result.value().reflection.resources,
                                    [name](const arc::render::shader_resource_descriptor& resource)
                                    { return resource.name == name; });
    };
    const auto texture = find_resource("arcMaterialTextures2D");
    REQUIRE(texture != result.value().reflection.resources.end());
    REQUIRE(texture->kind == arc::render::shader_resource_kind::sampled_texture);
    REQUIRE(texture->count == 1);

    const auto sampler = find_resource("arcMaterialSampler");
    REQUIRE(sampler != result.value().reflection.resources.end());
    REQUIRE(sampler->kind == arc::render::shader_resource_kind::sampler);

    const auto parameters = find_resource("arcMaterialParameters");
    REQUIRE(parameters != result.value().reflection.resources.end());
    REQUIRE(parameters->kind == arc::render::shader_resource_kind::constant_buffer);

    const auto frame = find_resource("arcFrame");
    REQUIRE(frame != result.value().reflection.resources.end());
    REQUIRE(frame->kind == arc::render::shader_resource_kind::constant_buffer);

    std::set<std::pair<std::uint32_t, std::uint32_t>> descriptor_bindings;
    for (const auto& resource : result.value().reflection.resources)
    {
        REQUIRE(resource.set == 0);
        REQUIRE(descriptor_bindings.emplace(resource.set, resource.binding).second);
    }
    REQUIRE(descriptor_bindings.size() == result.value().reflection.resources.size());
}

TEST_CASE("Material IR codegen reads authored intrinsics from ArcSurfaceInput")
{
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"position","type":"worldPosition","values":{}},
        {"id":"normal","type":"worldNormal","values":{}},
        {"id":"color","type":"vertexColor","values":{}}
      ],
      "connections":[
        {"id":"1","from":{"nodeId":"position","pin":"position"},"to":{"nodeId":"out","pin":"baseColor"}},
        {"id":"2","from":{"nodeId":"normal","pin":"normal"},"to":{"nodeId":"out","pin":"emissive"}},
        {"id":"3","from":{"nodeId":"color","pin":"rgb"},"to":{"nodeId":"out","pin":"subsurfaceColor"}}
      ]
    })";

    const auto compilation = arc::render::tools::compile_material_graph_json(graph);
    REQUIRE(compilation);
    const auto generated = arc::render::tools::generate_material_slang(compilation.value());
    REQUIRE(generated);

    const auto& source = generated.value().source;
    CHECK(source.find("float3 arc_node_position_position = input.positionWS;") != std::string::npos);
    CHECK(source.find("float3 arc_node_normal_normal = input.normalWS;") != std::string::npos);
    CHECK(source.find("float3 arc_node_color_rgb = input.vertexColor.rgb;") != std::string::npos);
    CHECK(source.find("surface.baseColor = arc_node_position_position;") != std::string::npos);
    CHECK(source.find("surface.emissiveRadiance = arc_node_normal_normal;") != std::string::npos);
    CHECK(source.find("surface.subsurfaceColor = arc_node_color_rgb;") != std::string::npos);
}

TEST_CASE("Material IR codegen supports intrinsic components and dot products")
{
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"position","type":"worldPosition","values":{}},
        {"id":"normal","type":"worldNormal","values":{}},
        {"id":"dot","type":"dot","values":{}}
      ],
      "connections":[
        {"id":"1","from":{"nodeId":"position","pin":"position"},"to":{"nodeId":"dot","pin":"a"}},
        {"id":"2","from":{"nodeId":"normal","pin":"normal"},"to":{"nodeId":"dot","pin":"b"}},
        {"id":"3","from":{"nodeId":"dot","pin":"result"},"to":{"nodeId":"out","pin":"roughness"}},
        {"id":"4","from":{"nodeId":"position","pin":"x"},"to":{"nodeId":"out","pin":"metallic"}}
      ]
    })";

    const auto compilation = arc::render::tools::compile_material_graph_json(graph);
    REQUIRE(compilation);
    const auto generated = arc::render::tools::generate_material_slang(compilation.value());
    REQUIRE(generated);

    const auto& source = generated.value().source;
    CHECK(source.find("float arc_node_position_x = input.positionWS.x;") != std::string::npos);
    CHECK(source.find("dot(") != std::string::npos);
    CHECK(source.find("float arc_node_dot_result") != std::string::npos);
}

TEST_CASE("Material shader codegen rejects incompatible IR or ABI versions")
{
    arc::render::tools::material_graph_compilation compilation;
    compilation.ir.version = arc::render::tools::material_ir_version + 1;
    const auto bad_ir = arc::render::tools::generate_material_slang(compilation);
    REQUIRE_FALSE(bad_ir);
    REQUIRE(bad_ir.error().code == arc::render::shader_compile_error_code::validation_failed);

    compilation.ir.version = arc::render::tools::material_ir_version;
    compilation.descriptor.material_abi = arc::render::material_abi_version + 1;
    const auto bad_abi = arc::render::tools::generate_material_slang(compilation);
    REQUIRE_FALSE(bad_abi);
    REQUIRE(bad_abi.error().code == arc::render::shader_compile_error_code::validation_failed);
}

TEST_CASE("Material IR codegen emits typed texture sampling resources")
{
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"tex2d","type":"textureSample","values":{"dimension":"2d"}},
        {"id":"cube","type":"textureSample","values":{"dimension":"cube"}},
        {"id":"volume","type":"textureSample","values":{"dimension":"3d"}},
        {"id":"direction","type":"vector3","values":{"value":[0,0,1]}},
        {"id":"uvw","type":"vector3","values":{"value":[0.5,0.5,0.5]}}
      ],
      "connections":[
        {"id":"1","from":{"nodeId":"tex2d","pin":"rgb"},"to":{"nodeId":"out","pin":"baseColor"}},
        {"id":"2","from":{"nodeId":"direction","pin":"value"},"to":{"nodeId":"cube","pin":"uv"}},
        {"id":"3","from":{"nodeId":"cube","pin":"rgb"},"to":{"nodeId":"out","pin":"emissive"}},
        {"id":"4","from":{"nodeId":"uvw","pin":"value"},"to":{"nodeId":"volume","pin":"uv"}},
        {"id":"5","from":{"nodeId":"volume","pin":"r"},"to":{"nodeId":"out","pin":"roughness"}}
      ]
    })";

    const auto compilation = arc::render::tools::compile_material_graph_json(graph);
    REQUIRE(compilation);
    const auto generated = arc::render::tools::generate_material_slang(compilation.value());
    REQUIRE(generated);
    const auto& source = generated.value().source;
    REQUIRE(source.find("Texture2D<float4> arcMaterialTextures2D[1];") != std::string::npos);
    REQUIRE(source.find("TextureCube<float4> arcMaterialTexturesCube[1];") != std::string::npos);
    REQUIRE(source.find("Texture3D<float4> arcMaterialTextures3D[1];") != std::string::npos);
    REQUIRE(source.find("arcSampleTextureCube(arcMaterialTexturesCube[0]") != std::string::npos);
    REQUIRE(source.find("arcSampleTexture3D(arcMaterialTextures3D[0]") != std::string::npos);
}

TEST_CASE("Material shader codegen specializes neutral and independent clear-coat normal outputs")
{
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"coat","type":"vector3","values":{"value":[0.0,1.0,0.0]}}
      ],
      "connections":[
        {"id":"coat-out","from":{"nodeId":"coat","pin":"value"},
         "to":{"nodeId":"out","pin":"clearCoatNormal"}}
      ]
    })";
    const auto compiled = arc::render::tools::compile_material_graph_json(graph);
    REQUIRE(compiled);
    const auto active =
        arc::render::tools::generate_material_slang(compiled.value(), {.independent_clear_coat_normal = true});
    const auto neutral =
        arc::render::tools::generate_material_slang(compiled.value(), {.independent_clear_coat_normal = false});
    REQUIRE(active);
    REQUIRE(neutral);
    REQUIRE(active.value().source.find("surface.clearCoatNormalWS = arc_node_coat_value;") != std::string::npos);
    REQUIRE(neutral.value().source.find("surface.clearCoatNormalWS = arc_node_coat_value;") == std::string::npos);
    REQUIRE(neutral.value().source.find("surface.clearCoatNormalWS = surface.normalWS;") != std::string::npos);
    REQUIRE(active.value().source != neutral.value().source);
}

TEST_CASE("Coat normal specialization uses native texture identity and explicit instance binding state")
{
    using namespace arc::render;
    using namespace arc::render::tools;
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"coat","type":"normalMap","values":{}},
        {"id":"texture","type":"textureSample2D","values":{"texture":"","semantic":"normal"},
         "parameter":{"exposed":true,"name":"Arbitrary texture"}},
        {"id":"weight","type":"constant","values":{"value":0},
         "parameter":{"exposed":true,"name":"Arbitrary weight"}}
      ],
      "connections":[
        {"id":"a","from":{"nodeId":"texture","pin":"rgb"},"to":{"nodeId":"coat","pin":"texture"}},
        {"id":"b","from":{"nodeId":"coat","pin":"normal"},"to":{"nodeId":"out","pin":"clearCoatNormal"}},
        {"id":"c","from":{"nodeId":"weight","pin":"value"},"to":{"nodeId":"out","pin":"clearCoat"}}
      ]
    })";
    auto compiled = compile_material_graph_json(graph);
    REQUIRE(compiled);
    auto& compilation = compiled.value();
    REQUIRE(compilation.descriptor.textures.size() == 1);
    auto& texture = compilation.descriptor.textures.front();
    REQUIRE(texture.parameter_id.valid());
    REQUIRE_FALSE(resolve_material_shader_codegen_options(compilation).independent_clear_coat_normal);

    const std::array bound{material_texture_binding_state{texture.parameter_id, true}};
    const std::array cleared{material_texture_binding_state{texture.parameter_id, false}};
    // A zero, dynamically editable coat weight cannot remove the normal permutation.
    REQUIRE(resolve_material_shader_codegen_options(compilation, bound).independent_clear_coat_normal);
    texture.default_source = "textures/coat.png";
    REQUIRE(resolve_material_shader_codegen_options(compilation).independent_clear_coat_normal);
    REQUIRE_FALSE(resolve_material_shader_codegen_options(compilation, cleared).independent_clear_coat_normal);
    REQUIRE(resolve_material_shader_codegen_options(compilation).independent_clear_coat_normal);

    const auto neutral =
        generate_material_slang(compilation, resolve_material_shader_codegen_options(compilation, cleared));
    const auto active =
        generate_material_slang(compilation, resolve_material_shader_codegen_options(compilation, bound));
    REQUIRE(neutral);
    REQUIRE(active);
    REQUIRE(neutral.value().source.find("arc_node_coat_normal") == std::string::npos);
    REQUIRE(active.value().source.find("arc_node_coat_normal") != std::string::npos);
    REQUIRE(neutral.value().parameters.size() == active.value().parameters.size());
    for (std::size_t index = 0; index < neutral.value().parameters.size(); ++index)
        REQUIRE(neutral.value().parameters[index].id == active.value().parameters[index].id);

    SECTION("Unknown authored expressions remain independent")
    {
        auto& output = *std::ranges::find(compilation.descriptor.outputs, material_surface_output::clear_coat_normal,
                                          &material_surface_output_binding::output);
        output.source_node = "weight";
        REQUIRE(resolve_material_shader_codegen_options(compilation, cleared).independent_clear_coat_normal);
    }
    SECTION("Missing output inherits the evaluated base normal")
    {
        auto& output = *std::ranges::find(compilation.descriptor.outputs, material_surface_output::clear_coat_normal,
                                          &material_surface_output_binding::output);
        output.connected = false;
        REQUIRE_FALSE(resolve_material_shader_codegen_options(compilation, bound).independent_clear_coat_normal);
    }
    SECTION("Unconnected normal-map input is neutral")
    {
        std::erase_if(compilation.ir.connections, [](const auto& edge) { return edge.target_node == "coat"; });
        REQUIRE_FALSE(resolve_material_shader_codegen_options(compilation, bound).independent_clear_coat_normal);
    }
    SECTION("Empty color textures do not have a neutral normal fallback")
    {
        texture.semantic = texture_semantic::generic_color;
        REQUIRE(resolve_material_shader_codegen_options(compilation, cleared).independent_clear_coat_normal);
    }
    SECTION("Neutral specialization retains nodes also used by the base normal")
    {
        auto& base = *std::ranges::find(compilation.descriptor.outputs, material_surface_output::normal,
                                        &material_surface_output_binding::output);
        base.connected = true;
        base.source_node = "coat";
        base.source_pin = "normal";
        const auto shared =
            generate_material_slang(compilation, resolve_material_shader_codegen_options(compilation, cleared));
        REQUIRE(shared);
        REQUIRE(shared.value().source.find("surface.normalWS = arc_node_coat_normal;") != std::string::npos);
        REQUIRE(shared.value().source.find("surface.clearCoatNormalWS = arc_node_coat_normal;") == std::string::npos);
    }
}

TEST_CASE("Neutral coat normal inherits graph evaluated base normal instead of geometric normal")
{
    using namespace arc::render::tools;
    constexpr std::string_view graph = R"({
      "version":1,
      "nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"base","type":"vector3","values":{"value":[0,1,0]}}
      ],
      "connections":[
        {"id":"a","from":{"nodeId":"base","pin":"value"},"to":{"nodeId":"out","pin":"normal"}}
      ]
    })";
    const auto compiled = compile_material_graph_json(graph);
    REQUIRE(compiled);
    const auto generated =
        generate_material_slang(compiled.value(), resolve_material_shader_codegen_options(compiled.value()));
    REQUIRE(generated);
    const auto& source = generated.value().source;
    const auto base_assignment = source.find("surface.normalWS = arc_node_base_value;");
    REQUIRE(base_assignment != std::string::npos);
    REQUIRE(source.find("surface.clearCoatNormalWS = surface.normalWS;", base_assignment) != std::string::npos);
}
