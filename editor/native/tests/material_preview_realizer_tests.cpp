#include <arc/editor/material_preview.h>
#include <arc/editor/material_preview_realizer.h>
#include <arc/editor/material_library.h>
#include <arc/render/material_pass.h>
#include <arc/render_tools/render_tools.h>

#include <nlohmann/json.hpp>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>

namespace
{

constexpr float epsilon = 1.0e-5f;

bool near(float lhs, float rhs)
{
    return std::abs(lhs - rhs) <= epsilon;
}

const std::string red_material_source = R"({
  "version": 4,
  "name": "Preview Red",
  "domain": "surface",
  "blendMode": "opaque",
  "shadingModel": "standard",
  "doubleSided": false,
  "castShadows": false,
  "graph": {
    "version": 1,
    "nodes": [
      {"id":"output","type":"output","position":[0,0],"values":{}},
      {"id":"base","type":"vector3","position":[0,0],"values":{"value":[1.0,0.0,0.0]},"parameter":{"exposed":true,"name":"Base Color"}}
    ],
    "connections": [
      {"id":"base-output","from":{"nodeId":"base","pin":"value"},"to":{"nodeId":"output","pin":"baseColor"}}
    ]
  }
})";

} // namespace

TEST_CASE("built-in materials and instances compile conventional and VSM forward variants")
{
    const auto root = std::filesystem::path(ARC_SOURCE_ROOT) / "assets";
    const arc::render::tools::slang_shader_compiler compiler;
    for (const auto* name : {"standard_lit.arcmat", "water.arcmat", "floor.arcmatinst"})
    {
        CAPTURE(name);
        arc::render::renderer renderer;
        arc::editor::editor_material_library library;
        arc::editor::material_asset loaded;
        const auto handle =
            arc::editor::load_material_for_editor(library, renderer, root, root / "materials" / name, &loaded);
        REQUIRE(handle.valid());
        if (!compiler.available()) continue;

        REQUIRE(loaded.material.runtime_program);
        const auto& program = *loaded.material.runtime_program;
        const auto* conventional =
            arc::render::find_material_runtime_pass(program, arc::render::material_pass::forward, false);
        const auto* virtualized =
            arc::render::find_material_runtime_pass(program, arc::render::material_pass::forward, true);
        REQUIRE(conventional);
        REQUIRE(virtualized);
        CHECK_FALSE(conventional->virtual_shadow_sampling);
        CHECK(virtualized->virtual_shadow_sampling);
        CHECK(conventional->permutation != virtualized->permutation);
        CHECK_FALSE(conventional->compiled.bytecode.empty());
        CHECK_FALSE(virtualized->compiled.bytecode.empty());
    }
}

TEST_CASE("editor instances reuse parent programs and verify GUID-backed texture overrides")
{
    const arc::render::tools::slang_shader_compiler compiler;
    if (!compiler.available()) SKIP("Pinned Slang is required for the material runtime layout");
    const auto root = std::filesystem::temp_directory_path() / "arc_instance_texture_reference_test";
    std::filesystem::create_directories(root / "Materials");
    const auto parent_path = root / "Materials/parent.arcmat";
    auto graph = nlohmann::json::parse(red_material_source);
    graph["graph"]["nodes"][1]["type"] = "textureSample2D";
    graph["graph"]["nodes"][1]["values"] = {{"texture", ""}, {"semantic", "base_color"}};
    graph["graph"]["connections"][0]["from"]["pin"] = "rgb";
    {
        std::ofstream(parent_path) << graph.dump();
    }
    // One opaque red texel, uncompressed TGA; no external source dependency.
    const unsigned char tga[]{0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 32, 32, 0, 0, 255, 255};
    {
        std::ofstream output(root / "albedo.tga", std::ios::binary);
        output.write(reinterpret_cast<const char*>(tga), sizeof(tga));
    }
    const std::string texture_guid = "11111111-1111-4111-8111-111111111111";
    {
        std::ofstream(root / "albedo.tga.arcmeta") << nlohmann::json{
            {"format", "arc.asset-meta"},
            {"formatVersion", 1},
            {"guid", texture_guid},
            {"type", "a7ca55e7-0000-0001-0000-000000000005"},
            {"importer", "a7ca55e7-0000-0002-0000-000000000005"},
            {"settingsVersion", 1},
            {"settings", nlohmann::json::object()},
            {"subassets", nlohmann::json::array()}}.dump();
    }
    auto instance = nlohmann::json{
        {"version", 1},
        {"name", "Different instance name"},
        {"parent", {{"guid", "22222222-2222-4222-8222-222222222222"}, {"pathHint", "Materials/parent.arcmat"}}},
        {"parameterOverrides",
         nlohmann::json::array(
             {{{"parameterId", std::to_string(arc::render::make_shader_parameter_id("base").representation())},
               {"value", {{"guid", texture_guid}, {"pathHint", "albedo.tga"}}}}})},
        {"functionOverrides", nlohmann::json::array()}};
    const auto path = root / "Materials/instance.arcmatinst";
    {
        std::ofstream(path) << instance.dump();
    }
    arc::render::renderer renderer;
    arc::editor::editor_material_library library;
    arc::editor::material_asset parent, loaded;
    REQUIRE(arc::editor::load_material_for_editor(library, renderer, root, parent_path, &parent).valid());
    REQUIRE(arc::editor::load_material_for_editor(library, renderer, root, path, &loaded).valid());
    CHECK(loaded.material.shader_package == parent.material.shader_package);
    REQUIRE(loaded.material.runtime_textures.size() == 1);
    CHECK(loaded.material.runtime_textures.front().valid());
    REQUIRE(library.textures.size() == 1);
    CHECK(loaded.material.runtime_textures.front() == library.textures.front().second);
    instance["parameterOverrides"][0]["value"]["guid"] = "33333333-3333-4333-8333-333333333333";
    const auto wrong = root / "Materials/wrong.arcmatinst";
    {
        std::ofstream(wrong) << instance.dump();
    }
    CHECK_FALSE(arc::editor::load_material_for_editor(library, renderer, root, wrong).valid());
    CHECK(library.textures.size() == 1);
    std::filesystem::remove_all(root);
}

TEST_CASE("material preview realizes authored base color through native Material IR")
{
    const auto result = arc::editor::realize_material_preview_descriptor(red_material_source, "Preview Red");
    REQUIRE(result.succeeded);
    CHECK(near(result.material.base_color[0], 1.0f));
    CHECK(near(result.material.base_color[1], 0.0f));
    CHECK(near(result.material.base_color[2], 0.0f));
    CHECK(near(result.material.roughness, 0.6f));
    CHECK_FALSE(result.material.cast_shadows);
    if (result.material.runtime_program)
    {
        REQUIRE_FALSE(result.material.runtime_program->passes.empty());
        CHECK(result.material.runtime_program->contract_version == arc::render::material_pass_contract_version);
        CHECK(result.material.runtime_program->material_abi == arc::render::material_abi_version);
        CHECK(result.material.runtime_program->passes.front().pass == arc::render::material_pass::gbuffer);
        CHECK_FALSE(result.material.runtime_program->passes.front().compiled.bytecode.empty());
        CHECK_FALSE(result.material.runtime_program->parameters.empty());
        CHECK_FALSE(result.material.runtime_program->parameter_defaults.empty());
    }
}

TEST_CASE("native material realization caches neutral and independent coat normal programs")
{
    std::string source = R"({
      "version":4,"name":"Coat variant","domain":"surface","blendMode":"opaque","shadingModel":"standard",
      "graph":{"version":1,"nodes":[
        {"id":"out","type":"output","values":{}},
        {"id":"tex","type":"textureSample2D","values":{"texture":"","semantic":"normal"},
         "parameter":{"exposed":true,"name":"Custom normal input"}},
        {"id":"coat","type":"normalMap","values":{}},
        {"id":"weight","type":"constant","values":{"value":0},
         "parameter":{"exposed":true,"name":"Custom weight"}}
      ],"connections":[
        {"id":"a","from":{"nodeId":"tex","pin":"rgb"},"to":{"nodeId":"coat","pin":"texture"}},
        {"id":"b","from":{"nodeId":"coat","pin":"normal"},"to":{"nodeId":"out","pin":"clearCoatNormal"}},
        {"id":"c","from":{"nodeId":"weight","pin":"value"},"to":{"nodeId":"out","pin":"clearCoat"}}
      ]}
    })";
    bool authored_texture{};
    SECTION("Empty authored texture starts deferred") {}
    SECTION("Bound authored texture starts forward even with zero coat weight")
    {
        const std::string empty_binding = "\"texture\":\"\"";
        source.replace(source.find(empty_binding), empty_binding.size(), "\"texture\":\"coat.png\"");
        authored_texture = true;
    }
    const auto result = arc::editor::realize_material_preview_descriptor(source);
    INFO(result.message);
    for (const auto& diagnostic : result.diagnostics)
        INFO(diagnostic);
    REQUIRE(result.succeeded);
    CHECK(result.material.render_path == (authored_texture ? arc::render::material_render_path::clustered_forward
                                                           : arc::render::material_render_path::deferred));
    CHECK(result.material.independent_clear_coat_normal == authored_texture);
    const arc::render::tools::slang_shader_compiler compiler;
    if (!compiler.available()) SKIP("Pinned Slang is unavailable; descriptor routing checked, bytecode checks skipped");
    REQUIRE(result.material.coat_normal_variants);
    const auto& variants = *result.material.coat_normal_variants;
    REQUIRE(variants.neutral);
    REQUIRE(variants.independent);
    CHECK(variants.default_bound == authored_texture);
    CHECK(result.material.runtime_program == (authored_texture ? variants.independent : variants.neutral));
    CHECK(variants.neutral->generation != variants.independent->generation);
    CHECK(arc::render::find_material_runtime_pass(*variants.neutral, arc::render::material_pass::gbuffer, false));
    CHECK_FALSE(
        arc::render::find_material_runtime_pass(*variants.independent, arc::render::material_pass::gbuffer, false));
    CHECK(arc::render::find_material_runtime_pass(*variants.independent, arc::render::material_pass::forward, false));
    CHECK(variants.neutral->texture_bindings.size() == variants.independent->texture_bindings.size());
    CHECK(variants.texture_parameter == variants.neutral->texture_bindings.front().parameter_id);
}

TEST_CASE("runtime program generation changes when compiled material shader changes")
{
    const std::string green_source = R"({
  "version": 4,
  "name": "Preview Green",
  "domain": "surface",
  "blendMode": "opaque",
  "shadingModel": "standard",
  "doubleSided": false,
  "graph": {
    "version": 1,
    "nodes": [
      {"id":"output","type":"output","position":[0,0],"values":{}},
      {"id":"base","type":"vector3","position":[0,0],"values":{"value":[0.0,1.0,0.0]}}
    ],
    "connections": [
      {"id":"base-output","from":{"nodeId":"base","pin":"value"},"to":{"nodeId":"output","pin":"baseColor"}}
    ]
  }
})";

    const auto red = arc::editor::realize_material_preview_descriptor(red_material_source, "Preview Red");
    const auto green = arc::editor::realize_material_preview_descriptor(green_source, "Preview Green");
    REQUIRE(red.succeeded);
    REQUIRE(green.succeeded);
    if (red.material.runtime_program && green.material.runtime_program)
        CHECK(red.material.runtime_program->generation != green.material.runtime_program->generation);
}

TEST_CASE("transmission material preview compiles the canonical forward pass")
{
    const std::string source = R"({
  "version": 4,
  "name": "Preview Transmission",
  "domain": "surface",
  "blendMode": "blend",
  "shadingModel": "transmission",
  "doubleSided": true,
  "graph": {
    "version": 1,
    "nodes": [
      {"id":"output","type":"output","position":[0,0],"values":{}},
      {"id":"base","type":"colorRgba","position":[0,0],"values":{"value":[0.1,0.3,0.4,1.0]}},
      {"id":"transmission","type":"constant","position":[0,0],"values":{"value":0.8}}
    ],
    "connections": [
      {"id":"base-output","from":{"nodeId":"base","pin":"rgb"},"to":{"nodeId":"output","pin":"baseColor"}},
      {"id":"transmission-output","from":{"nodeId":"transmission","pin":"value"},"to":{"nodeId":"output","pin":"transmission"}}
    ]
  }
})";

    const auto result = arc::editor::realize_material_preview_descriptor(source, "Preview Transmission");
    REQUIRE(result.succeeded);
    CHECK(result.material.render_path == arc::render::material_render_path::clustered_forward);
    if (result.material.runtime_program)
    {
        REQUIRE(result.material.runtime_program->passes.size() == 2u);
        CHECK(result.material.runtime_program->passes.front().pass == arc::render::material_pass::forward);
        CHECK_FALSE(result.material.runtime_program->passes.front().compiled.bytecode.empty());
        CHECK_FALSE(result.material.runtime_program->passes.front().virtual_shadow_sampling);
        CHECK(result.material.runtime_program->passes.back().virtual_shadow_sampling);
        CHECK_FALSE(result.material.runtime_program->passes.back().compiled.bytecode.empty());
    }
}

TEST_CASE("material thumbnail renderer uses graph-realized surface values")
{
    const auto source_path = std::filesystem::temp_directory_path() / "arc-preview-red-thumbnail.arcmat";
    {
        std::ofstream output(source_path, std::ios::binary | std::ios::trunc);
        REQUIRE(output.good());
        output << red_material_source;
    }

    arc::editor::material_asset asset = arc::editor::make_default_material_asset("Preview Red");
    asset.path = source_path;
    asset.graph_reserved = true;
    const auto preview = arc::editor::render_material_preview(asset, source_path.parent_path(), 64u);
    std::filesystem::remove(source_path);

    REQUIRE(preview.succeeded());
    REQUIRE(preview.texture.has_pixels());
    const std::size_t center = (32u * 64u + 32u) * 4u;
    const auto red = std::to_integer<unsigned char>(preview.texture.pixels[center]);
    const auto green = std::to_integer<unsigned char>(preview.texture.pixels[center + 1u]);
    const auto blue = std::to_integer<unsigned char>(preview.texture.pixels[center + 2u]);
    CHECK(red > green + 20u);
    CHECK(red > blue + 20u);
}

TEST_CASE("material preview evaluates static Material IR math instead of projecting authored fields")
{
    const std::string source = R"({
  "version": 4,
  "name": "Preview Math",
  "domain": "surface",
  "blendMode": "opaque",
  "shadingModel": "standard",
  "doubleSided": false,
  "graph": {
    "version": 1,
    "nodes": [
      {"id":"output","type":"output","position":[0,0],"values":{}},
      {"id":"color","type":"vector3","position":[0,0],"values":{"value":[0.2,0.4,0.8]}},
      {"id":"scale","type":"constant","position":[0,0],"values":{"value":0.5}},
      {"id":"multiply","type":"multiply","position":[0,0],"values":{}}
    ],
    "connections": [
      {"id":"color-a","from":{"nodeId":"color","pin":"value"},"to":{"nodeId":"multiply","pin":"a"}},
      {"id":"scale-b","from":{"nodeId":"scale","pin":"value"},"to":{"nodeId":"multiply","pin":"b"}},
      {"id":"result-output","from":{"nodeId":"multiply","pin":"result"},"to":{"nodeId":"output","pin":"baseColor"}}
    ]
  }
})";

    const auto result = arc::editor::realize_material_preview_descriptor(source, "Preview Math");
    REQUIRE(result.succeeded);
    CHECK(near(result.material.base_color[0], 0.1f));
    CHECK(near(result.material.base_color[1], 0.2f));
    CHECK(near(result.material.base_color[2], 0.4f));
}

TEST_CASE("material preview keeps ABI defaults for dynamic graph outputs")
{
    const std::string source = R"({
  "version": 4,
  "name": "Preview Dynamic",
  "domain": "surface",
  "blendMode": "opaque",
  "shadingModel": "standard",
  "doubleSided": false,
  "graph": {
    "version": 1,
    "nodes": [
      {"id":"output","type":"output","position":[0,0],"values":{}},
      {"id":"time","type":"time","position":[0,0],"values":{}}
    ],
    "connections": [
      {"id":"time-roughness","from":{"nodeId":"time","pin":"seconds"},"to":{"nodeId":"output","pin":"roughness"}}
    ]
  }
})";

    const auto result = arc::editor::realize_material_preview_descriptor(source, "Preview Dynamic");
    REQUIRE(result.succeeded);
    CHECK(near(result.material.roughness, 0.6f));
    CHECK_FALSE(result.diagnostics.empty());
}

TEST_CASE("material static preview reconstructs the absent two-channel normal Z")
{
    const std::string source = R"({"version":4,"name":"XY Normal","domain":"surface",
      "blendMode":"opaque","shadingModel":"standard","graph":{"version":1,"nodes":[
        {"id":"encoded","type":"vector3","values":{"value":[0.5,0.5,0.0]}},
        {"id":"normal","type":"normalMap","values":{"encoding":"xy"}},
        {"id":"out","type":"output","values":{}}],"connections":[
        {"from":{"nodeId":"encoded","pin":"value"},"to":{"nodeId":"normal","pin":"texture"}},
        {"from":{"nodeId":"normal","pin":"normal"},"to":{"nodeId":"out","pin":"baseColor"}}]}})";
    const auto preview = arc::editor::realize_material_preview_descriptor(source, "XY Normal");
    REQUIRE(preview.succeeded);
    CHECK(near(preview.material.base_color[0], 0.0f));
    CHECK(near(preview.material.base_color[1], 0.0f));
    CHECK(near(preview.material.base_color[2], 1.0f));
}
