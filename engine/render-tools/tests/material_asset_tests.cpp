#include <arc/render_tools/material_asset.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

namespace
{

template <class T> T read_value(std::span<const std::byte> bytes, std::size_t& cursor)
{
    REQUIRE(cursor + sizeof(T) <= bytes.size());
    T value{};
    std::memcpy(&value, bytes.data() + cursor, sizeof(T));
    cursor += sizeof(T);
    return value;
}

std::string read_string(std::span<const std::byte> bytes, std::size_t& cursor)
{
    const auto size = read_value<std::uint64_t>(bytes, cursor);
    REQUIRE(cursor + size <= bytes.size());
    std::string value(reinterpret_cast<const char*>(bytes.data() + cursor), static_cast<std::size_t>(size));
    cursor += static_cast<std::size_t>(size);
    return value;
}

arc::render::tools::material_package_v4 compiled_package()
{
    arc::render::tools::material_package_v4 package;
    package.compiled.package = {.high = 11, .low = 22};
    package.compiled.passes = {
        {.pass = arc::render::material_pass::forward,
         .permutation = {200},
         .entry_point = arc::render::make_shader_entry_point_id("main", arc::render::shader_stage::fragment)},
        {.pass = arc::render::material_pass::depth,
         .permutation = {100},
         .entry_point = arc::render::make_shader_entry_point_id("main", arc::render::shader_stage::fragment)}};
    package.compiled.passes[0].build_hash.bytes[0] = std::byte{0x20};
    package.compiled.passes[1].build_hash.bytes[0] = std::byte{0x10};
    package.parameters.push_back({.id = arc::render::make_shader_parameter_id("roughness"),
                                  .name = "Roughness",
                                  .type = arc::render::shader_parameter_type::float32,
                                  .offset = 0,
                                  .size = 4,
                                  .has_range = true,
                                  .minimum = 0.0f,
                                  .maximum = 1.0f});
    package.canonical_document_json = R"({"version":4,"graph":{"version":1,"nodes":[],"connections":[]}})";
    return package;
}

} // namespace

TEST_CASE("material authoring rejects invalid blend modes instead of making cutouts opaque")
{
    using namespace arc::render::tools;
    for (const auto mode : {R"("mask")", R"("unknown")", "null", "1", "true"})
    {
        const auto source =
            std::string{R"({"version":4,"graph":{"version":1,"nodes":[],"connections":[]},"blendMode":)"} + mode + '}';
        const auto result = parse_material_authoring_json(source);
        REQUIRE_FALSE(result);
        CHECK(result.error().code == material_asset_error_code::invalid_document);
        CHECK(result.error().message.find("blendMode") != std::string::npos);
    }
}

TEST_CASE("material authoring accepts the current graph schema")
{
    constexpr std::string_view source = R"({
      "version":4,
      "name":"Current Material",
      "domain":"surface",
      "shadingModel":"transmission",
      "blendMode":"masked",
      "doubleSided":true,
      "castShadows":false,
      "graph":{"version":1,"nodes":[],"connections":[]},
      "futureEditorMetadata":{"keep":true}
    })";

    const auto result = arc::render::tools::parse_material_authoring_json(source);
    REQUIRE(result);
    REQUIRE(result.value().version == arc::render::tools::material_authoring_version);
    REQUIRE_FALSE(result.value().graph_json.empty());
    REQUIRE(result.value().shader_path.empty());
    REQUIRE(result.value().domain == arc::render::material_domain::surface);
    REQUIRE(result.value().shading_model == arc::render::material_shading_model::transmission);
    REQUIRE(result.value().alpha_mode == arc::render::material_alpha_mode::masked);
    REQUIRE(result.value().double_sided);
    REQUIRE_FALSE(result.value().cast_shadows);
    REQUIRE(result.value().canonical_json.find("\"futureEditorMetadata\":{\"keep\":true}") != std::string::npos);
}

TEST_CASE("material authoring accepts a current handwritten Material Shader")
{
    const auto result = arc::render::tools::parse_material_authoring_json(
        R"({"version":4,"shaderPath":"Shaders/custom.slang","graph":null})");
    REQUIRE(result);
    REQUIRE(result.value().graph_json.empty());
    REQUIRE(result.value().shader_path == "Shaders/custom.slang");
    REQUIRE(result.value().cast_shadows);
}

TEST_CASE("material authoring rejects legacy schemas")
{
    constexpr std::string_view missing_source = R"({"graph":{"version":1,"nodes":[],"connections":[]}})";
    const auto missing = arc::render::tools::parse_material_authoring_json(missing_source);
    REQUIRE_FALSE(missing);
    REQUIRE(missing.error().code == arc::render::tools::material_asset_error_code::invalid_document);

    for (const auto version : {1, 2, 3, 5})
    {
        auto source = "{\"version\":" + std::to_string(version);
        source += ",\"graph\":{\"version\":1,\"nodes\":[],\"connections\":[]}}";
        const auto result = arc::render::tools::parse_material_authoring_json(source);
        REQUIRE_FALSE(result);
        REQUIRE(result.error().code == arc::render::tools::material_asset_error_code::unsupported_version);
    }
}

TEST_CASE("material authoring rejects legacy fields in the current schema")
{
    for (const auto field : {"shader", "surface", "textures", "advanced"})
    {
        auto source = std::string{"{\"version\":4,\"graph\":{\"version\":1,\"nodes\":[],\"connections\":[]},\""};
        source += field;
        source += "\":{}}";
        const auto result = arc::render::tools::parse_material_authoring_json(source);
        REQUIRE_FALSE(result);
        REQUIRE(result.error().code == arc::render::tools::material_asset_error_code::invalid_document);
        REQUIRE(result.error().message.find(field) != std::string::npos);
    }
}

TEST_CASE("material authoring requires exactly one compiled implementation")
{
    const auto missing = arc::render::tools::parse_material_authoring_json(R"({"version":4,"graph":null})");
    REQUIRE_FALSE(missing);
    REQUIRE(missing.error().code == arc::render::tools::material_asset_error_code::invalid_document);

    const auto both = arc::render::tools::parse_material_authoring_json(
        R"({"version":4,"shaderPath":"Shaders/custom.slang","graph":{"version":1,"nodes":[],"connections":[]}})");
    REQUIRE_FALSE(both);
    REQUIRE(both.error().code == arc::render::tools::material_asset_error_code::invalid_document);
}

TEST_CASE("material authoring validates compiled implementation field types")
{
    const auto invalid_graph =
        arc::render::tools::parse_material_authoring_json(R"({"version":4,"graph":[],"shaderPath":null})");
    REQUIRE_FALSE(invalid_graph);
    REQUIRE(invalid_graph.error().code == arc::render::tools::material_asset_error_code::invalid_document);

    const auto invalid_shader =
        arc::render::tools::parse_material_authoring_json(R"({"version":4,"graph":null,"shaderPath":42})");
    REQUIRE_FALSE(invalid_shader);
    REQUIRE(invalid_shader.error().code == arc::render::tools::material_asset_error_code::invalid_document);

    const auto empty_shader =
        arc::render::tools::parse_material_authoring_json(R"({"version":4,"graph":null,"shaderPath":""})");
    REQUIRE_FALSE(empty_shader);
    REQUIRE(empty_shader.error().code == arc::render::tools::material_asset_error_code::invalid_document);
}

TEST_CASE("Material Instance authoring parses GUID-backed parent and Function Slot overrides")
{
    constexpr std::string_view source = R"({
      "version":1,
      "name":"Floor",
      "parent":{"guid":"11111111-1111-1111-1111-111111111111","pathHint":"materials/standard_lit.arcmat"},
      "parameterOverrides":[{"parameterId":"123","value":0.8}],
      "functionOverrides":[
        {
          "slotId":"base-color-source",
          "function":{"guid":"22222222-2222-2222-2222-222222222222","pathHint":"material_functions/checker.arcmatfn"},
          "inputOverrides":[{"pinId":"cell-size","value":1.0}]
        }
      ]
    })";

    const auto parsed = arc::render::tools::parse_material_instance_authoring_json(source);
    REQUIRE(parsed);
    CHECK(parsed.value().name == "Floor");
    CHECK(parsed.value().parent.path_hint == "materials/standard_lit.arcmat");
    REQUIRE(parsed.value().parameter_overrides.size() == 1);
    CHECK(parsed.value().parameter_overrides.front().parameter_id == arc::render::shader_parameter_id{123});
    REQUIRE(parsed.value().function_overrides.size() == 1);
    CHECK(parsed.value().function_overrides.front().slot_id == "base-color-source");
    REQUIRE(parsed.value().function_overrides.front().input_overrides.size() == 1);
    CHECK(parsed.value().function_overrides.front().input_overrides.front().pin_id == "cell-size");
}

TEST_CASE("Material Instance authoring rejects duplicate stable override identities")
{
    constexpr std::string_view source = R"({
      "version":1,
      "name":"Bad",
      "parent":{"guid":"11111111-1111-1111-1111-111111111111","pathHint":"materials/base.arcmat"},
      "parameterOverrides":[
        {"parameterId":"42","value":0.2},
        {"parameterId":"42","value":0.7}
      ],
      "functionOverrides":[]
    })";

    const auto parsed = arc::render::tools::parse_material_instance_authoring_json(source);
    REQUIRE_FALSE(parsed);
    CHECK(parsed.error().code == arc::render::tools::material_asset_error_code::invalid_document);
}

TEST_CASE("Material Instance cooked package round trips specialized parent payload")
{
    arc::render::tools::material_instance_package_v1 package;
    package.parent_guid = "11111111-1111-1111-1111-111111111111";
    package.function_specialization_key = 0xabcdu;
    package.canonical_instance_json =
        R"({"version":1,"name":"Floor","parent":{"guid":"11111111-1111-1111-1111-111111111111","pathHint":"materials/base.arcmat"},"parameterOverrides":[],"functionOverrides":[]})";
    package.material.canonical_document_json =
        R"({"version":4,"name":"Base","domain":"terrain","graph":{"version":1,"nodes":[],"connections":[]}})";

    const auto bytes = arc::render::tools::serialize_material_instance_package_v1(package);
    const auto decoded = arc::render::tools::deserialize_material_instance_package_v1(bytes);
    REQUIRE(decoded);
    CHECK(decoded.value().parent_guid == package.parent_guid);
    CHECK(decoded.value().function_specialization_key == package.function_specialization_key);
    CHECK(decoded.value().canonical_instance_json == package.canonical_instance_json);
    CHECK(decoded.value().material.canonical_document_json == package.material.canonical_document_json);
}

TEST_CASE("material package v4 round trips deterministic compiled pass bindings and parameter ranges")
{
    const auto package = compiled_package();
    const auto bytes = arc::render::tools::serialize_material_package_v4(package);
    std::size_t cursor{};
    REQUIRE(read_string(std::span<const std::byte>(bytes), cursor) == arc::render::tools::material_package_signature);

    const auto decoded = arc::render::tools::deserialize_material_package_v4(bytes);
    REQUIRE(decoded);
    REQUIRE(decoded.value().compiled.package == package.compiled.package);
    REQUIRE(decoded.value().compiled.passes.size() == 2);
    REQUIRE(decoded.value().compiled.passes[0].pass == arc::render::material_pass::depth);
    REQUIRE(decoded.value().compiled.passes[1].pass == arc::render::material_pass::forward);
    REQUIRE(decoded.value().compiled.passes[0].permutation == arc::render::shader_permutation_id{100});
    REQUIRE(decoded.value().compiled.passes[1].permutation == arc::render::shader_permutation_id{200});
    REQUIRE(decoded.value().parameters.size() == 1);
    REQUIRE(decoded.value().parameters.front().has_range);
    REQUIRE(decoded.value().parameters.front().minimum == 0.0f);
    REQUIRE(decoded.value().parameters.front().maximum == 1.0f);
    REQUIRE(decoded.value().canonical_document_json == package.canonical_document_json);

    auto reversed = package;
    std::ranges::reverse(reversed.compiled.passes);
    REQUIRE(arc::render::tools::serialize_material_package_v4(reversed) == bytes);
}

TEST_CASE("material packages reject the obsolete directional lighting pass ABI")
{
    auto package = compiled_package();
    package.compiled.contract_version = 1;
    const auto bytes = arc::render::tools::serialize_material_package_v4(package);
    const auto decoded = arc::render::tools::deserialize_material_package_v4(bytes);
    REQUIRE_FALSE(decoded);
    REQUIRE(decoded.error().code == arc::render::tools::material_asset_error_code::unsupported_version);
}

TEST_CASE("material packages retain distinct forward permutations and reject exact duplicates")
{
    auto package = compiled_package();
    auto variant = package.compiled.passes.front();
    variant.permutation = {300};
    package.compiled.passes.push_back(variant);
    const auto bytes = arc::render::tools::serialize_material_package_v4(package);
    const auto decoded = arc::render::tools::deserialize_material_package_v4(bytes);
    REQUIRE(decoded);
    CHECK(decoded.value().compiled.passes.size() == 3);
    CHECK(arc::render::find_material_pass_binding(decoded.value().compiled, variant.pass, {300}) != nullptr);
    std::ranges::reverse(package.compiled.passes);
    CHECK(arc::render::tools::serialize_material_package_v4(package) == bytes);
    package.compiled.passes.push_back(variant);
    CHECK_FALSE(arc::render::tools::deserialize_material_package_v4(
        arc::render::tools::serialize_material_package_v4(package)));
}

TEST_CASE("surface material package v4 rejects missing compiled passes")
{
    arc::render::tools::material_package_v4 package;
    package.canonical_document_json = R"({"version":4,"domain":"surface"})";
    const auto bytes = arc::render::tools::serialize_material_package_v4(package);
    const auto decoded = arc::render::tools::deserialize_material_package_v4(bytes);
    REQUIRE_FALSE(decoded);
    REQUIRE(decoded.error().code == arc::render::tools::material_asset_error_code::corrupt_package);
}

TEST_CASE("terrain material package v4 may use the dedicated terrain renderer")
{
    arc::render::tools::material_package_v4 package;
    package.canonical_document_json = R"({"version":4,"domain":"terrain"})";
    const auto bytes = arc::render::tools::serialize_material_package_v4(package);
    const auto decoded = arc::render::tools::deserialize_material_package_v4(bytes);
    REQUIRE(decoded);
    REQUIRE(decoded.value().compiled.passes.empty());
    REQUIRE_FALSE(decoded.value().compiled.package.valid());
}
