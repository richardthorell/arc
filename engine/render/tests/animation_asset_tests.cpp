#include <arc/render/animation_asset.h>

#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include <array>
#include <cstring>
#include <fstream>
#include <limits>

namespace
{
arc::render::animated_mesh_asset asset()
{
    using namespace arc;
    render::animated_mesh_asset value;
    value.mesh.name = "Animated triangle";
    value.mesh.vertices = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}};
    value.mesh.skin_vertices.resize(3);
    value.mesh.indices = {0, 1, 2};
    value.skeleton.joints = {{"root"}};
    value.skeleton.inverse_bind_matrices = {math::identity<float, 4>()};
    value.clips = {{.name = "move",
                    .duration_seconds = 1,
                    .looping = true,
                    .tracks = {{.joint = 0, .translations = {{0, {0, 0, 0}}, {1, {2, 0, 0}}}}},
                    .events = {{0.5F, "step"}}}};
    return value;
}
} // namespace

TEST_CASE("ANIM-1 cooked animation preserves skin streams clips events and inverse binds")
{
    using namespace arc;
    const auto source = asset();
    const auto encoded = render::encode_animation_asset(source);
    REQUIRE(encoded);
    const auto decoded = render::decode_animation_asset(encoded.value());
    REQUIRE(decoded);
    CHECK(decoded.value().mesh.vertices.size() == 3);
    CHECK(decoded.value().mesh.skin_vertices.size() == 3);
    CHECK(decoded.value().clips[0].events[0].name == "step");
    CHECK(decoded.value().skeleton.inverse_bind_matrices[0](3, 3) == 1);
    animation::animation_pose pose;
    REQUIRE(animation::sample_pose(decoded.value().clips[0], decoded.value().skeleton, 0.5F, pose));
    CHECK(pose.model_transforms[0].translation[0] == 1);
    for (std::size_t length : {std::size_t{0}, encoded.value().size() / 2, encoded.value().size() - 1})
        CHECK_FALSE(render::decode_animation_asset(std::span<const std::byte>{encoded.value()}.first(length)));
    auto trailing = encoded.value();
    trailing.push_back(std::byte{});
    CHECK_FALSE(render::decode_animation_asset(trailing));
    auto invalid = source;
    invalid.mesh.skin_vertices[0].joint_indices[0] = 12;
    CHECK_FALSE(render::encode_animation_asset(invalid));
    invalid = source;
    invalid.mesh.vertices[0].position[0] = std::numeric_limits<float>::infinity();
    CHECK_FALSE(render::encode_animation_asset(invalid));
    invalid = source;
    invalid.clips[0].events[0].time_seconds = 2;
    CHECK_FALSE(render::encode_animation_asset(invalid));
}

TEST_CASE("ANIM-1 cooked animation rejects fractional negative and overflowing indices")
{
    using namespace arc;
    const auto encoded = render::encode_animation_asset(asset());
    REQUIRE(encoded);
    const auto source = nlohmann::json::from_cbor(
        reinterpret_cast<const std::uint8_t*>(encoded.value().data()),
        reinterpret_cast<const std::uint8_t*>(encoded.value().data() + encoded.value().size()));
    const std::array<nlohmann::json::json_pointer, 5> fields{
        nlohmann::json::json_pointer{"/indices/0"}, nlohmann::json::json_pointer{"/skin/0/0/0"},
        nlohmann::json::json_pointer{"/joints/0/parent"}, nlohmann::json::json_pointer{"/clips/0/tracks/0/joint"},
        nlohmann::json::json_pointer{"/version"}};
    const std::array<nlohmann::json, 5> invalid{0.5, 0.0, -1, std::uint64_t{0x100000000ull},
                                                std::uint64_t{0x1ffffffffull}};
    for (const auto& field : fields)
        for (const auto& value : invalid)
        {
            INFO(field.to_string());
            INFO(value.dump());
            auto changed = source;
            changed[field] = value;
            const auto payload = nlohmann::json::to_cbor(changed);
            CHECK_FALSE(render::decode_animation_asset(std::as_bytes(std::span{payload})));
        }
    auto changed = source;
    changed["skin"][0][0][1] = 99; // A zero-weight slot still must be safe for a GPU fetch.
    const auto payload = nlohmann::json::to_cbor(changed);
    CHECK_FALSE(render::decode_animation_asset(std::as_bytes(std::span{payload})));
}

TEST_CASE("ANIM-1 GLB import reads real rig channels and rejects unsupported interpolation")
{
    using namespace arc;
    std::vector<std::byte> binary;
    const auto append = [&](const auto& data)
    {
        const auto bytes = std::as_bytes(std::span{data});
        binary.insert(binary.end(), bytes.begin(), bytes.end());
    };
    const std::array<float, 9> positions{0, 0, 0, 1, 0, 0, 0, 1, 0};
    append(positions);
    const std::array<std::uint16_t, 12> joints{};
    append(joints);
    const std::array<float, 12> weights{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    append(weights);
    const std::array<std::uint16_t, 4> indices{0, 1, 2, 0};
    append(indices);
    const std::array<float, 2> times{0, 1};
    append(times);
    const std::array<float, 6> translations{0, 0, 0, 1, 0, 0};
    append(translations);
    // Real exporters commonly put scenes before nodes. Its node indices, and
    // similarly named extension metadata, are not the document's definitions.
    std::string json = R"({"asset":{"version":"2.0"},
      "extras":{"nodes":[{"name":"shadow"}],"meshes":[],"skins":[],"accessors":[],"bufferViews":[]},
      "scene":0,"scenes":[{"nodes":[0,1]}],
      "nodes":[{"mesh":0,"skin":0},{"name":"root ] }","children":[2],"extras":{"note":"escaped \" ] }"}},
      {"name":"hand","translation":[0,1,0]}],
      "skins":[{"joints":[2,1],"skeleton":1}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":3}]}],
      "buffers":[{"byteLength":148}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},
      {"buffer":0,"byteOffset":36,"byteLength":24},{"buffer":0,"byteOffset":60,"byteLength":48},
      {"buffer":0,"byteOffset":108,"byteLength":8},{"buffer":0,"byteOffset":116,"byteLength":8},{"buffer":0,"byteOffset":124,"byteLength":24}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5123,"count":3,"type":"VEC4"},
      {"bufferView":2,"componentType":5126,"count":3,"type":"VEC4"},{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"},
      {"bufferView":4,"componentType":5126,"count":2,"type":"SCALAR"},{"bufferView":5,"componentType":5126,"count":2,"type":"VEC3"}],
      "animations":[{"name":"move","samplers":[{"input":4,"output":5,"interpolation":"LINEAR"}],
      "channels":[{"sampler":0,"target":{"node":2,"path":"translation"}}],"extras":{"arcLooping":true,"arcEvents":[{"time":0.5,"name":"step"}]}}]})";
    const auto path = std::filesystem::temp_directory_path() / "arc-animation-import-test.glb";
    struct cleanup
    {
        std::filesystem::path path;
        ~cleanup()
        {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{path};
    const auto write = [&](std::string document)
    {
        document.append((4 - document.size() % 4) % 4, ' ');
        std::ofstream output(path, std::ios::binary);
        const std::array<std::uint32_t, 5> header{0x46546c67, 2,
                                                  static_cast<std::uint32_t>(28 + document.size() + binary.size()),
                                                  static_cast<std::uint32_t>(document.size()), 0x4e4f534a};
        output.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
        output.write(document.data(), static_cast<std::streamsize>(document.size()));
        const std::array<std::uint32_t, 2> chunk{static_cast<std::uint32_t>(binary.size()), 0x004e4942};
        output.write(reinterpret_cast<const char*>(chunk.data()), sizeof(chunk));
        output.write(reinterpret_cast<const char*>(binary.data()), static_cast<std::streamsize>(binary.size()));
    };
    write(json);
    const auto mesh = render::load_gltf_mesh(path);
    REQUIRE(mesh.succeeded());
    REQUIRE(mesh.skeletons.size() == 1);
    REQUIRE(mesh.skeletons[0].joints.size() == 2);
    CHECK(mesh.skin_index == 0);
    CHECK(mesh.skeletons[0].root_joint == 1);
    CHECK(mesh.skeletons[0].joints[0].name == "hand");
    CHECK(mesh.skeletons[0].joints[0].parent == 1);
    CHECK(mesh.skeletons[0].joints[0].bind_position[1] == 1);
    CHECK(mesh.skeletons[0].joints[1].name == "root ] }");
    CHECK(mesh.skeletons[0].joints[1].parent == -1);
    const auto imported = render::import_animated_glb(path);
    REQUIRE(imported);
    REQUIRE(imported.value());
    CHECK(imported.value()->clips[0].tracks[0].translations[1].value[0] == 1);
    REQUIRE(imported.value()->skeleton.joints.size() == 2);
    CHECK(imported.value()->skeleton.joints[0].name == "root ] }");
    CHECK(imported.value()->skeleton.joints[1].name == "hand");
    CHECK(imported.value()->skeleton.joints[1].parent == 0);
    CHECK(imported.value()->skeleton.joints[1].bind_pose.translation[1] == 1);
    CHECK(imported.value()->clips[0].tracks[0].joint == 1);
    CHECK(imported.value()->clips[0].events[0].name == "step");
    CHECK(imported.value()->mesh.skin_vertices.size() == 3);
    CHECK(imported.value()->mesh.skin_vertices[0].joint_indices[0] == 1);
    const auto cooked = render::encode_animation_asset(*imported.value());
    REQUIRE(cooked);
    const auto decoded = render::decode_animation_asset(cooked.value());
    REQUIRE(decoded);
    CHECK(decoded.value().skeleton.joints[1].parent == 0);
    CHECK(decoded.value().skeleton.joints[1].bind_pose.translation[1] == 1);
    CHECK(decoded.value().clips[0].tracks[0].joint == 1);
    json.replace(json.find("LINEAR"), 6, "STEP");
    write(json);
    const auto rejected = render::import_animated_glb(path);
    CHECK_FALSE(rejected);
    CHECK(rejected.error().find("LINEAR") != std::string::npos);
}
