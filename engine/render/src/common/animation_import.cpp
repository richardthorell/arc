#include <arc/render/animation_asset.h>

#include "animation_asset_internal.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_set>

namespace arc::render
{
namespace
{
using json = nlohmann::json;
using animation_asset_detail::maximum_bytes;
using animation_asset_detail::maximum_joints;
using animation_asset_detail::require;
using animation_asset_detail::validate_asset;

std::uint32_t u32(std::span<const std::byte> data, std::size_t offset)
{
    require(offset <= data.size() && data.size() - offset >= 4, "Truncated GLB header");
    std::uint32_t result{};
    for (unsigned int index = 0; index < 4; ++index)
        result |= std::to_integer<std::uint32_t>(data[offset + index]) << (index * 8);
    return result;
}

std::vector<float> accessor_floats(const json& document, std::span<const std::byte> binary, std::size_t index,
                                   std::string_view type, std::size_t components)
{
    const auto& accessor = document.at("accessors").at(index);
    require(!accessor.contains("sparse") && accessor.at("componentType") == 5126 &&
                accessor.at("type").get<std::string>() == type && !accessor.value("normalized", false),
            "Animation accessors must be non-sparse float values");
    const auto count = accessor.at("count").get<std::size_t>();
    require(count > 0 && count <= 100000, "Invalid animation accessor count");
    const auto& view = document.at("bufferViews").at(accessor.at("bufferView").get<std::size_t>());
    require(view.at("buffer") == 0, "Animation requires embedded GLB data");
    const auto base = view.value("byteOffset", std::size_t{});
    const auto length = view.at("byteLength").get<std::size_t>();
    const auto offset = accessor.value("byteOffset", std::size_t{});
    const auto stride = view.value("byteStride", components * sizeof(float));
    require(base <= binary.size() && length <= binary.size() - base && offset <= length &&
                stride >= components * sizeof(float) && stride <= 252 && stride % 4 == 0 &&
                components * sizeof(float) <= length - offset &&
                count - 1 <= (length - offset - components * sizeof(float)) / stride,
            "Out-of-range animation accessor");
    std::vector<float> result(count * components);
    for (std::size_t sample = 0; sample < count; ++sample)
        for (std::size_t component = 0; component < components; ++component)
        {
            const auto bits = u32(binary, base + offset + sample * stride + component * sizeof(float));
            float value{};
            std::memcpy(&value, &bits, sizeof(value));
            require(std::isfinite(value), "Non-finite GLB animation value");
            result[sample * components + component] = value;
        }
    return result;
}
} // namespace

core::result<std::optional<animated_mesh_asset>, std::string> import_animated_glb(const std::filesystem::path& path)
{
    using result = core::result<std::optional<animated_mesh_asset>, std::string>;
    try
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        require(file.good(), "Cannot open animated GLB");
        const auto size = file.tellg();
        require(size >= 20 && size <= static_cast<std::streamoff>(maximum_bytes), "Animated GLB exceeds size limits");
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(bytes.data()), size);
        require(file.good() && u32(bytes, 0) == 0x46546c67 && u32(bytes, 4) == 2 && u32(bytes, 8) == bytes.size(),
                "Invalid GLB");
        json document;
        std::span<const std::byte> binary;
        for (std::size_t cursor = 12; cursor < bytes.size();)
        {
            const auto length = u32(bytes, cursor);
            const auto type = u32(bytes, cursor + 4);
            cursor += 8;
            require(length <= bytes.size() - cursor, "Truncated GLB chunk");
            if (type == 0x4e4f534a)
            {
                require(document.is_null(), "Duplicate GLB JSON");
                document = json::parse(reinterpret_cast<const char*>(bytes.data() + cursor),
                                       reinterpret_cast<const char*>(bytes.data() + cursor + length));
            }
            else if (type == 0x004e4942)
            {
                require(binary.empty(), "Duplicate GLB buffer");
                binary = std::span<const std::byte>{bytes}.subspan(cursor, length);
            }
            cursor += length;
        }
        require(document.is_object(), "Missing GLB JSON");
        if (!document.contains("animations") || document.at("animations").empty()) return result::success(std::nullopt);
        require(document.at("meshes").size() == 1 && document.at("meshes").at(0).at("primitives").size() == 1 &&
                    document.at("skins").size() == 1 && !binary.empty() && document.at("buffers").size() == 1 &&
                    !document.at("buffers").at(0).contains("uri"),
                "Animated import supports one embedded mesh and skin");
        require(document.at("skins").at(0).at("joints").size() <= maximum_joints &&
                    document.at("nodes").size() <= 100000 && document.at("animations").size() <= 256,
                "Animated GLB exceeds resource limits");
        for (const auto& accessor : document.at("accessors"))
            require(accessor.at("count").get<std::size_t>() <= 1000000,
                    "Animated GLB accessor exceeds resource limits");
        auto loaded = load_gltf_mesh(path);
        require(loaded.succeeded() && loaded.skeletons.size() == 1 && loaded.skin_index == 0,
                "Animated mesh import failed");
        animated_mesh_asset asset;
        asset.mesh = std::move(loaded.mesh);
        const auto& imported = loaded.skeletons.front();
        const auto& nodes = document.at("nodes");
        const auto joint_nodes = document.at("skins").at(0).at("joints").get<std::vector<std::size_t>>();
        require(!joint_nodes.empty() && joint_nodes.size() == imported.joints.size() &&
                    joint_nodes.size() <= maximum_joints,
                "Invalid GLB skin joints");
        std::vector<std::uint32_t> remap(joint_nodes.size(), animation::invalid_joint_index);
        std::vector<std::size_t> order;
        // Topologically order joints and remap both tracks and vertex influences into the evaluator's index space.
        while (order.size() < joint_nodes.size())
        {
            bool progress = false;
            for (std::size_t index = 0; index < joint_nodes.size(); ++index)
            {
                require(joint_nodes[index] < nodes.size() && !nodes.at(joint_nodes[index]).contains("matrix"),
                        "Animated joints require TRS transforms");
                if (remap[index] != animation::invalid_joint_index) continue;
                const auto parent = imported.joints[index].parent;
                require(parent < static_cast<std::int32_t>(joint_nodes.size()), "Invalid GLB joint parent");
                if (parent >= 0 && remap[parent] == animation::invalid_joint_index) continue;
                remap[index] = static_cast<std::uint32_t>(order.size());
                order.push_back(index);
                progress = true;
            }
            require(progress, "Cyclic GLB joint hierarchy");
        }
        std::unordered_set<std::size_t> unique_nodes(joint_nodes.begin(), joint_nodes.end());
        require(unique_nodes.size() == joint_nodes.size(), "Duplicate GLB joint node");
        for (std::size_t node = 0; node < nodes.size(); ++node)
        {
            for (auto child : nodes.at(node).value("children", std::vector<std::size_t>{}))
                require(!unique_nodes.contains(child) || unique_nodes.contains(node),
                        "Non-joint ancestors require baking before animation import");
            if (nodes.at(node).contains("mesh"))
                require(!nodes.at(node).contains("matrix") && !nodes.at(node).contains("translation") &&
                            !nodes.at(node).contains("rotation") && !nodes.at(node).contains("scale"),
                        "Bake skinned mesh node transforms before import");
        }
        for (auto index : order)
        {
            const auto& joint = imported.joints[index];
            asset.skeleton.joints.push_back({joint.name,
                                             joint.parent < 0 ? animation::invalid_joint_index : remap[joint.parent],
                                             {joint.bind_position, joint.bind_rotation, joint.bind_scale}});
            asset.skeleton.inverse_bind_matrices.push_back(joint.inverse_bind_matrix);
        }
        for (auto& vertex : asset.mesh.skin_vertices)
            for (std::size_t influence = 0; influence < 4; ++influence)
            {
                require(vertex.joint_weights[influence] == 0.0F || vertex.joint_indices[influence] < remap.size(),
                        "Unknown GLB skin joint");
                vertex.joint_indices[influence] =
                    vertex.joint_weights[influence] == 0.0F ? 0 : remap[vertex.joint_indices[influence]];
            }
        for (const auto& source : document.at("animations"))
        {
            animation::animation_clip_definition clip;
            clip.name = source.value("name", "Clip " + std::to_string(asset.clips.size()));
            clip.looping = source.value("extras", json::object()).value("arcLooping", false);
            std::unordered_set<std::string> channels;
            for (const auto& channel : source.at("channels"))
            {
                const auto node = channel.at("target").at("node").get<std::size_t>();
                const auto found = std::ranges::find(joint_nodes, node);
                require(found != joint_nodes.end(), "Animation channel references a non-joint node");
                const auto joint = remap[static_cast<std::size_t>(found - joint_nodes.begin())];
                const auto property = channel.at("target").at("path").get<std::string>();
                require((property == "translation" || property == "rotation" || property == "scale") &&
                            channels.insert(std::to_string(joint) + property).second,
                        "Unsupported/duplicate animation channel");
                const auto& sampler = source.at("samplers").at(channel.at("sampler").get<std::size_t>());
                require(sampler.value("interpolation", "LINEAR") == "LINEAR",
                        "Animation import currently requires LINEAR interpolation");
                const auto times =
                    accessor_floats(document, binary, sampler.at("input").get<std::size_t>(), "SCALAR", 1);
                const auto values =
                    accessor_floats(document, binary, sampler.at("output").get<std::size_t>(),
                                    property == "rotation" ? "VEC4" : "VEC3", property == "rotation" ? 4 : 3);
                const auto components = property == "rotation" ? 4U : 3U;
                require(values.size() == times.size() * components, "Animation input/output counts differ");
                auto track = std::ranges::find(clip.tracks, joint, &animation::joint_track::joint);
                if (track == clip.tracks.end())
                {
                    clip.tracks.push_back({.joint = joint});
                    track = clip.tracks.end() - 1;
                }
                float previous = -1.0F;
                for (std::size_t key = 0; key < times.size(); ++key)
                {
                    require(times[key] >= 0.0F && times[key] > previous, "GLB key times must increase");
                    previous = times[key];
                    const auto offset = key * components;
                    if (property == "rotation")
                        track->rotations.push_back(
                            {times[key], {values[offset], values[offset + 1], values[offset + 2], values[offset + 3]}});
                    else if (property == "translation")
                        track->translations.push_back(
                            {times[key], {values[offset], values[offset + 1], values[offset + 2]}});
                    else
                        track->scales.push_back({times[key], {values[offset], values[offset + 1], values[offset + 2]}});
                    clip.duration_seconds = std::max(clip.duration_seconds, times[key]);
                }
            }
            for (const auto& event : source.value("extras", json::object()).value("arcEvents", json::array()))
                clip.events.push_back({event.at("time").get<float>(), event.at("name").get<std::string>()});
            asset.clips.push_back(std::move(clip));
        }
        validate_asset(asset);
        return result::success(std::move(asset));
    }
    catch (const std::exception& error)
    {
        return result::failure(error.what());
    }
}
} // namespace arc::render
