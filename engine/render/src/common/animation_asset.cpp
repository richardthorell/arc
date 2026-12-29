#include <arc/render/animation_asset.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace arc::render
{
namespace
{
using json = nlohmann::json;
constexpr std::size_t maximum_bytes = 32 * 1024 * 1024;
constexpr std::size_t maximum_joints = 1024;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

std::uint32_t exact_uint32(const json& value)
{
    require(value.is_number_integer() && (value.is_number_unsigned() || value.get<std::int64_t>() >= 0),
            "Animation indices must be nonnegative integers");
    const auto number = value.get<std::uint64_t>();
    require(number <= std::numeric_limits<std::uint32_t>::max(), "Animation index exceeds uint32 range");
    return static_cast<std::uint32_t>(number);
}

template <std::size_t N, class T> json vector_json(const T& value)
{
    auto result = json::array();
    for (std::size_t index = 0; index < N; ++index)
        result.push_back(value[index]);
    return result;
}

template <std::size_t N, class T> void read_vector(const json& source, T& output)
{
    require(source.is_array() && source.size() == N, "Invalid animation vector");
    for (std::size_t index = 0; index < N; ++index)
    {
        output[index] = source.at(index).get<float>();
        require(std::isfinite(output[index]), "Non-finite animation value");
    }
}

template <std::size_t N, class T> json keys_json(const std::vector<animation::keyframe<T>>& keys)
{
    auto result = json::array();
    for (const auto& key : keys)
        result.push_back({key.time_seconds, vector_json<N>(key.value)});
    return result;
}

template <std::size_t N, class T> void read_keys(const json& source, std::vector<animation::keyframe<T>>& output)
{
    require(source.is_array() && source.size() <= 100000, "Invalid animation key count");
    for (const auto& entry : source)
    {
        animation::keyframe<T> key;
        require(entry.is_array() && entry.size() == 2, "Invalid animation key");
        key.time_seconds = entry.at(0).get<float>();
        read_vector<N>(entry.at(1), key.value);
        output.push_back(key);
    }
}

void validate_asset(const animated_mesh_asset& asset)
{
    require(animation::validate(asset.skeleton) == animation::validation_error::none &&
                asset.skeleton.joints.size() <= maximum_joints &&
                asset.skeleton.inverse_bind_matrices.size() == asset.skeleton.joints.size(),
            "Invalid animated skeleton");
    require(!asset.clips.empty() && asset.clips.size() <= 256, "Invalid animation clip count");
    std::vector<bool> parents(asset.skeleton.joints.size());
    for (const auto& joint : asset.skeleton.joints)
        if (joint.parent != animation::invalid_joint_index) parents[joint.parent] = true;
    const auto uniform = [](const math::vector3f& scale) { return scale[0] == scale[1] && scale[1] == scale[2]; };
    for (std::size_t index = 0; index < parents.size(); ++index)
        require(!parents[index] || uniform(asset.skeleton.joints[index].bind_pose.scale),
                "Bake non-uniform parent joint scaling before animation import");
    std::unordered_set<std::string> names;
    for (const auto& clip : asset.clips)
    {
        require(!clip.name.empty() && names.insert(clip.name).second &&
                    animation::validate(clip, asset.skeleton) == animation::validation_error::none,
                "Invalid animation clip");
        for (const auto& track : clip.tracks)
            if (parents[track.joint])
                for (const auto& key : track.scales)
                    require(uniform(key.value), "Bake animated non-uniform parent scaling before import");
    }
    require(!asset.mesh.vertices.empty() && asset.mesh.vertices.size() <= 1000000 &&
                asset.mesh.skin_vertices.size() == asset.mesh.vertices.size() && !asset.mesh.indices.empty() &&
                asset.mesh.indices.size() % 3 == 0,
            "Invalid animated geometry");
    for (const auto& vertex : asset.mesh.vertices)
    {
        for (float value : vertex.position)
            require(std::isfinite(value), "Invalid animated vertex");
        for (float value : vertex.normal)
            require(std::isfinite(value), "Invalid animated normal");
        for (float value : vertex.tangent)
            require(std::isfinite(value), "Invalid animated tangent");
        for (float value : vertex.texcoord)
            require(std::isfinite(value), "Invalid animated texcoord");
        for (float value : vertex.color)
            require(std::isfinite(value), "Invalid animated color");
    }
    for (const auto& skin : asset.mesh.skin_vertices)
    {
        float total{};
        for (std::size_t index = 0; index < 4; ++index)
        {
            const float weight = skin.joint_weights[index];
            require(std::isfinite(weight) && weight >= 0.0F && skin.joint_indices[index] < asset.skeleton.joints.size(),
                    "Invalid skin influence");
            total += weight;
        }
        require(std::isfinite(total) && total > 0.0F, "Skin vertex has no usable weights");
    }
    for (auto index : asset.mesh.indices)
        require(index < asset.mesh.vertices.size(), "Invalid animated triangle");
}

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

core::result<std::vector<std::byte>, std::string> encode_animation_asset(const animated_mesh_asset& asset)
{
    using result = core::result<std::vector<std::byte>, std::string>;
    try
    {
        validate_asset(asset);
        json document{{"format", "ARC_ANIMATION"}, {"version", 1}, {"name", asset.mesh.name}};
        document["vertices"] = json::array();
        document["skin"] = json::array();
        for (const auto& vertex : asset.mesh.vertices)
            document["vertices"].push_back({vector_json<3>(vertex.position), vector_json<3>(vertex.normal),
                                            vector_json<4>(vertex.tangent), vector_json<2>(vertex.texcoord),
                                            vector_json<4>(vertex.color)});
        for (const auto& vertex : asset.mesh.skin_vertices)
            document["skin"].push_back({vector_json<4>(vertex.joint_indices), vector_json<4>(vertex.joint_weights)});
        document["indices"] = asset.mesh.indices;
        document["joints"] = json::array();
        for (std::size_t index = 0; index < asset.skeleton.joints.size(); ++index)
        {
            const auto& joint = asset.skeleton.joints[index];
            auto matrix = json::array();
            for (std::size_t row = 0; row < 4; ++row)
                for (std::size_t column = 0; column < 4; ++column)
                    matrix.push_back(asset.skeleton.inverse_bind_matrices[index](row, column));
            document["joints"].push_back({{"name", joint.name},
                                          {"parent", joint.parent},
                                          {"translation", vector_json<3>(joint.bind_pose.translation)},
                                          {"rotation", vector_json<4>(joint.bind_pose.rotation)},
                                          {"scale", vector_json<3>(joint.bind_pose.scale)},
                                          {"inverseBind", matrix}});
        }
        document["clips"] = json::array();
        for (const auto& clip : asset.clips)
        {
            json entry{{"name", clip.name},
                       {"duration", clip.duration_seconds},
                       {"looping", clip.looping},
                       {"tracks", json::array()},
                       {"events", json::array()}};
            for (const auto& track : clip.tracks)
                entry["tracks"].push_back({{"joint", track.joint},
                                           {"translations", keys_json<3>(track.translations)},
                                           {"rotations", keys_json<4>(track.rotations)},
                                           {"scales", keys_json<3>(track.scales)}});
            for (const auto& event : clip.events)
                entry["events"].push_back({{"time", event.time_seconds}, {"name", event.name}});
            document["clips"].push_back(std::move(entry));
        }
        const auto encoded = json::to_cbor(document);
        require(encoded.size() <= maximum_bytes, "Cooked animation exceeds size limit");
        std::vector<std::byte> bytes(encoded.size());
        std::memcpy(bytes.data(), encoded.data(), encoded.size());
        return result::success(std::move(bytes));
    }
    catch (const std::exception& error)
    {
        return result::failure(error.what());
    }
}

core::result<animated_mesh_asset, std::string> decode_animation_asset(std::span<const std::byte> bytes)
{
    using result = core::result<animated_mesh_asset, std::string>;
    try
    {
        require(!bytes.empty() && bytes.size() <= maximum_bytes, "Invalid cooked animation size");
        const auto document = json::from_cbor(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                                              reinterpret_cast<const std::uint8_t*>(bytes.data() + bytes.size()));
        require(document.at("format") == "ARC_ANIMATION" && exact_uint32(document.at("version")) == 1,
                "Unsupported cooked animation version");
        animated_mesh_asset asset;
        asset.mesh.name = document.at("name").get<std::string>();
        const auto& vertices = document.at("vertices");
        const auto& skin = document.at("skin");
        require(vertices.is_array() && !vertices.empty() && vertices.size() <= 1000000 && skin.is_array() &&
                    skin.size() == vertices.size(),
                "Invalid cooked vertex count");
        for (const auto& entry : vertices)
        {
            require(entry.is_array() && entry.size() == 5, "Invalid cooked vertex");
            mesh_vertex vertex;
            read_vector<3>(entry.at(0), vertex.position);
            read_vector<3>(entry.at(1), vertex.normal);
            read_vector<4>(entry.at(2), vertex.tangent);
            read_vector<2>(entry.at(3), vertex.texcoord);
            read_vector<4>(entry.at(4), vertex.color);
            asset.mesh.vertices.push_back(vertex);
        }
        for (const auto& entry : skin)
        {
            require(entry.is_array() && entry.size() == 2 && entry.at(0).size() == 4, "Invalid cooked skin");
            mesh_skin_vertex vertex;
            for (std::size_t index = 0; index < 4; ++index)
                vertex.joint_indices[index] = exact_uint32(entry.at(0).at(index));
            read_vector<4>(entry.at(1), vertex.joint_weights);
            asset.mesh.skin_vertices.push_back(vertex);
        }
        require(document.at("indices").is_array() && document.at("indices").size() <= 3000000,
                "Invalid cooked triangle count");
        for (const auto& index : document.at("indices"))
            asset.mesh.indices.push_back(exact_uint32(index));
        require(document.at("joints").is_array() && document.at("joints").size() <= maximum_joints,
                "Invalid cooked joint count");
        for (const auto& entry : document.at("joints"))
        {
            animation::skeleton_joint joint;
            joint.name = entry.at("name").get<std::string>();
            joint.parent = exact_uint32(entry.at("parent"));
            read_vector<3>(entry.at("translation"), joint.bind_pose.translation);
            read_vector<4>(entry.at("rotation"), joint.bind_pose.rotation);
            read_vector<3>(entry.at("scale"), joint.bind_pose.scale);
            const auto& values = entry.at("inverseBind");
            require(values.is_array() && values.size() == 16, "Invalid inverse bind matrix");
            math::matrix4f matrix;
            for (std::size_t row = 0; row < 4; ++row)
                for (std::size_t column = 0; column < 4; ++column)
                    matrix(row, column) = values.at(row * 4 + column).get<float>();
            asset.skeleton.joints.push_back(std::move(joint));
            asset.skeleton.inverse_bind_matrices.push_back(matrix);
        }
        require(document.at("clips").is_array() && document.at("clips").size() <= 256, "Invalid cooked clip count");
        for (const auto& entry : document.at("clips"))
        {
            animation::animation_clip_definition clip;
            clip.name = entry.at("name").get<std::string>();
            clip.duration_seconds = entry.at("duration").get<float>();
            clip.looping = entry.at("looping").get<bool>();
            require(entry.at("tracks").is_array() && entry.at("tracks").size() <= maximum_joints,
                    "Invalid cooked tracks");
            for (const auto& item : entry.at("tracks"))
            {
                animation::joint_track track;
                track.joint = exact_uint32(item.at("joint"));
                read_keys<3>(item.at("translations"), track.translations);
                read_keys<4>(item.at("rotations"), track.rotations);
                read_keys<3>(item.at("scales"), track.scales);
                clip.tracks.push_back(std::move(track));
            }
            require(entry.at("events").is_array() && entry.at("events").size() <= 100000, "Invalid cooked events");
            for (const auto& event : entry.at("events"))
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
