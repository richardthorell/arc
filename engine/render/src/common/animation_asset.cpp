#include <arc/render/animation_asset.h>

#include "animation_asset_internal.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <limits>

namespace arc::render
{
namespace
{
using json = nlohmann::json;
using animation_asset_detail::maximum_bytes;
using animation_asset_detail::maximum_joints;
using animation_asset_detail::require;
using animation_asset_detail::validate_asset;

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
} // namespace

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
