#pragma once

#include <arc/render/animation_asset.h>

#include <cmath>
#include <stdexcept>
#include <unordered_set>

// Import and cooked decoding must enforce the same limits without pulling
// source-file/texture import implementations into the runtime codec object.
namespace arc::render::animation_asset_detail
{
inline constexpr std::size_t maximum_bytes = 32 * 1024 * 1024;
inline constexpr std::size_t maximum_joints = 1024;

inline void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

inline void validate_asset(const animated_mesh_asset& asset)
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
} // namespace arc::render::animation_asset_detail
