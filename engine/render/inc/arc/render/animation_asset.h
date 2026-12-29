#pragma once

#include <arc/animation/animation.h>
#include <arc/core/result.h>
#include <arc/render/mesh.h>

#include <optional>

namespace arc::render
{
/** Version-one uncompressed animated geometry, sharing the animation evaluator's definitions.
 * The import surface deliberately supports one embedded GLB mesh/skin, TRS joints and LINEAR clips.
 * Unsupported interpolation, morph animation and non-joint ancestors fail explicitly. */
struct animated_mesh_asset
{
    mesh_data mesh;
    animation::skeleton_definition skeleton;
    std::vector<animation::animation_clip_definition> clips;
};

/** A valid static GLB returns an empty optional. Malformed/unsupported animated inputs return an error. */
[[nodiscard]] core::result<std::optional<animated_mesh_asset>, std::string>
import_animated_glb(const std::filesystem::path& path);

/** Versioned, bounded cooked representation, independent of source files and graphics backends. */
[[nodiscard]] core::result<std::vector<std::byte>, std::string>
encode_animation_asset(const animated_mesh_asset& asset);
[[nodiscard]] core::result<animated_mesh_asset, std::string> decode_animation_asset(std::span<const std::byte> bytes);
} // namespace arc::render
