#pragma once

#include <arc/physics/world.h>

#include <cstddef>
#include <string_view>
#include <vector>

namespace arc::physics
{
struct triangle_collision_mesh
{
    std::vector<math::vector3f> vertices;
    std::vector<std::uint32_t> indices;
};

struct collision_asset
{
    std::variant<box_shape, sphere_shape, capsule_shape, triangle_collision_mesh> geometry;
};

/** Authored .arccollision JSON -> canonical, versioned, backend-neutral CBOR.
 * Solver-specific acceleration structures are built at load, so packages are
 * independent of Jolt serialization versions and contain no source paths.
 */
[[nodiscard]] world_result<std::vector<std::byte>> cook_collision_asset(std::string_view source);
[[nodiscard]] world_result<collision_asset> decode_collision_asset(std::span<const std::byte> cooked);
[[nodiscard]] world_result<shape_handle> create_collision_shape(world& world, const collision_asset& asset);
} // namespace arc::physics
