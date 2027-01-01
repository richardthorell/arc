#include <arc/physics/collision_asset.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace arc::physics
{
namespace
{
constexpr std::string_view magic = "ARC_COLLISION_1";
constexpr std::size_t max_bytes = 64 * 1024 * 1024;
using json = nlohmann::json;

bool read_vector(const json& value, math::vector3f& output)
{
    if (!value.is_array() || value.size() != 3) return false;
    for (std::size_t i = 0; i < 3; ++i)
    {
        if (!value[i].is_number()) return false;
        output[i] = value[i].get<float>();
        if (!std::isfinite(output[i])) return false;
    }
    return true;
}
bool positive(const json& source, const char* key, float& value)
{
    const auto found = source.find(key);
    if (found == source.end() || !found->is_number()) return false;
    value = found->get<float>();
    return std::isfinite(value) && value > 0.0f;
}
world_result<collision_asset> parse(const json& source)
{
    using result = world_result<collision_asset>;
    if (!source.is_object() || !source.contains("version") || source["version"] != 1 || !source.contains("kind") ||
        !source["kind"].is_string())
        return result::failure("Unsupported collision asset document version or kind");
    const auto kind = source["kind"].get<std::string>();
    collision_asset asset;
    if (kind == "box")
    {
        box_shape shape;
        if (!source.contains("halfExtents") || !read_vector(source["halfExtents"], shape.half_extents) ||
            shape.half_extents[0] <= 0 || shape.half_extents[1] <= 0 || shape.half_extents[2] <= 0)
            return result::failure("Invalid collision box extents");
        asset.geometry = shape;
    }
    else if (kind == "sphere")
    {
        sphere_shape shape;
        if (!positive(source, "radius", shape.radius)) return result::failure("Invalid collision sphere radius");
        asset.geometry = shape;
    }
    else if (kind == "capsule")
    {
        capsule_shape shape;
        if (!positive(source, "radius", shape.radius) || !positive(source, "halfHeight", shape.half_height))
            return result::failure("Invalid collision capsule dimensions");
        asset.geometry = shape;
    }
    else if (kind == "mesh")
    {
        if (!source.contains("vertices") || !source["vertices"].is_array() || source["vertices"].empty() ||
            source["vertices"].size() > 1'000'000 || !source.contains("indices") || !source["indices"].is_array() ||
            source["indices"].empty() || source["indices"].size() > 3'000'000 || source["indices"].size() % 3 != 0)
            return result::failure("Invalid collision mesh counts");
        triangle_collision_mesh mesh;
        mesh.vertices.resize(source["vertices"].size());
        for (std::size_t i = 0; i < mesh.vertices.size(); ++i)
            if (!read_vector(source["vertices"][i], mesh.vertices[i]))
                return result::failure("Invalid collision vertex");
        mesh.indices.reserve(source["indices"].size());
        for (const auto& index : source["indices"])
        {
            if (!index.is_number_unsigned() || index.get<std::uint64_t>() >= mesh.vertices.size())
                return result::failure("Collision mesh index is outside its vertices");
            mesh.indices.push_back(index.get<std::uint32_t>());
        }
        asset.geometry = std::move(mesh);
    }
    else
        return result::failure("Unknown collision geometry kind");
    return result::success(std::move(asset));
}
json document(const collision_asset& asset)
{
    return std::visit(
        [](const auto& shape)
        {
            json value{{"version", 1}};
            using type = std::decay_t<decltype(shape)>;
            if constexpr (std::is_same_v<type, box_shape>)
            {
                value["kind"] = "box";
                value["halfExtents"] = {shape.half_extents[0], shape.half_extents[1], shape.half_extents[2]};
            }
            else if constexpr (std::is_same_v<type, sphere_shape>)
            {
                value["kind"] = "sphere";
                value["radius"] = shape.radius;
            }
            else if constexpr (std::is_same_v<type, capsule_shape>)
            {
                value["kind"] = "capsule";
                value["radius"] = shape.radius;
                value["halfHeight"] = shape.half_height;
            }
            else
            {
                value["kind"] = "mesh";
                value["vertices"] = json::array();
                for (const auto& vertex : shape.vertices)
                    value["vertices"].push_back({vertex[0], vertex[1], vertex[2]});
                value["indices"] = shape.indices;
            }
            return value;
        },
        asset.geometry);
}
} // namespace

world_result<std::vector<std::byte>> cook_collision_asset(std::string_view source)
{
    using result = world_result<std::vector<std::byte>>;
    if (source.size() > max_bytes) return result::failure("Collision source exceeds the size limit");
    const auto parsed = parse(json::parse(source, nullptr, false));
    if (!parsed) return result::failure(parsed.error());
    const auto encoded = json::to_cbor(document(parsed.value()));
    std::vector<std::byte> bytes;
    bytes.reserve(magic.size() + encoded.size());
    for (const auto value : magic)
        bytes.push_back(static_cast<std::byte>(value));
    for (const auto value : encoded)
        bytes.push_back(static_cast<std::byte>(value));
    return result::success(std::move(bytes));
}
world_result<collision_asset> decode_collision_asset(std::span<const std::byte> cooked)
{
    if (cooked.size() <= magic.size() || cooked.size() > max_bytes ||
        !std::equal(magic.begin(), magic.end(), cooked.begin(),
                    [](char a, std::byte b) { return static_cast<std::byte>(a) == b; }))
        return world_result<collision_asset>::failure("Invalid cooked collision header or size");
    const auto* begin = reinterpret_cast<const std::uint8_t*>(cooked.data() + magic.size());
    return parse(json::from_cbor(begin, begin + cooked.size() - magic.size(), true, false));
}
world_result<shape_handle> create_collision_shape(world& world, const collision_asset& asset)
{
    return std::visit(
        [&](const auto& shape)
        {
            if constexpr (std::is_same_v<std::decay_t<decltype(shape)>, triangle_collision_mesh>)
                return world.create_mesh_shape(shape.vertices, shape.indices);
            else
                return world.create_shape(shape);
        },
        asset.geometry);
}
} // namespace arc::physics
