#include <arc/render/mesh.h>
#include <arc/render/texture.h>

#if defined(ARC_RENDER_HAS_UFBX)
#include <ufbx.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>

namespace arc::render
{
namespace
{

std::string lowercase(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

struct buffer_view
{
    std::size_t byte_offset{};
    std::size_t byte_length{};
    std::size_t byte_stride{};
};

struct accessor
{
    std::size_t buffer_view_index{};
    std::size_t byte_offset{};
    std::uint32_t component_type{};
    std::size_t count{};
    std::string type;
    bool normalized{};
};

struct primitive
{
    std::size_t position_accessor{};
    std::size_t normal_accessor{};
    std::size_t texcoord_accessor{};
    std::size_t joints_accessor{};
    std::size_t weights_accessor{};
    std::size_t index_accessor{};
    std::size_t material_index{material_texture_indices::invalid};
    bool has_normal{};
    bool has_texcoord{};
    bool has_skin{};
};

std::uint32_t read_u32_le(const std::vector<std::byte>& bytes, std::size_t offset)
{
    if (offset + sizeof(std::uint32_t) > bytes.size()) return 0;

    std::uint32_t result{};
    std::memcpy(&result, bytes.data() + offset, sizeof(result));
    return result;
}

std::optional<std::string> read_file(const std::filesystem::path& path, std::vector<std::byte>& bytes)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) return "failed to open mesh file";

    file.seekg(0, std::ios::end);
    const auto size = file.tellg();
    if (size <= 0) return "mesh file is empty";

    bytes.resize(static_cast<std::size_t>(size));
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!file) return "failed to read mesh file";

    return std::nullopt;
}

std::string trim_json_padding(std::string value)
{
    while (!value.empty() && value.back() == ' ')
        value.pop_back();
    return value;
}

mesh_load_result read_glb_chunks(const std::vector<std::byte>& bytes, std::string& json,
                                 std::span<const std::byte>& bin)
{
    if (bytes.size() < 20) return {.message = "GLB file is too small"};
    if (read_u32_le(bytes, 0) != 0x46546C67) return {.message = "file is not a GLB mesh"};
    if (read_u32_le(bytes, 4) != 2) return {.message = "only GLB version 2 is supported"};

    const std::uint32_t total_length = read_u32_le(bytes, 8);
    if (total_length > bytes.size()) return {.message = "GLB length exceeds file size"};

    std::size_t cursor = 12;
    while (cursor + 8 <= total_length)
    {
        const std::uint32_t chunk_length = read_u32_le(bytes, cursor);
        const std::uint32_t chunk_type = read_u32_le(bytes, cursor + 4);
        cursor += 8;
        if (cursor + chunk_length > bytes.size()) return {.message = "GLB chunk exceeds file size"};

        if (chunk_type == 0x4E4F534A)
        {
            json.assign(reinterpret_cast<const char*>(bytes.data() + cursor),
                        reinterpret_cast<const char*>(bytes.data() + cursor + chunk_length));
            json = trim_json_padding(std::move(json));
        }
        else if (chunk_type == 0x004E4942)
        {
            bin = std::span<const std::byte>(bytes.data() + cursor, chunk_length);
        }
        cursor += chunk_length;
    }

    if (json.empty()) return {.message = "GLB JSON chunk is missing"};
    if (bin.empty()) return {.message = "GLB binary chunk is missing"};
    return {};
}

std::optional<std::string> extract_array(std::string_view json, std::string_view key)
{
    // Each caller supplies an object (or the objects inside an array). A nested
    // scene's "nodes" member must never shadow the document's node definitions.
    std::size_t array_begin = std::string_view::npos;
    int objects = 0, arrays = 0;
    for (std::size_t index = 0; index < json.size(); ++index)
    {
        const char character = json[index];
        if (character == '"')
        {
            const auto begin = ++index;
            while (index < json.size() && json[index] != '"')
            {
                if (json[index] == '\\') ++index;
                ++index;
            }
            if (index >= json.size()) return std::nullopt;
            if (objects != 1 || arrays != 0 || json.substr(begin, index - begin) != key) continue;
            auto value = index + 1;
            while (value < json.size() && std::isspace(static_cast<unsigned char>(json[value])))
                ++value;
            if (value == json.size() || json[value++] != ':') continue;
            while (value < json.size() && std::isspace(static_cast<unsigned char>(json[value])))
                ++value;
            if (value == json.size() || json[value] != '[') return std::nullopt;
            array_begin = value;
            break;
        }
        if (character == '{')
            ++objects;
        else if (character == '}')
            --objects;
        else if (character == '[')
            ++arrays;
        else if (character == ']')
            --arrays;
    }
    if (array_begin == std::string_view::npos) return std::nullopt;

    int depth = 0;
    for (std::size_t index = array_begin; index < json.size(); ++index)
    {
        if (json[index] == '"')
        {
            for (++index; index < json.size() && json[index] != '"'; ++index)
                if (json[index] == '\\') ++index;
        }
        else if (json[index] == '[')
            ++depth;
        else if (json[index] == ']')
        {
            --depth;
            if (depth == 0) return std::string(json.substr(array_begin + 1, index - array_begin - 1));
        }
    }

    return std::nullopt;
}

std::vector<std::string> extract_objects(std::string_view array)
{
    std::vector<std::string> result;
    int depth = 0;
    std::size_t object_begin = std::string_view::npos;

    for (std::size_t index = 0; index < array.size(); ++index)
    {
        if (array[index] == '"')
        {
            for (++index; index < array.size() && array[index] != '"'; ++index)
                if (array[index] == '\\') ++index;
        }
        else if (array[index] == '{')
        {
            if (depth == 0) object_begin = index;
            ++depth;
        }
        else if (array[index] == '}')
        {
            --depth;
            if (depth == 0 && object_begin != std::string_view::npos)
            {
                result.emplace_back(array.substr(object_begin, index - object_begin + 1));
                object_begin = std::string_view::npos;
            }
        }
    }

    return result;
}

std::optional<std::size_t> parse_size(std::string_view object, std::string_view key)
{
    const std::regex pattern("\"" + std::string(key) + "\"\\s*:\\s*(\\d+)");
    std::cmatch match;
    if (!std::regex_search(object.data(), object.data() + object.size(), match, pattern)) return std::nullopt;
    return static_cast<std::size_t>(std::stoull(match[1].str()));
}

std::optional<std::string> parse_string(std::string_view object, std::string_view key)
{
    const std::regex pattern("\"" + std::string(key) + "\"\\s*:\\s*\"([^\"]+)\"");
    std::cmatch match;
    if (!std::regex_search(object.data(), object.data() + object.size(), match, pattern)) return std::nullopt;
    return match[1].str();
}

std::optional<float> parse_float(std::string_view object, std::string_view key)
{
    const std::regex pattern("\"" + std::string(key) + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)");
    std::cmatch match;
    if (!std::regex_search(object.data(), object.data() + object.size(), match, pattern)) return std::nullopt;
    return std::stof(match[1].str());
}

std::optional<bool> parse_bool(std::string_view object, std::string_view key)
{
    const std::regex pattern("\"" + std::string(key) + "\"\\s*:\\s*(true|false)");
    std::cmatch match;
    if (!std::regex_search(object.data(), object.data() + object.size(), match, pattern)) return std::nullopt;
    return match[1].str() == "true";
}

std::optional<std::string> extract_object_for_key(std::string_view json, std::string_view key)
{
    const auto key_pos = json.find('"' + std::string(key) + '"');
    if (key_pos == std::string_view::npos) return std::nullopt;

    const auto object_begin = json.find('{', key_pos);
    if (object_begin == std::string_view::npos) return std::nullopt;

    int depth = 0;
    for (std::size_t index = object_begin; index < json.size(); ++index)
    {
        if (json[index] == '{')
            ++depth;
        else if (json[index] == '}')
        {
            --depth;
            if (depth == 0) return std::string(json.substr(object_begin, index - object_begin + 1));
        }
    }
    return std::nullopt;
}

std::optional<std::vector<float>> parse_float_array(std::string_view object, std::string_view key)
{
    const auto key_pos = object.find('"' + std::string(key) + '"');
    if (key_pos == std::string_view::npos) return std::nullopt;

    const auto begin = object.find('[', key_pos);
    const auto end = object.find(']', begin);
    if (begin == std::string_view::npos || end == std::string_view::npos || end <= begin) return std::nullopt;

    std::vector<float> values;
    const std::string body(object.substr(begin + 1, end - begin - 1));
    const std::regex number("-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?");
    for (std::sregex_iterator it(body.begin(), body.end(), number), last; it != last; ++it)
        values.push_back(std::stof((*it)[0].str()));
    return values;
}

std::size_t parse_texture_index(std::string_view object, std::string_view key)
{
    const auto texture_object = extract_object_for_key(object, key);
    if (!texture_object) return material_texture_indices::invalid;
    return parse_size(*texture_object, "index").value_or(material_texture_indices::invalid);
}

std::vector<buffer_view> parse_buffer_views(std::string_view json)
{
    std::vector<buffer_view> result;
    const auto array = extract_array(json, "bufferViews");
    if (!array) return result;

    for (const auto& object : extract_objects(*array))
    {
        result.push_back({.byte_offset = parse_size(object, "byteOffset").value_or(0),
                          .byte_length = parse_size(object, "byteLength").value_or(0),
                          .byte_stride = parse_size(object, "byteStride").value_or(0)});
    }
    return result;
}

std::vector<accessor> parse_accessors(std::string_view json)
{
    std::vector<accessor> result;
    const auto array = extract_array(json, "accessors");
    if (!array) return result;

    for (const auto& object : extract_objects(*array))
    {
        result.push_back({.buffer_view_index = parse_size(object, "bufferView").value_or(static_cast<std::size_t>(-1)),
                          .byte_offset = parse_size(object, "byteOffset").value_or(0),
                          .component_type = static_cast<std::uint32_t>(parse_size(object, "componentType").value_or(0)),
                          .count = parse_size(object, "count").value_or(0),
                          .type = parse_string(object, "type").value_or(""),
                          .normalized = parse_bool(object, "normalized").value_or(false)});
    }
    return result;
}

std::optional<primitive> parse_first_primitive(std::string_view json)
{
    const auto meshes = extract_array(json, "meshes");
    if (!meshes) return std::nullopt;
    const auto primitives = extract_array(*meshes, "primitives");
    if (!primitives) return std::nullopt;
    const auto objects = extract_objects(*primitives);
    if (objects.empty()) return std::nullopt;

    const auto& object = objects.front();
    primitive result{};
    result.position_accessor = parse_size(object, "POSITION").value_or(static_cast<std::size_t>(-1));
    result.normal_accessor = parse_size(object, "NORMAL").value_or(0);
    result.texcoord_accessor = parse_size(object, "TEXCOORD_0").value_or(0);
    result.joints_accessor = parse_size(object, "JOINTS_0").value_or(0);
    result.weights_accessor = parse_size(object, "WEIGHTS_0").value_or(0);
    result.index_accessor = parse_size(object, "indices").value_or(static_cast<std::size_t>(-1));
    result.material_index = parse_size(object, "material").value_or(material_texture_indices::invalid);
    result.has_normal = object.find("\"NORMAL\"") != std::string::npos;
    result.has_texcoord = object.find("\"TEXCOORD_0\"") != std::string::npos;
    result.has_skin =
        object.find("\"JOINTS_0\"") != std::string::npos && object.find("\"WEIGHTS_0\"") != std::string::npos;
    return result;
}

std::vector<std::size_t> parse_texture_sources(std::string_view json)
{
    std::vector<std::size_t> result;
    const auto array = extract_array(json, "textures");
    if (!array) return result;

    for (const auto& object : extract_objects(*array))
        result.push_back(parse_size(object, "source").value_or(material_texture_indices::invalid));
    return result;
}

std::vector<texture_data> parse_images(std::string_view json, const std::vector<buffer_view>& views,
                                       std::span<const std::byte> bin)
{
    std::vector<texture_data> result;
    const auto array = extract_array(json, "images");
    if (!array) return result;

    for (const auto& object : extract_objects(*array))
    {
        texture_data texture;
        texture.name = parse_string(object, "name").value_or("");
        texture.mime_type = parse_string(object, "mimeType").value_or("");
        const auto view_index = parse_size(object, "bufferView");
        if (view_index && *view_index < views.size())
        {
            const auto& view = views[*view_index];
            if (view.byte_offset <= bin.size() && view.byte_length <= bin.size() - view.byte_offset)
            {
                texture.encoded.assign(bin.begin() + static_cast<std::ptrdiff_t>(view.byte_offset),
                                       bin.begin() + static_cast<std::ptrdiff_t>(view.byte_offset + view.byte_length));
            }
        }
        result.push_back(std::move(texture));
    }
    return result;
}

std::size_t texture_image_index(const std::vector<std::size_t>& texture_sources, std::size_t texture_index)
{
    if (texture_index == material_texture_indices::invalid || texture_index >= texture_sources.size())
        return material_texture_indices::invalid;
    return texture_sources[texture_index];
}

std::vector<material_import> parse_materials(std::string_view json, const std::vector<std::size_t>& texture_sources)
{
    std::vector<material_import> result;
    const auto array = extract_array(json, "materials");
    if (!array) return result;

    for (const auto& object : extract_objects(*array))
    {
        material_import import;
        import.material.name = parse_string(object, "name").value_or("");
        import.material.double_sided = parse_bool(object, "doubleSided").value_or(false);
        import.material.alpha_cutoff = parse_float(object, "alphaCutoff").value_or(0.5f);
        const auto alpha_mode = parse_string(object, "alphaMode").value_or("OPAQUE");
        if (alpha_mode == "MASK")
            import.material.alpha_mode = material_alpha_mode::masked;
        else if (alpha_mode == "BLEND")
            import.material.alpha_mode = material_alpha_mode::blend;

        if (const auto pbr = extract_object_for_key(object, "pbrMetallicRoughness"))
        {
            if (const auto base_color = parse_float_array(*pbr, "baseColorFactor");
                base_color && base_color->size() >= 4)
            {
                import.material.base_color =
                    math::vector4f{(*base_color)[0], (*base_color)[1], (*base_color)[2], (*base_color)[3]};
            }
            import.material.metallic = parse_float(*pbr, "metallicFactor").value_or(import.material.metallic);
            import.material.roughness = parse_float(*pbr, "roughnessFactor").value_or(import.material.roughness);
            import.textures.base_color =
                texture_image_index(texture_sources, parse_texture_index(*pbr, "baseColorTexture"));
            import.textures.metallic_roughness =
                texture_image_index(texture_sources, parse_texture_index(*pbr, "metallicRoughnessTexture"));
        }

        import.textures.normal = texture_image_index(texture_sources, parse_texture_index(object, "normalTexture"));
        import.textures.occlusion =
            texture_image_index(texture_sources, parse_texture_index(object, "occlusionTexture"));
        import.textures.emissive = texture_image_index(texture_sources, parse_texture_index(object, "emissiveTexture"));
        if (const auto normal_texture = extract_object_for_key(object, "normalTexture"))
            import.material.normal_scale = parse_float(*normal_texture, "scale").value_or(1.0f);
        if (const auto occlusion_texture = extract_object_for_key(object, "occlusionTexture"))
            import.material.occlusion_strength = parse_float(*occlusion_texture, "strength").value_or(1.0f);
        if (const auto emissive = parse_float_array(object, "emissiveFactor"); emissive && emissive->size() >= 3)
            import.material.emissive_factor = math::vector3f{(*emissive)[0], (*emissive)[1], (*emissive)[2]};

        if (const auto extensions = extract_object_for_key(object, "extensions"))
        {
            if (const auto clear_coat = extract_object_for_key(*extensions, "KHR_materials_clearcoat"))
            {
                import.material.clear_coat_factor = parse_float(*clear_coat, "clearcoatFactor").value_or(0.0f);
                import.material.clear_coat_roughness =
                    parse_float(*clear_coat, "clearcoatRoughnessFactor").value_or(0.0f);
                import.textures.clear_coat =
                    texture_image_index(texture_sources, parse_texture_index(*clear_coat, "clearcoatTexture"));
                import.textures.clear_coat_roughness =
                    texture_image_index(texture_sources, parse_texture_index(*clear_coat, "clearcoatRoughnessTexture"));
                import.textures.clear_coat_normal =
                    texture_image_index(texture_sources, parse_texture_index(*clear_coat, "clearcoatNormalTexture"));
                if (const auto normal = extract_object_for_key(*clear_coat, "clearcoatNormalTexture"))
                    import.material.clear_coat_normal_scale = parse_float(*normal, "scale").value_or(1.0f);
            }
            if (const auto transmission = extract_object_for_key(*extensions, "KHR_materials_transmission"))
            {
                import.material.transmission_factor = parse_float(*transmission, "transmissionFactor").value_or(0.0f);
                import.textures.transmission =
                    texture_image_index(texture_sources, parse_texture_index(*transmission, "transmissionTexture"));
                if (import.material.transmission_factor > 0.0f)
                    import.material.shading_model = material_shading_model::transmission;
            }
            if (const auto volume = extract_object_for_key(*extensions, "KHR_materials_volume"))
            {
                import.material.thickness_factor = parse_float(*volume, "thicknessFactor").value_or(0.0f);
                import.material.attenuation_distance =
                    parse_float(*volume, "attenuationDistance").value_or(import.material.attenuation_distance);
                if (const auto color = parse_float_array(*volume, "attenuationColor"); color && color->size() >= 3)
                {
                    import.material.attenuation_color = {(*color)[0], (*color)[1], (*color)[2]};
                }
                import.textures.thickness =
                    texture_image_index(texture_sources, parse_texture_index(*volume, "thicknessTexture"));
            }
            if (const auto ior = extract_object_for_key(*extensions, "KHR_materials_ior"))
                import.material.index_of_refraction =
                    parse_float(*ior, "ior").value_or(import.material.index_of_refraction);
            if (const auto anisotropy = extract_object_for_key(*extensions, "KHR_materials_anisotropy"))
            {
                import.material.anisotropy_factor = parse_float(*anisotropy, "anisotropyStrength").value_or(0.0f);
                import.material.anisotropy_rotation = parse_float(*anisotropy, "anisotropyRotation").value_or(0.0f);
                import.textures.anisotropy =
                    texture_image_index(texture_sources, parse_texture_index(*anisotropy, "anisotropyTexture"));
            }
            if (const auto emissive_strength = extract_object_for_key(*extensions, "KHR_materials_emissive_strength"))
            {
                import.material.emissive_strength =
                    parse_float(*emissive_strength, "emissiveStrength").value_or(import.material.emissive_strength);
            }
        }

        result.push_back(std::move(import));
    }
    return result;
}

std::size_t component_count(std::string_view type)
{
    if (type == "SCALAR") return 1;
    if (type == "VEC2") return 2;
    if (type == "VEC3") return 3;
    if (type == "VEC4") return 4;
    if (type == "MAT2") return 4;
    if (type == "MAT3") return 9;
    if (type == "MAT4") return 16;
    return 0;
}

std::size_t component_size(std::uint32_t component_type)
{
    switch (component_type)
    {
        case 5123:
            return sizeof(std::uint16_t);
        case 5121:
            return sizeof(std::uint8_t);
        case 5125:
            return sizeof(std::uint32_t);
        case 5126:
            return sizeof(float);
        default:
            return 0;
    }
}

math::vector2f vertex_uv(const mesh_vertex& vertex) noexcept
{
    return {vertex.texcoord[0], vertex.texcoord[1]};
}

math::vector3f vertex_position(const mesh_vertex& vertex) noexcept
{
    return {vertex.position[0], vertex.position[1], vertex.position[2]};
}

math::vector3f vertex_normal(const mesh_vertex& vertex) noexcept
{
    return {vertex.normal[0], vertex.normal[1], vertex.normal[2]};
}

math::vector3f vertex_tangent(const mesh_vertex& vertex) noexcept
{
    return {vertex.tangent[0], vertex.tangent[1], vertex.tangent[2]};
}

math::vector3f safe_normalize(const math::vector3f& value, math::vector3f fallback) noexcept
{
    if (math::length_squared(value) <= 0.000001f) return fallback;
    return math::normalize(value);
}

void accumulate_tangent(mesh_vertex& vertex, const math::vector3f& tangent) noexcept
{
    vertex.tangent[0] += tangent[0];
    vertex.tangent[1] += tangent[1];
    vertex.tangent[2] += tangent[2];
}

void generate_tangents(mesh_data& mesh)
{
    if (mesh.vertices.empty() || mesh.indices.size() < 3) return;

    std::vector<math::vector3f> bitangents(mesh.vertices.size());
    for (auto& vertex : mesh.vertices)
        vertex.tangent[0] = vertex.tangent[1] = vertex.tangent[2] = 0.0f;

    for (std::size_t index = 0; index + 2 < mesh.indices.size(); index += 3)
    {
        const auto i0 = mesh.indices[index + 0];
        const auto i1 = mesh.indices[index + 1];
        const auto i2 = mesh.indices[index + 2];
        if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size()) continue;

        auto& v0 = mesh.vertices[i0];
        auto& v1 = mesh.vertices[i1];
        auto& v2 = mesh.vertices[i2];
        const auto p0 = vertex_position(v0);
        const auto p1 = vertex_position(v1);
        const auto p2 = vertex_position(v2);
        const auto uv0 = vertex_uv(v0);
        const auto uv1 = vertex_uv(v1);
        const auto uv2 = vertex_uv(v2);
        const auto edge1 = math::sub(p1, p0);
        const auto edge2 = math::sub(p2, p0);
        const auto duv1 = math::sub(uv1, uv0);
        const auto duv2 = math::sub(uv2, uv0);
        const float determinant = duv1[0] * duv2[1] - duv2[0] * duv1[1];
        if (std::abs(determinant) <= 0.000001f) continue;

        const float inv_det = 1.0f / determinant;
        const auto tangent = math::mul(math::sub(math::mul(edge1, duv2[1]), math::mul(edge2, duv1[1])), inv_det);
        const auto bitangent = math::mul(math::sub(math::mul(edge2, duv1[0]), math::mul(edge1, duv2[0])), inv_det);
        accumulate_tangent(v0, tangent);
        accumulate_tangent(v1, tangent);
        accumulate_tangent(v2, tangent);
        for (const auto vertex_index : {i0, i1, i2})
            bitangents[vertex_index] = math::add(bitangents[vertex_index], bitangent);
    }

    for (std::size_t index = 0; index < mesh.vertices.size(); ++index)
    {
        auto& vertex = mesh.vertices[index];
        const auto normal = safe_normalize(vertex_normal(vertex), {0.0f, 1.0f, 0.0f});
        auto tangent = vertex_tangent(vertex);
        tangent = math::sub(tangent, math::mul(normal, math::dot(normal, tangent)));
        const auto axis =
            std::abs(normal[0]) < 0.9f ? math::vector3f{1.0f, 0.0f, 0.0f} : math::vector3f{0.0f, 1.0f, 0.0f};
        tangent = safe_normalize(tangent, safe_normalize(math::cross(axis, normal), {0.0f, 0.0f, 1.0f}));
        vertex.normal[0] = normal[0];
        vertex.normal[1] = normal[1];
        vertex.normal[2] = normal[2];
        vertex.tangent[0] = tangent[0];
        vertex.tangent[1] = tangent[1];
        vertex.tangent[2] = tangent[2];
        vertex.tangent[3] = math::dot(math::cross(normal, tangent), bitangents[index]) < 0.0f ? -1.0f : 1.0f;
    }
}

const std::byte* accessor_data(const accessor& value, const std::vector<buffer_view>& views,
                               std::span<const std::byte> bin, std::size_t& stride)
{
    if (value.buffer_view_index >= views.size()) return nullptr;

    const auto& view = views[value.buffer_view_index];
    const auto element_size = component_size(value.component_type) * component_count(value.type);
    stride = view.byte_stride == 0 ? element_size : view.byte_stride;
    const auto offset = view.byte_offset + value.byte_offset;
    if (offset >= bin.size() || offset + element_size > bin.size()) return nullptr;
    return bin.data() + offset;
}

bool read_vec_f32(const accessor& value, const std::vector<buffer_view>& views, std::span<const std::byte> bin,
                  std::size_t index, float* out, std::size_t count)
{
    if (value.component_type != 5126 || component_count(value.type) < count) return false;

    std::size_t stride{};
    const std::byte* base = accessor_data(value, views, bin, stride);
    if (!base || index >= value.count) return false;

    std::memcpy(out, base + index * stride, sizeof(float) * count);
    return true;
}

bool read_joint_indices(const accessor& value, const std::vector<buffer_view>& views, std::span<const std::byte> bin,
                        std::size_t index, std::uint32_t* out)
{
    if (value.type != "VEC4") return false;
    std::size_t stride{};
    const std::byte* base = accessor_data(value, views, bin, stride);
    if (!base || index >= value.count) return false;
    const auto* source = base + index * stride;
    for (std::size_t component = 0; component < 4; ++component)
    {
        if (value.component_type == 5121)
            out[component] = std::to_integer<std::uint8_t>(source[component]);
        else if (value.component_type == 5123)
        {
            std::uint16_t joint{};
            std::memcpy(&joint, source + component * sizeof(joint), sizeof(joint));
            out[component] = joint;
        }
        else if (value.component_type == 5125)
            std::memcpy(out + component, source + component * sizeof(std::uint32_t), sizeof(std::uint32_t));
        else
            return false;
    }
    return true;
}

bool read_joint_weights(const accessor& value, const std::vector<buffer_view>& views, std::span<const std::byte> bin,
                        std::size_t index, float* out)
{
    if (value.type != "VEC4") return false;
    if (value.component_type == 5126) return read_vec_f32(value, views, bin, index, out, 4);
    std::size_t stride{};
    const std::byte* base = accessor_data(value, views, bin, stride);
    if (!base || index >= value.count || !value.normalized) return false;
    const auto* source = base + index * stride;
    for (std::size_t component = 0; component < 4; ++component)
    {
        if (value.component_type == 5121)
            out[component] = static_cast<float>(std::to_integer<std::uint8_t>(source[component])) / 255.0f;
        else if (value.component_type == 5123)
        {
            std::uint16_t weight{};
            std::memcpy(&weight, source + component * sizeof(weight), sizeof(weight));
            out[component] = static_cast<float>(weight) / 65535.0f;
        }
        else
            return false;
    }
    return true;
}

struct gltf_node_record
{
    std::string name;
    std::vector<std::size_t> children;
    std::int32_t parent{-1};
    math::vector3f translation{};
    math::quatf rotation{};
    math::vector3f scale = math::vector3f::one;
    std::size_t mesh_index{material_texture_indices::invalid};
    std::size_t skin_index{material_texture_indices::invalid};
};

std::vector<std::size_t> parse_index_array(std::string_view object, std::string_view key)
{
    std::vector<std::size_t> result;
    const auto key_pos = object.find('"' + std::string(key) + '"');
    if (key_pos == std::string_view::npos) return result;
    const auto begin = object.find('[', key_pos);
    const auto end = object.find(']', begin);
    if (begin == std::string_view::npos || end == std::string_view::npos || end <= begin) return result;
    const std::string body(object.substr(begin + 1, end - begin - 1));
    const std::regex number("\\d+");
    for (std::sregex_iterator it(body.begin(), body.end(), number), last; it != last; ++it)
        result.push_back(static_cast<std::size_t>(std::stoull((*it)[0].str())));
    return result;
}

std::vector<gltf_node_record> parse_gltf_nodes(std::string_view json)
{
    std::vector<gltf_node_record> result;
    const auto array = extract_array(json, "nodes");
    if (!array) return result;
    for (const auto& object : extract_objects(*array))
    {
        gltf_node_record node;
        node.name = parse_string(object, "name").value_or("");
        node.children = parse_index_array(object, "children");
        node.mesh_index = parse_size(object, "mesh").value_or(material_texture_indices::invalid);
        node.skin_index = parse_size(object, "skin").value_or(material_texture_indices::invalid);
        if (const auto translation = parse_float_array(object, "translation"); translation && translation->size() >= 3)
            node.translation = {(*translation)[0], (*translation)[1], (*translation)[2]};
        if (const auto rotation = parse_float_array(object, "rotation"); rotation && rotation->size() >= 4)
            node.rotation = {(*rotation)[0], (*rotation)[1], (*rotation)[2], (*rotation)[3]};
        if (const auto scale = parse_float_array(object, "scale"); scale && scale->size() >= 3)
            node.scale = {(*scale)[0], (*scale)[1], (*scale)[2]};
        result.push_back(std::move(node));
    }
    for (std::size_t parent = 0; parent < result.size(); ++parent)
        for (const auto child : result[parent].children)
            if (child < result.size()) result[child].parent = static_cast<std::int32_t>(parent);
    return result;
}

bool read_matrix4_f32(const accessor& value, const std::vector<buffer_view>& views, std::span<const std::byte> bin,
                      std::size_t index, math::matrix4f& out)
{
    if (value.type != "MAT4") return false;
    std::array<float, 16> values{};
    if (!read_vec_f32(value, views, bin, index, values.data(), values.size())) return false;
    for (std::size_t column = 0; column < 4; ++column)
        for (std::size_t row = 0; row < 4; ++row)
            out(row, column) = values[column * 4 + row];
    return true;
}

std::vector<skeleton_asset> parse_gltf_skeletons(std::string_view json, const std::vector<accessor>& accessors,
                                                 const std::vector<buffer_view>& views, std::span<const std::byte> bin)
{
    std::vector<skeleton_asset> result;
    const auto skins = extract_array(json, "skins");
    if (!skins) return result;
    const auto nodes = parse_gltf_nodes(json);
    const auto skin_objects = extract_objects(*skins);
    result.reserve(skin_objects.size());
    for (std::size_t skin_index = 0; skin_index < skin_objects.size(); ++skin_index)
    {
        const auto& object = skin_objects[skin_index];
        const auto joint_nodes = parse_index_array(object, "joints");
        if (joint_nodes.empty()) continue;
        skeleton_asset skeleton;
        skeleton.name = parse_string(object, "name").value_or("Skeleton " + std::to_string(skin_index));
        skeleton.joints.reserve(joint_nodes.size());
        std::unordered_map<std::size_t, std::uint32_t> node_to_joint;
        for (std::uint32_t joint = 0; joint < joint_nodes.size(); ++joint)
            node_to_joint[joint_nodes[joint]] = joint;
        const auto inverse_bind_accessor = parse_size(object, "inverseBindMatrices");
        for (std::uint32_t joint = 0; joint < joint_nodes.size(); ++joint)
        {
            const auto node_index = joint_nodes[joint];
            skeleton_joint imported;
            if (node_index < nodes.size())
            {
                const auto& node = nodes[node_index];
                imported.name = node.name.empty() ? "Joint " + std::to_string(joint) : node.name;
                imported.bind_position = node.translation;
                imported.bind_rotation = node.rotation;
                imported.bind_scale = node.scale;
                if (node.parent >= 0)
                {
                    const auto parent = node_to_joint.find(static_cast<std::size_t>(node.parent));
                    if (parent != node_to_joint.end()) imported.parent = static_cast<std::int32_t>(parent->second);
                }
            }
            else
            {
                imported.name = "Joint " + std::to_string(joint);
            }
            if (inverse_bind_accessor && *inverse_bind_accessor < accessors.size())
            {
                const auto& matrices = accessors[*inverse_bind_accessor];
                if (matrices.count != joint_nodes.size() ||
                    !read_matrix4_f32(matrices, views, bin, joint, imported.inverse_bind_matrix))
                    return {};
            }
            skeleton.joints.push_back(std::move(imported));
        }
        if (const auto root_node = parse_size(object, "skeleton"))
        {
            const auto found = node_to_joint.find(*root_node);
            if (found != node_to_joint.end()) skeleton.root_joint = found->second;
        }
        if (skeleton.root_joint == skeleton_asset::invalid_joint)
        {
            for (std::uint32_t joint = 0; joint < skeleton.joints.size(); ++joint)
                if (skeleton.joints[joint].parent < 0)
                {
                    skeleton.root_joint = joint;
                    break;
                }
        }
        result.push_back(std::move(skeleton));
    }
    return result;
}

std::size_t first_mesh_skin_index(std::string_view json)
{
    const auto nodes = parse_gltf_nodes(json);
    for (const auto& node : nodes)
        if (node.mesh_index == 0 && node.skin_index != material_texture_indices::invalid) return node.skin_index;
    return material_texture_indices::invalid;
}

std::optional<std::uint32_t> read_index(const accessor& value, const std::vector<buffer_view>& views,
                                        std::span<const std::byte> bin, std::size_t index)
{
    std::size_t stride{};
    const std::byte* base = accessor_data(value, views, bin, stride);
    if (!base || index >= value.count || value.type != "SCALAR") return std::nullopt;

    if (value.component_type == 5123)
    {
        std::uint16_t result{};
        std::memcpy(&result, base + index * stride, sizeof(result));
        return result;
    }
    if (value.component_type == 5125)
    {
        std::uint32_t result{};
        std::memcpy(&result, base + index * stride, sizeof(result));
        return result;
    }
    return std::nullopt;
}

std::string escape_json(std::string_view value)
{
    std::string result;
    result.reserve(value.size());
    for (const char ch : value)
    {
        switch (ch)
        {
            case '\\':
                result += "\\\\";
                break;
            case '"':
                result += "\\\"";
                break;
            case '\n':
                result += "\\n";
                break;
            case '\r':
                break;
            default:
                result += ch;
                break;
        }
    }
    return result;
}

std::string sanitize_asset_name(std::string value, std::string fallback)
{
    if (value.empty()) value = std::move(fallback);
    for (char& ch : value)
    {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (!std::isalnum(uch) && ch != '-' && ch != '_') ch = '_';
    }
    while (!value.empty() && value.front() == '_')
        value.erase(value.begin());
    while (!value.empty() && value.back() == '_')
        value.pop_back();
    return value.empty() ? "asset" : value;
}

std::filesystem::path default_import_directory(const std::filesystem::path& source, const scene_import_options& options)
{
    if (!options.import_directory.empty()) return options.import_directory;
    const auto root = options.asset_root.empty() ? std::filesystem::current_path() / "assets" : options.asset_root;
    return root / "imported" / sanitize_asset_name(source.stem().string(), "scene");
}

[[maybe_unused]] std::filesystem::path asset_relative_path(const std::filesystem::path& asset_root,
                                                           const std::filesystem::path& path)
{
    std::error_code ec;
    const auto relative = std::filesystem::relative(path, asset_root, ec);
    if (!ec && !relative.empty()) return relative.lexically_normal();
    return path.filename();
}

bool report_progress(const scene_import_progress_callback& callback, scene_import_stage stage, float progress,
                     std::string message)
{
    if (!callback) return true;
    return callback({.stage = stage, .progress = progress, .message = std::move(message)});
}

[[maybe_unused]] bool is_cancelled(const scene_import_options& options)
{
    return options.cancel_requested && options.cancel_requested->load();
}

const char* blend_mode_name(material_alpha_mode mode) noexcept
{
    switch (mode)
    {
        case material_alpha_mode::opaque:
            return "opaque";
        case material_alpha_mode::masked:
            return "masked";
        case material_alpha_mode::blend:
            return "blend";
    }
    return "opaque";
}

[[maybe_unused]] bool write_material_asset(const std::filesystem::path& path, const material_import& imported,
                                           std::string& diagnostic)
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec)
    {
        diagnostic = "failed to create material folder: " + ec.message();
        return false;
    }

    std::ofstream stream(path, std::ios::binary);
    if (!stream)
    {
        diagnostic = "failed to write material asset: " + path.string();
        return false;
    }

    const auto& material = imported.material;
    const auto write_texture = [&](const char* key, const std::string& value, bool comma)
    { stream << "    \"" << key << "\": \"" << escape_json(value) << "\"" << (comma ? "," : "") << "\n"; };

    stream << "{\n";
    stream << "  \"version\": 3,\n";
    stream << "  \"name\": \"" << escape_json(material.name) << "\",\n";
    stream << "  \"shader\": \"arc/default_phong\",\n";
    stream << "  \"domain\": \"surface\",\n";
    stream << "  \"blendMode\": \"" << blend_mode_name(material.alpha_mode) << "\",\n";
    stream << "  \"doubleSided\": " << (material.double_sided ? "true" : "false") << ",\n";
    stream << "  \"surface\": {\n";
    stream << "    \"baseColor\": { \"r\": " << material.base_color[0] << ", \"g\": " << material.base_color[1]
           << ", \"b\": " << material.base_color[2] << ", \"a\": " << material.base_color[3] << " },\n";
    stream << "    \"metallic\": " << material.metallic << ",\n";
    stream << "    \"roughness\": " << material.roughness << ",\n";
    stream << "    \"normalScale\": " << material.normal_scale << ",\n";
    stream << "    \"aoStrength\": " << material.occlusion_strength << ",\n";
    stream << "    \"emissive\": { \"r\": " << material.emissive_factor[0] << ", \"g\": " << material.emissive_factor[1]
           << ", \"b\": " << material.emissive_factor[2] << " },\n";
    stream << "    \"emissiveStrength\": " << material.emissive_strength << ",\n";
    stream << "    \"alphaCutoff\": " << material.alpha_cutoff << "\n";
    stream << "  },\n";
    stream << "  \"textures\": {\n";
    write_texture("baseColor", imported.texture_paths.base_color, true);
    write_texture("metallicRoughness", imported.texture_paths.metallic_roughness, true);
    write_texture("normal", imported.texture_paths.normal, true);
    write_texture("ao", imported.texture_paths.occlusion, true);
    write_texture("emissive", imported.texture_paths.emissive, true);
    write_texture("clearCoat", imported.texture_paths.clear_coat, true);
    write_texture("clearCoatRoughness", imported.texture_paths.clear_coat_roughness, true);
    write_texture("clearCoatNormal", imported.texture_paths.clear_coat_normal, true);
    write_texture("anisotropy", imported.texture_paths.anisotropy, true);
    write_texture("thickness", imported.texture_paths.thickness, true);
    write_texture("transmission", imported.texture_paths.transmission, false);
    stream << "  },\n";
    stream << "  \"advanced\": {\n";
    stream << "    \"clearCoat\": " << material.clear_coat_factor << ",\n";
    stream << "    \"clearCoatRoughness\": " << material.clear_coat_roughness << ",\n";
    stream << "    \"indexOfRefraction\": " << material.index_of_refraction << ",\n";
    stream << "    \"thickness\": " << material.thickness_factor << ",\n";
    stream << "    \"attenuationColor\": { \"r\": " << material.attenuation_color[0]
           << ", \"g\": " << material.attenuation_color[1] << ", \"b\": " << material.attenuation_color[2] << " },\n";
    stream << "    \"attenuationDistance\": " << material.attenuation_distance << ",\n";
    stream << "    \"sheen\": " << material.sheen_factor << ",\n";
    stream << "    \"transmission\": " << material.transmission_factor << ",\n";
    stream << "    \"subsurface\": " << material.subsurface_factor << ",\n";
    stream << "    \"anisotropy\": " << material.anisotropy_factor << ",\n";
    stream << "    \"anisotropyRotation\": " << material.anisotropy_rotation << ",\n";
    stream << "    \"parallaxHeightScale\": " << material.parallax_height_scale << "\n";
    stream << "  },\n";
    stream << "  \"graph\": null\n";
    stream << "}\n";
    return true;
}

#if defined(ARC_RENDER_HAS_UFBX)

std::string to_string(ufbx_string value)
{
    return value.data && value.length != 0 ? std::string(value.data, value.length) : std::string{};
}

math::vector3f to_vec3(ufbx_vec3 value)
{
    return math::vector3f{static_cast<float>(value.x), static_cast<float>(value.y), static_cast<float>(value.z)};
}

math::quatf to_quat(ufbx_quat value)
{
    return math::quatf{static_cast<float>(value.x), static_cast<float>(value.y), static_cast<float>(value.z),
                       static_cast<float>(value.w)};
}

void assign_map_texture(material_texture_indices& indices, material_texture_paths& paths, std::size_t texture_index,
                        const std::string& texture_path, std::size_t material_texture_indices::*index_member,
                        std::string material_texture_paths::*path_member)
{
    indices.*index_member = texture_index;
    paths.*path_member = texture_path;
}

std::filesystem::path first_existing_texture_path(const std::filesystem::path& source_folder,
                                                  const std::filesystem::path& asset_root, const ufbx_texture* texture)
{
    if (!texture) return {};

    std::vector<std::filesystem::path> candidates;
    const auto filename = to_string(texture->filename);
    const auto absolute = to_string(texture->absolute_filename);
    const auto relative = to_string(texture->relative_filename);
    if (!absolute.empty()) candidates.emplace_back(absolute);
    if (!filename.empty()) candidates.emplace_back(filename);
    if (!relative.empty()) candidates.emplace_back(source_folder / relative);
    if (!relative.empty()) candidates.emplace_back(asset_root / relative);
    if (!filename.empty()) candidates.emplace_back(source_folder / filename);
    if (!filename.empty()) candidates.emplace_back(asset_root / filename);

    for (const auto& candidate : candidates)
    {
        std::error_code ec;
        if (!candidate.empty() && std::filesystem::exists(candidate, ec)) return candidate;
    }
    return {};
}

std::string texture_extension(const ufbx_texture* texture, const std::filesystem::path& source)
{
    if (!source.extension().empty()) return source.extension().string();
    if (texture)
    {
        auto relative = std::filesystem::path(to_string(texture->relative_filename));
        if (!relative.extension().empty()) return relative.extension().string();
        auto filename = std::filesystem::path(to_string(texture->filename));
        if (!filename.extension().empty()) return filename.extension().string();
    }
    return ".bin";
}

std::size_t import_texture(const ufbx_texture* texture, scene_import_result& result,
                           const scene_import_options& options, const std::filesystem::path& source_folder,
                           const std::filesystem::path& texture_folder,
                           std::unordered_map<std::string, std::size_t>& texture_indices, std::string& relative_out)
{
    if (!texture) return material_texture_indices::invalid;
    const auto source_path = first_existing_texture_path(source_folder, options.asset_root, texture);
    const auto key = source_path.empty() ? "embedded/" + std::to_string(texture->element_id)
                                         : source_path.lexically_normal().generic_string();
    if (const auto found = texture_indices.find(key); found != texture_indices.end())
    {
        relative_out = result.textures[found->second].source_path.generic_string();
        return found->second;
    }

    const auto base_name = sanitize_asset_name(to_string(texture->name), "texture");
    const auto extension = texture_extension(texture, source_path);
    auto destination = source_path;
    const bool embedded = texture->content.data && texture->content.size != 0;
    if (options.publish_assets && (options.copy_assets || embedded))
        destination = texture_folder / (base_name + "_" + std::to_string(texture->element_id) + extension);
    if (destination.empty() && embedded) destination = texture_folder / (base_name + extension);
    relative_out = asset_relative_path(options.asset_root, destination).generic_string();
    if (!embedded && source_path.empty())
    {
        result.diagnostics.push_back("texture source is missing: " + to_string(texture->relative_filename));
        return material_texture_indices::invalid;
    }

    if (options.publish_assets && (options.copy_assets || embedded))
    {
        std::error_code ec;
        std::filesystem::create_directories(texture_folder, ec);
        if (!ec && embedded)
        {
            std::ofstream out(destination, std::ios::binary);
            out.write(reinterpret_cast<const char*>(texture->content.data),
                      static_cast<std::streamsize>(texture->content.size));
            if (!out) ec = std::make_error_code(std::errc::io_error);
        }
        else if (!ec && source_path != destination)
            std::filesystem::copy_file(source_path, destination, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec)
        {
            result.diagnostics.push_back("texture could not be published: " + base_name + ": " + ec.message());
            return material_texture_indices::invalid;
        }
    }

    if (!options.load_textures) return material_texture_indices::invalid;
    auto loaded =
        embedded && !options.publish_assets
            ? load_texture_asset_bytes(
                  std::vector<std::byte>(static_cast<const std::byte*>(texture->content.data),
                                         static_cast<const std::byte*>(texture->content.data) + texture->content.size),
                  destination)
            : load_texture_asset(destination);
    if (!loaded.succeeded())
    {
        result.diagnostics.push_back("imported texture could not be loaded: " + destination.filename().string() + " (" +
                                     loaded.message + ")");
        return material_texture_indices::invalid;
    }

    loaded.texture.source_path = asset_relative_path(options.asset_root, destination);
    relative_out = loaded.texture.source_path.generic_string();
    const auto index = result.textures.size();
    result.textures.push_back(std::move(loaded.texture));
    texture_indices[key] = index;
    return index;
}

std::size_t import_material(const ufbx_material* material, scene_import_result& result,
                            const scene_import_options& options, const std::filesystem::path& source_folder,
                            const std::filesystem::path& import_folder,
                            std::unordered_map<const ufbx_material*, std::size_t>& material_indices,
                            std::unordered_map<std::string, std::size_t>& texture_indices)
{
    if (!material) return material_texture_indices::invalid;
    if (const auto found = material_indices.find(material); found != material_indices.end()) return found->second;

    material_import imported;
    imported.material.name = to_string(material->name);
    if (imported.material.name.empty()) imported.material.name = "Imported Material";

    const auto& pbr = material->pbr;
    if (pbr.base_color.has_value || pbr.base_color.value_components >= 3)
    {
        imported.material.base_color[0] = static_cast<float>(pbr.base_color.value_vec3.x);
        imported.material.base_color[1] = static_cast<float>(pbr.base_color.value_vec3.y);
        imported.material.base_color[2] = static_cast<float>(pbr.base_color.value_vec3.z);
    }
    else if (material->fbx.diffuse_color.has_value || material->fbx.diffuse_color.value_components >= 3)
    {
        imported.material.base_color[0] = static_cast<float>(material->fbx.diffuse_color.value_vec3.x);
        imported.material.base_color[1] = static_cast<float>(material->fbx.diffuse_color.value_vec3.y);
        imported.material.base_color[2] = static_cast<float>(material->fbx.diffuse_color.value_vec3.z);
    }

    if (pbr.opacity.has_value)
    {
        imported.material.base_color[3] = static_cast<float>(pbr.opacity.value_real);
        if (imported.material.base_color[3] < 0.999f) imported.material.alpha_mode = material_alpha_mode::blend;
    }
    imported.material.metallic =
        pbr.metalness.has_value ? static_cast<float>(pbr.metalness.value_real) : imported.material.metallic;
    imported.material.roughness =
        pbr.roughness.has_value ? static_cast<float>(pbr.roughness.value_real) : imported.material.roughness;
    if (pbr.emission_color.has_value || pbr.emission_color.value_components >= 3)
    {
        imported.material.emissive_factor = math::vector3f{static_cast<float>(pbr.emission_color.value_vec3.x),
                                                           static_cast<float>(pbr.emission_color.value_vec3.y),
                                                           static_cast<float>(pbr.emission_color.value_vec3.z)};
    }
    if (pbr.emission_factor.has_value)
        imported.material.emissive_strength = static_cast<float>(pbr.emission_factor.value_real);
    if (pbr.coat_factor.has_value) imported.material.clear_coat_factor = static_cast<float>(pbr.coat_factor.value_real);
    if (pbr.coat_roughness.has_value)
        imported.material.clear_coat_roughness = static_cast<float>(pbr.coat_roughness.value_real);
    if (pbr.specular_ior.has_value)
        imported.material.index_of_refraction = std::max(1.0f, static_cast<float>(pbr.specular_ior.value_real));
    if (pbr.specular_anisotropy.has_value)
        imported.material.anisotropy_factor = static_cast<float>(pbr.specular_anisotropy.value_real);
    if (pbr.specular_rotation.has_value)
        imported.material.anisotropy_rotation = static_cast<float>(pbr.specular_rotation.value_real);
    if (pbr.transmission_factor.has_value)
    {
        imported.material.transmission_factor = static_cast<float>(pbr.transmission_factor.value_real);
        if (imported.material.transmission_factor > 0.0f)
            imported.material.shading_model = material_shading_model::transmission;
    }
    if (pbr.transmission_depth.has_value)
        imported.material.thickness_factor = std::max(0.0f, static_cast<float>(pbr.transmission_depth.value_real));
    if (pbr.transmission_color.has_value || pbr.transmission_color.value_components >= 3)
    {
        imported.material.attenuation_color = {static_cast<float>(pbr.transmission_color.value_vec3.x),
                                               static_cast<float>(pbr.transmission_color.value_vec3.y),
                                               static_cast<float>(pbr.transmission_color.value_vec3.z)};
    }
    if (pbr.subsurface_factor.has_value)
    {
        imported.material.subsurface_factor = static_cast<float>(pbr.subsurface_factor.value_real);
        if (imported.material.subsurface_factor > 0.0f) imported.material.shading_model = material_shading_model::skin;
    }
    if (pbr.subsurface_color.has_value || pbr.subsurface_color.value_components >= 3)
    {
        imported.material.subsurface_color = {static_cast<float>(pbr.subsurface_color.value_vec3.x),
                                              static_cast<float>(pbr.subsurface_color.value_vec3.y),
                                              static_cast<float>(pbr.subsurface_color.value_vec3.z)};
    }
    if (pbr.subsurface_radius.has_value || pbr.subsurface_radius.value_components >= 3)
    {
        imported.material.subsurface_radius = {static_cast<float>(pbr.subsurface_radius.value_vec3.x),
                                               static_cast<float>(pbr.subsurface_radius.value_vec3.y),
                                               static_cast<float>(pbr.subsurface_radius.value_vec3.z)};
    }
    imported.material.double_sided = material->features.double_sided.enabled;

    const auto texture_folder = import_folder / "textures";
    const auto import_map = [&](const ufbx_material_map& map, std::size_t material_texture_indices::*index_member,
                                std::string material_texture_paths::*path_member)
    {
        if (!map.texture || !map.texture_enabled) return;
        std::string relative;
        const auto index =
            import_texture(map.texture, result, options, source_folder, texture_folder, texture_indices, relative);
        assign_map_texture(imported.textures, imported.texture_paths, index, relative, index_member, path_member);
    };
    import_map(pbr.base_color, &material_texture_indices::base_color, &material_texture_paths::base_color);
    import_map(pbr.metalness, &material_texture_indices::metallic_roughness,
               &material_texture_paths::metallic_roughness);
    import_map(pbr.roughness, &material_texture_indices::metallic_roughness,
               &material_texture_paths::metallic_roughness);
    import_map(pbr.normal_map, &material_texture_indices::normal, &material_texture_paths::normal);
    import_map(pbr.ambient_occlusion, &material_texture_indices::occlusion, &material_texture_paths::occlusion);
    import_map(pbr.emission_color, &material_texture_indices::emissive, &material_texture_paths::emissive);
    import_map(pbr.coat_factor, &material_texture_indices::clear_coat, &material_texture_paths::clear_coat);
    import_map(pbr.coat_roughness, &material_texture_indices::clear_coat_roughness,
               &material_texture_paths::clear_coat_roughness);
    import_map(pbr.coat_normal, &material_texture_indices::clear_coat_normal,
               &material_texture_paths::clear_coat_normal);
    import_map(pbr.specular_anisotropy, &material_texture_indices::anisotropy, &material_texture_paths::anisotropy);
    import_map(pbr.transmission_depth, &material_texture_indices::thickness, &material_texture_paths::thickness);
    import_map(pbr.transmission_factor, &material_texture_indices::transmission, &material_texture_paths::transmission);

    const auto material_folder = import_folder / "materials";
    imported.asset_path = material_folder / (sanitize_asset_name(imported.material.name, "material") + ".arcmat");
    std::string diagnostic;
    // Reimport must not overwrite an authored material. Explicit regeneration can
    // publish into a fresh import directory while scene bindings retain overrides.
    if (options.publish_assets && !std::filesystem::exists(imported.asset_path) &&
        !write_material_asset(imported.asset_path, imported, diagnostic))
        result.diagnostics.push_back(diagnostic);

    const auto index = result.materials.size();
    result.materials.push_back(std::move(imported));
    material_indices[material] = index;
    return index;
}

math::matrix4f to_matrix4(const ufbx_matrix& value)
{
    auto result = math::identity<float, 4>();
    result(0, 0) = static_cast<float>(value.m00);
    result(1, 0) = static_cast<float>(value.m10);
    result(2, 0) = static_cast<float>(value.m20);
    result(0, 1) = static_cast<float>(value.m01);
    result(1, 1) = static_cast<float>(value.m11);
    result(2, 1) = static_cast<float>(value.m21);
    result(0, 2) = static_cast<float>(value.m02);
    result(1, 2) = static_cast<float>(value.m12);
    result(2, 2) = static_cast<float>(value.m22);
    result(0, 3) = static_cast<float>(value.m03);
    result(1, 3) = static_cast<float>(value.m13);
    result(2, 3) = static_cast<float>(value.m23);
    return result;
}

skeleton_asset import_fbx_skeleton(const ufbx_skin_deformer& skin)
{
    skeleton_asset result;
    result.name = to_string(skin.name);
    if (result.name.empty()) result.name = "Skeleton";
    result.joints.reserve(skin.clusters.count);
    std::unordered_map<const ufbx_node*, std::uint32_t> bone_to_joint;
    for (std::size_t joint = 0; joint < skin.clusters.count; ++joint)
    {
        const auto* cluster = skin.clusters.data[joint];
        if (cluster && cluster->bone_node) bone_to_joint[cluster->bone_node] = static_cast<std::uint32_t>(joint);
    }
    for (std::size_t joint = 0; joint < skin.clusters.count; ++joint)
    {
        const auto* cluster = skin.clusters.data[joint];
        skeleton_joint imported;
        imported.name =
            cluster && cluster->bone_node ? to_string(cluster->bone_node->name) : "Joint " + std::to_string(joint);
        if (imported.name.empty()) imported.name = "Joint " + std::to_string(joint);
        if (cluster)
        {
            imported.inverse_bind_matrix = to_matrix4(cluster->geometry_to_bone);
            if (cluster->bone_node)
            {
                const auto& transform = cluster->bone_node->local_transform;
                imported.bind_position = to_vec3(transform.translation);
                imported.bind_rotation = to_quat(transform.rotation);
                imported.bind_scale = to_vec3(transform.scale);
                if (cluster->bone_node->parent)
                {
                    const auto parent = bone_to_joint.find(cluster->bone_node->parent);
                    if (parent != bone_to_joint.end()) imported.parent = static_cast<std::int32_t>(parent->second);
                }
            }
        }
        result.joints.push_back(std::move(imported));
    }
    for (std::uint32_t joint = 0; joint < result.joints.size(); ++joint)
        if (result.joints[joint].parent < 0)
        {
            result.root_joint = joint;
            break;
        }
    return result;
}

mesh_skin_vertex import_fbx_skin_vertex(const ufbx_mesh& mesh, const ufbx_skin_deformer& skin,
                                        std::uint32_t polygon_vertex)
{
    mesh_skin_vertex result;
    for (auto& weight : result.joint_weights)
        weight = 0.0f;
    if (polygon_vertex >= mesh.vertex_indices.count) return result;
    const auto vertex = mesh.vertex_indices.data[polygon_vertex];
    if (vertex >= skin.vertices.count) return result;
    const auto influences = skin.vertices.data[vertex];
    const auto count = std::min<std::size_t>(4u, influences.num_weights);
    float total_weight{};
    for (std::size_t influence = 0; influence < count; ++influence)
    {
        const auto weight = skin.weights.data[influences.weight_begin + influence];
        if (weight.cluster_index >= skin.clusters.count) continue;
        result.joint_indices[influence] = weight.cluster_index;
        result.joint_weights[influence] = std::max(0.0f, static_cast<float>(weight.weight));
        total_weight += result.joint_weights[influence];
    }
    if (total_weight > 1.0e-6f)
        for (auto& weight : result.joint_weights)
            weight /= total_weight;
    return result;
}

void normalize3(float* values)
{
    const float length = std::sqrt(values[0] * values[0] + values[1] * values[1] + values[2] * values[2]);
    if (length <= 0.000001f)
    {
        values[0] = 0.0f;
        values[1] = 1.0f;
        values[2] = 0.0f;
        return;
    }
    values[0] /= length;
    values[1] /= length;
    values[2] /= length;
}

scene_import_result load_fbx_scene_asset(const std::filesystem::path& path, const scene_import_options& options,
                                         const scene_import_progress_callback& progress)
{
    scene_import_result result;
    result.import_directory = default_import_directory(path, options);
    result.manifest_path = result.import_directory / "import.json";
    if (!report_progress(progress, scene_import_stage::loading, 0.0f, "Loading FBX"))
        return {.message = "FBX import cancelled"};

    ufbx_load_opts load_options{};
    load_options.generate_missing_normals = true;
    load_options.normalize_normals = true;
    load_options.use_blender_pbr_material = true;
    load_options.ignore_animation = true;
    load_options.load_external_files = true;
    load_options.ignore_missing_external_files = true;
    // Represent FBX's extra geometry/inheritance transforms as ordinary local
    // TRS nodes. Baking them into each instance would destroy mesh sharing.
    load_options.geometry_transform_handling = UFBX_GEOMETRY_TRANSFORM_HANDLING_HELPER_NODES;
    load_options.inherit_mode_handling = UFBX_INHERIT_MODE_HANDLING_HELPER_NODES;
    if (options.normalize_axes) load_options.target_axes = ufbx_axes_right_handed_y_up;
    if (options.normalize_units) load_options.target_unit_meters = 1.0f;

    struct progress_user
    {
        const scene_import_progress_callback* callback{};
        const scene_import_options* options{};
    } progress_data{&progress, &options};
    load_options.progress_cb.fn = [](void* user, const ufbx_progress* fbx_progress) -> ufbx_progress_result
    {
        auto* data = static_cast<progress_user*>(user);
        if (is_cancelled(*data->options)) return UFBX_PROGRESS_CANCEL;
        float amount = 0.0f;
        if (fbx_progress && fbx_progress->bytes_total != 0)
            amount = static_cast<float>(static_cast<double>(fbx_progress->bytes_read) /
                                        static_cast<double>(fbx_progress->bytes_total)) *
                     0.35f;
        return report_progress(*data->callback, scene_import_stage::loading, amount, "Loading FBX")
                   ? UFBX_PROGRESS_CONTINUE
                   : UFBX_PROGRESS_CANCEL;
    };
    load_options.progress_cb.user = &progress_data;
    load_options.progress_interval_hint = 64 * 1024;

    ufbx_error error{};
    ufbx_scene* scene = ufbx_load_file(path.string().c_str(), &load_options, &error);
    if (!scene)
    {
        char buffer[512]{};
        ufbx_format_error(buffer, sizeof(buffer), &error);
        result.message = std::string("FBX import failed: ") + buffer;
        return result;
    }

    struct scene_deleter
    {
        void operator()(ufbx_scene* value) const noexcept
        {
            ufbx_free_scene(value);
        }
    };
    std::unique_ptr<ufbx_scene, scene_deleter> scene_guard(scene);

    if (options.publish_assets) std::filesystem::create_directories(result.import_directory);
    std::unordered_map<const ufbx_material*, std::size_t> material_indices;
    std::unordered_map<std::string, std::size_t> texture_indices;
    std::unordered_map<const ufbx_skin_deformer*, std::size_t> skin_indices;
    std::unordered_map<const ufbx_mesh*, std::vector<std::size_t>> mesh_indices;
    std::unordered_map<const ufbx_node*, std::size_t> node_indices;
    const auto source_segment = [](std::string_view name)
    {
        std::string encoded;
        for (char ch : name)
        {
            if (ch == '%')
                encoded += "%25";
            else if (ch == '/')
                encoded += "%2f";
            else if (ch == '[')
                encoded += "%5b";
            else
                encoded += ch;
        }
        return encoded;
    };
    std::function<std::size_t(const ufbx_node*)> ensure_node = [&](const ufbx_node* node)
    {
        if (const auto found = node_indices.find(node); found != node_indices.end()) return found->second;
        const auto parent = node->parent ? static_cast<std::int32_t>(ensure_node(node->parent)) : -1;
        std::size_t ordinal{};
        if (node->parent)
            for (const auto* sibling : node->parent->children)
            {
                if (sibling == node) break;
                if (to_string(sibling->name) == to_string(node->name)) ++ordinal;
            }
        const auto name = to_string(node->name);
        const auto identity = (parent < 0 ? std::string("node") : result.nodes[parent].source_id) + "/" +
                              source_segment(name) + "[" + std::to_string(ordinal) + "]";
        const auto index = result.nodes.size();
        result.nodes.push_back({.name = name.empty() ? "Root" : name,
                                .parent_index = parent,
                                .position = to_vec3(node->local_transform.translation),
                                .rotation = to_quat(node->local_transform.rotation),
                                .scale = to_vec3(node->local_transform.scale),
                                .source_id = identity});
        node_indices.emplace(node, index);
        return index;
    };
    for (const auto* node : scene->nodes)
        ensure_node(node);
    std::unordered_map<const ufbx_mesh*, std::string> mesh_identities;
    std::unordered_map<std::string, std::size_t> mesh_name_ordinals;
    for (const auto* mesh : scene->meshes)
    {
        const auto name = to_string(mesh->name);
        mesh_identities.emplace(mesh, "mesh/" + source_segment(name) + "[" +
                                          std::to_string(mesh_name_ordinals[name]++) + "]");
    }
    const auto source_folder = path.parent_path();

    if (!report_progress(progress, scene_import_stage::building_materials, 0.38f, "Importing materials"))
        return {.message = "FBX import cancelled"};

    const auto node_count = std::max<std::size_t>(1, scene->nodes.count);
    for (std::size_t node_index = 0; node_index < scene->nodes.count; ++node_index)
    {
        if (is_cancelled(options)) return {.message = "FBX import cancelled"};
        const ufbx_node* node = scene->nodes.data[node_index];
        if (!node || !node->mesh || !node->visible) continue;

        const ufbx_mesh* mesh = node->mesh;
        const ufbx_skin_deformer* skin = mesh->skin_deformers.count != 0 ? mesh->skin_deformers.data[0] : nullptr;
        std::size_t skin_index = material_texture_indices::invalid;
        if (skin)
        {
            const auto found = skin_indices.find(skin);
            if (found != skin_indices.end())
            {
                skin_index = found->second;
            }
            else
            {
                auto skeleton = import_fbx_skeleton(*skin);
                if (skeleton.valid())
                {
                    skin_index = result.skeletons.size();
                    result.skeletons.push_back(std::move(skeleton));
                    skin_indices.emplace(skin, skin_index);
                }
            }
            if (skin->max_weights_per_vertex > 4)
                result.diagnostics.push_back("FBX skin '" + to_string(skin->name) +
                                             "' has more than four influences per vertex; keeping the four strongest");
            if (mesh->skin_deformers.count > 1)
                result.diagnostics.push_back("FBX mesh '" + to_string(mesh->name) +
                                             "' has multiple skin deformers; importing the first skin only");
        }
        const float mesh_progress = 0.45f + 0.45f * static_cast<float>(node_index) / static_cast<float>(node_count);
        if (!report_progress(progress, scene_import_stage::building_meshes, mesh_progress, "Building meshes"))
            return {.message = "FBX import cancelled"};

        ufbx_matrix normal_to_node = ufbx_matrix_for_normals(&node->geometry_to_node);
        auto [cached, inserted] = mesh_indices.try_emplace(mesh);
        if (inserted) cached->second.resize(mesh->material_parts.count, material_texture_indices::invalid);

        for (std::size_t part_index = 0; part_index < mesh->material_parts.count; ++part_index)
        {
            const ufbx_mesh_part& part = mesh->material_parts.data[part_index];
            if (part.num_triangles == 0) continue;

            mesh_data imported_mesh;
            imported_mesh.name = to_string(node->name);
            if (imported_mesh.name.empty()) imported_mesh.name = to_string(mesh->name);
            if (imported_mesh.name.empty()) imported_mesh.name = "FBX Mesh";
            if (mesh->material_parts.count > 1) imported_mesh.name += " Part " + std::to_string(part_index);
            imported_mesh.source_id = mesh_identities.at(mesh) + "/part/" + std::to_string(part.index);
            const bool has_imported_tangents = mesh->vertex_tangent.exists;

            const ufbx_material* material = nullptr;
            if (part.index < node->materials.count)
                material = node->materials.data[part.index];
            else if (part.index < mesh->materials.count)
                material = mesh->materials.data[part.index];
            const auto material_index = import_material(material, result, options, source_folder,
                                                        result.import_directory, material_indices, texture_indices);
            imported_mesh.material_index = material_index;
            const auto attach_mesh = [&](std::size_t mesh_index)
            {
                auto& geometry = result.meshes[mesh_index];
                if (std::find(geometry.aliases.begin(), geometry.aliases.end(), imported_mesh.name) ==
                    geometry.aliases.end())
                    geometry.aliases.push_back(imported_mesh.name);
                const auto parent = node_indices.at(node);
                if (mesh->material_parts.count == 1)
                {
                    auto& imported_node = result.nodes[parent];
                    imported_node.mesh_index = mesh_index;
                    imported_node.material_index = material_index;
                    imported_node.skin_index = skin_index;
                }
                else
                    result.nodes.push_back(
                        {.name = imported_mesh.name,
                         .mesh_index = mesh_index,
                         .material_index = material_index,
                         .skin_index = skin_index,
                         .parent_index = static_cast<std::int32_t>(parent),
                         .source_id = result.nodes[parent].source_id + "/part/" + std::to_string(part.index)});
            };
            if (cached->second[part_index] != material_texture_indices::invalid)
            {
                attach_mesh(cached->second[part_index]);
                continue;
            }
            if (part.num_triangles > std::numeric_limits<std::uint32_t>::max() / 3)
                return {.message = "FBX material section exceeds 32-bit index limits"};
            imported_mesh.vertices.reserve(part.num_triangles * 3);
            imported_mesh.indices.reserve(part.num_triangles * 3);
            if (skin) imported_mesh.skin_vertices.reserve(part.num_triangles * 3);
            std::vector<std::uint32_t> tri_indices;

            for (std::size_t face_index = 0; face_index < part.num_faces; ++face_index)
            {
                if ((face_index & 4095u) == 0 && is_cancelled(options)) return {.message = "FBX import cancelled"};
                const ufbx_face face = mesh->faces.data[part.face_indices.data[face_index]];
                if (face.num_indices < 3) continue;
                tri_indices.resize(face.num_indices * 3);
                const auto tri_count = ufbx_triangulate_face(tri_indices.data(), tri_indices.size(), mesh, face);
                for (std::size_t vertex_index = 0; vertex_index < tri_count * 3; ++vertex_index)
                {
                    const std::uint32_t ix = tri_indices[vertex_index];
                    const ufbx_vec3 position = ufbx_transform_position(
                        &node->geometry_to_node, ufbx_get_vertex_vec3(&mesh->vertex_position, ix));
                    ufbx_vec3 normal{};
                    if (mesh->vertex_normal.exists)
                        normal =
                            ufbx_transform_direction(&normal_to_node, ufbx_get_vertex_vec3(&mesh->vertex_normal, ix));
                    else
                        normal.y = 1.0;
                    const ufbx_vec2 uv =
                        mesh->vertex_uv.exists ? ufbx_get_vertex_vec2(&mesh->vertex_uv, ix) : ufbx_vec2{};
                    ufbx_vec4 color{};
                    if (mesh->vertex_color.exists)
                        color = ufbx_get_vertex_vec4(&mesh->vertex_color, ix);
                    else
                        color.x = color.y = color.z = color.w = 1.0;

                    mesh_vertex vertex;
                    vertex.position[0] = static_cast<float>(position.x);
                    vertex.position[1] = static_cast<float>(position.y);
                    vertex.position[2] = static_cast<float>(position.z);
                    vertex.normal[0] = static_cast<float>(normal.x);
                    vertex.normal[1] = static_cast<float>(normal.y);
                    vertex.normal[2] = static_cast<float>(normal.z);
                    normalize3(vertex.normal);
                    if (mesh->vertex_tangent.exists)
                    {
                        const ufbx_vec3 tangent = ufbx_transform_direction(
                            &node->geometry_to_node, ufbx_get_vertex_vec3(&mesh->vertex_tangent, ix));
                        vertex.tangent[0] = static_cast<float>(tangent.x);
                        vertex.tangent[1] = static_cast<float>(tangent.y);
                        vertex.tangent[2] = static_cast<float>(tangent.z);
                        vertex.tangent[3] = 1.0f;
                        if (mesh->vertex_bitangent.exists)
                        {
                            const ufbx_vec3 bitangent = ufbx_transform_direction(
                                &node->geometry_to_node, ufbx_get_vertex_vec3(&mesh->vertex_bitangent, ix));
                            const math::vector3f n{vertex.normal[0], vertex.normal[1], vertex.normal[2]};
                            const math::vector3f t{vertex.tangent[0], vertex.tangent[1], vertex.tangent[2]};
                            const math::vector3f b{static_cast<float>(bitangent.x), static_cast<float>(bitangent.y),
                                                   static_cast<float>(bitangent.z)};
                            vertex.tangent[3] = math::dot(math::cross(n, t), b) < 0.0f ? -1.0f : 1.0f;
                        }
                    }
                    vertex.texcoord[0] = static_cast<float>(uv.x);
                    vertex.texcoord[1] = mesh->vertex_uv.exists ? 1.0f - static_cast<float>(uv.y) : 0.0f;
                    if (mesh->vertex_tangent.exists) vertex.tangent[3] = -vertex.tangent[3];
                    vertex.color[0] = static_cast<float>(color.x);
                    vertex.color[1] = static_cast<float>(color.y);
                    vertex.color[2] = static_cast<float>(color.z);
                    vertex.color[3] = static_cast<float>(color.w);

                    imported_mesh.indices.push_back(static_cast<std::uint32_t>(imported_mesh.vertices.size()));
                    imported_mesh.vertices.push_back(vertex);
                    if (skin) imported_mesh.skin_vertices.push_back(import_fbx_skin_vertex(*mesh, *skin, ix));
                }
            }

            if (imported_mesh.vertices.empty() || imported_mesh.indices.empty()) continue;

            // Split mirrored UV islands before indexing, then accumulate tangents
            // on the shared vertices. Per-face tangents would prevent otherwise
            // identical corners from sharing a vertex on curved surfaces.
            if (!has_imported_tangents)
                for (std::size_t index = 0; index < imported_mesh.vertices.size(); index += 3)
                {
                    auto* triangle = imported_mesh.vertices.data() + index;
                    const auto uv1 = math::sub(vertex_uv(triangle[1]), vertex_uv(triangle[0]));
                    const auto uv2 = math::sub(vertex_uv(triangle[2]), vertex_uv(triangle[0]));
                    const float determinant = uv1[0] * uv2[1] - uv2[0] * uv1[1];
                    const auto face_normal =
                        math::cross(math::sub(vertex_position(triangle[1]), vertex_position(triangle[0])),
                                    math::sub(vertex_position(triangle[2]), vertex_position(triangle[0])));
                    for (std::size_t corner = 0; corner < 3; ++corner)
                        triangle[corner].tangent[3] =
                            determinant * math::dot(face_normal, vertex_normal(triangle[corner])) < 0.0f ? -1.0f : 1.0f;
                }
            const ufbx_vertex_stream streams[] = {
                {imported_mesh.vertices.data(), imported_mesh.vertices.size(), sizeof(mesh_vertex)},
                {imported_mesh.skin_vertices.data(), imported_mesh.skin_vertices.size(), sizeof(mesh_skin_vertex)}};
            ufbx_error index_error{};
            const auto unique_vertices = ufbx_generate_indices(streams, skin ? 2 : 1, imported_mesh.indices.data(),
                                                               imported_mesh.indices.size(), nullptr, &index_error);
            if (unique_vertices == 0) return {.message = "FBX vertex indexing failed"};
            imported_mesh.vertices.resize(unique_vertices);
            if (skin) imported_mesh.skin_vertices.resize(unique_vertices);
            if (!has_imported_tangents) generate_tangents(imported_mesh);
            const auto mesh_index = result.meshes.size();
            const auto instance_name = imported_mesh.name;
            result.meshes.push_back(std::move(imported_mesh));
            imported_mesh.name = instance_name;
            cached->second[part_index] = mesh_index;
            attach_mesh(mesh_index);
        }
    }

    if (!report_progress(progress, scene_import_stage::finalizing, 0.95f, "Writing import manifest"))
        return {.message = "FBX import cancelled"};

    std::ofstream manifest;
    if (options.publish_assets) manifest.open(result.manifest_path, std::ios::binary);
    if (manifest)
    {
        manifest << "{\n";
        manifest << "  \"version\": 1,\n";
        manifest << "  \"source\": \"" << escape_json(path.string()) << "\",\n";
        manifest << "  \"meshes\": " << result.meshes.size() << ",\n";
        manifest << "  \"materials\": " << result.materials.size() << ",\n";
        manifest << "  \"textures\": " << result.textures.size() << ",\n";
        manifest << "  \"skeletons\": " << result.skeletons.size() << ",\n";
        manifest << "  \"nodes\": [\n";
        for (std::size_t index = 0; index < result.nodes.size(); ++index)
        {
            manifest << "    \"" << escape_json(result.nodes[index].name) << "\"";
            manifest << (index + 1 == result.nodes.size() ? "\n" : ",\n");
        }
        manifest << "  ],\n";
        manifest << "  \"diagnostics\": [\n";
        for (std::size_t index = 0; index < result.diagnostics.size(); ++index)
        {
            manifest << "    \"" << escape_json(result.diagnostics[index]) << "\"";
            manifest << (index + 1 == result.diagnostics.size() ? "\n" : ",\n");
        }
        manifest << "  ]\n";
        manifest << "}\n";
    }
    else if (options.publish_assets)
    {
        result.diagnostics.push_back("failed to write import manifest");
    }

    report_progress(progress, scene_import_stage::finalizing, 1.0f, "Import complete");
    result.message = result.succeeded() ? "loaded FBX scene" : "FBX scene contained no static renderable meshes";
    return result;
}

#endif

} // namespace

mesh_load_result load_obj_mesh(const std::filesystem::path& path)
{
    std::ifstream stream(path);
    if (!stream) return {.message = "failed to open OBJ file"};

    std::vector<std::array<float, 3>> positions;
    std::vector<std::array<float, 3>> normals;
    std::vector<std::array<float, 2>> texcoords;
    mesh_data mesh;
    mesh.name = path.stem().string();

    const auto resolve_index = [](int value, std::size_t count) -> std::optional<std::size_t>
    {
        if (value > 0 && static_cast<std::size_t>(value) <= count) return static_cast<std::size_t>(value - 1);
        if (value < 0 && static_cast<std::size_t>(-value) <= count) return count - static_cast<std::size_t>(-value);
        return std::nullopt;
    };

    struct face_ref
    {
        int position{};
        int texcoord{};
        int normal{};
        bool has_texcoord{};
        bool has_normal{};
    };

    const auto parse_ref = [](std::string_view token) -> std::optional<face_ref>
    {
        face_ref result;
        try
        {
            const auto first = token.find('/');
            if (first == std::string_view::npos)
            {
                result.position = std::stoi(std::string{token});
                return result;
            }
            if (first == 0) return std::nullopt;
            result.position = std::stoi(std::string{token.substr(0, first)});
            const auto second = token.find('/', first + 1);
            const auto uv =
                token.substr(first + 1, second == std::string_view::npos ? std::string_view::npos : second - first - 1);
            if (!uv.empty())
            {
                result.texcoord = std::stoi(std::string{uv});
                result.has_texcoord = true;
            }
            if (second != std::string_view::npos && second + 1 < token.size())
            {
                result.normal = std::stoi(std::string{token.substr(second + 1)});
                result.has_normal = true;
            }
            return result;
        }
        catch (...)
        {
            return std::nullopt;
        }
    };

    const auto make_vertex = [&](const face_ref& ref) -> std::optional<mesh_vertex>
    {
        const auto position_index = resolve_index(ref.position, positions.size());
        if (!position_index) return std::nullopt;
        mesh_vertex vertex{};
        const auto& position = positions[*position_index];
        std::copy(position.begin(), position.end(), vertex.position);
        if (ref.has_texcoord)
        {
            const auto texcoord_index = resolve_index(ref.texcoord, texcoords.size());
            if (!texcoord_index) return std::nullopt;
            vertex.texcoord[0] = texcoords[*texcoord_index][0];
            vertex.texcoord[1] = texcoords[*texcoord_index][1];
        }
        if (ref.has_normal)
        {
            const auto normal_index = resolve_index(ref.normal, normals.size());
            if (!normal_index) return std::nullopt;
            const auto normal = safe_normalize(
                {normals[*normal_index][0], normals[*normal_index][1], normals[*normal_index][2]}, {0.0f, 1.0f, 0.0f});
            vertex.normal[0] = normal[0];
            vertex.normal[1] = normal[1];
            vertex.normal[2] = normal[2];
        }
        return vertex;
    };

    std::string line;
    std::size_t line_number{};
    while (std::getline(stream, line))
    {
        ++line_number;
        std::istringstream input(line);
        std::string kind;
        input >> kind;
        if (kind.empty() || kind.starts_with('#')) continue;
        if (kind == "v")
        {
            std::array<float, 3> value{};
            if (!(input >> value[0] >> value[1] >> value[2]))
                return {.message = "invalid OBJ position at line " + std::to_string(line_number)};
            positions.push_back(value);
        }
        else if (kind == "vn")
        {
            std::array<float, 3> value{};
            if (!(input >> value[0] >> value[1] >> value[2]))
                return {.message = "invalid OBJ normal at line " + std::to_string(line_number)};
            normals.push_back(value);
        }
        else if (kind == "vt")
        {
            std::array<float, 2> value{};
            if (!(input >> value[0] >> value[1]))
                return {.message = "invalid OBJ texcoord at line " + std::to_string(line_number)};
            texcoords.push_back(value);
        }
        else if (kind == "f")
        {
            std::vector<face_ref> face;
            std::string token;
            while (input >> token)
            {
                const auto ref = parse_ref(token);
                if (!ref) return {.message = "invalid OBJ face at line " + std::to_string(line_number)};
                face.push_back(*ref);
            }
            if (face.size() < 3)
                return {.message = "OBJ face has fewer than three vertices at line " + std::to_string(line_number)};

            for (std::size_t corner = 1; corner + 1 < face.size(); ++corner)
            {
                const std::array<face_ref, 3> triangle{face[0], face[corner], face[corner + 1]};
                if (mesh.vertices.size() > std::numeric_limits<std::uint32_t>::max() - 3u)
                    return {.message = "OBJ mesh exceeds 32-bit index capacity"};
                const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
                std::array<bool, 3> missing_normal{};
                for (std::size_t index = 0; index < triangle.size(); ++index)
                {
                    const auto vertex = make_vertex(triangle[index]);
                    if (!vertex)
                        return {.message = "OBJ face index is out of range at line " + std::to_string(line_number)};
                    missing_normal[index] = !triangle[index].has_normal;
                    mesh.vertices.push_back(*vertex);
                    mesh.indices.push_back(base + static_cast<std::uint32_t>(index));
                }

                if (missing_normal[0] || missing_normal[1] || missing_normal[2])
                {
                    const auto p0 = vertex_position(mesh.vertices[base]);
                    const auto p1 = vertex_position(mesh.vertices[base + 1u]);
                    const auto p2 = vertex_position(mesh.vertices[base + 2u]);
                    const auto face_normal =
                        safe_normalize(math::cross(math::sub(p1, p0), math::sub(p2, p0)), {0.0f, 1.0f, 0.0f});
                    for (std::size_t index = 0; index < missing_normal.size(); ++index)
                    {
                        if (!missing_normal[index]) continue;
                        auto& vertex = mesh.vertices[base + static_cast<std::uint32_t>(index)];
                        vertex.normal[0] = face_normal[0];
                        vertex.normal[1] = face_normal[1];
                        vertex.normal[2] = face_normal[2];
                    }
                }
            }
        }
    }

    if (mesh.vertices.empty() || mesh.indices.empty()) return {.message = "OBJ contains no renderable faces"};
    generate_tangents(mesh);
    return {.mesh = std::move(mesh), .message = "loaded OBJ mesh"};
}

mesh_load_result load_gltf_mesh(const std::filesystem::path& path)
{
    std::vector<std::byte> bytes;
    if (const auto error = read_file(path, bytes)) return {.message = *error};

    std::string json;
    std::span<const std::byte> bin;
    if (auto result = read_glb_chunks(bytes, json, bin); !result.message.empty()) return result;

    const auto views = parse_buffer_views(json);
    const auto accessors = parse_accessors(json);
    auto skeletons = parse_gltf_skeletons(json, accessors, views, bin);
    const auto primitive = parse_first_primitive(json);
    if (!primitive) return {.message = "GLB contains no mesh primitive"};
    if (primitive->position_accessor >= accessors.size() || primitive->index_accessor >= accessors.size())
        return {.message = "GLB mesh primitive references missing accessors"};

    const auto& positions = accessors[primitive->position_accessor];
    if (positions.component_type != 5126 || positions.type != "VEC3")
        return {.message = "GLB POSITION accessor must be float VEC3"};

    mesh_data mesh;
    mesh.name = path.stem().string();
    mesh.material_index = primitive->material_index;
    mesh.vertices.resize(positions.count);
    std::size_t skin_index = material_texture_indices::invalid;
    if (primitive->has_skin)
    {
        if (primitive->joints_accessor >= accessors.size() || primitive->weights_accessor >= accessors.size() ||
            accessors[primitive->joints_accessor].count != positions.count ||
            accessors[primitive->weights_accessor].count != positions.count)
            return {.message = "GLB skin accessors must match POSITION count"};
        skin_index = first_mesh_skin_index(json);
        if (skin_index == material_texture_indices::invalid && skeletons.size() == 1) skin_index = 0;
        if (skin_index >= skeletons.size()) return {.message = "GLB skinned mesh references a missing skin"};
        mesh.skin_vertices.resize(positions.count);
    }

    for (std::size_t index = 0; index < positions.count; ++index)
    {
        if (!read_vec_f32(positions, views, bin, index, mesh.vertices[index].position, 3))
            return {.message = "failed to read POSITION data"};
        if (primitive->has_normal)
        {
            if (primitive->normal_accessor >= accessors.size() ||
                !read_vec_f32(accessors[primitive->normal_accessor], views, bin, index, mesh.vertices[index].normal, 3))
            {
                return {.message = "failed to read NORMAL data"};
            }
        }
        if (primitive->has_texcoord)
        {
            if (primitive->texcoord_accessor >= accessors.size() ||
                !read_vec_f32(accessors[primitive->texcoord_accessor], views, bin, index, mesh.vertices[index].texcoord,
                              2))
            {
                return {.message = "failed to read TEXCOORD_0 data"};
            }
        }
        if (primitive->has_skin && (!read_joint_indices(accessors[primitive->joints_accessor], views, bin, index,
                                                        mesh.skin_vertices[index].joint_indices) ||
                                    !read_joint_weights(accessors[primitive->weights_accessor], views, bin, index,
                                                        mesh.skin_vertices[index].joint_weights)))
            return {.message = "failed to read JOINTS_0 or WEIGHTS_0 data"};
    }

    const auto& indices = accessors[primitive->index_accessor];
    mesh.indices.reserve(indices.count);
    for (std::size_t index = 0; index < indices.count; ++index)
    {
        const auto value = read_index(indices, views, bin, index);
        if (!value) return {.message = "failed to read index data"};
        mesh.indices.push_back(*value);
    }
    generate_tangents(mesh);

    const auto texture_sources = parse_texture_sources(json);
    auto textures = parse_images(json, views, bin);
    auto materials = parse_materials(json, texture_sources);
    const auto set_texture_semantic = [&](std::size_t index, texture_semantic semantic)
    {
        if (index == material_texture_indices::invalid || index >= textures.size()) return;
        auto& texture = textures[index];
        texture.semantic = semantic;
        texture.color_space = required_color_space(semantic);
        if (texture.format == texture_format::rgba8_srgb || texture.format == texture_format::rgba8_unorm)
        {
            texture.format = texture.color_space == texture_color_space::srgb ? texture_format::rgba8_srgb
                                                                              : texture_format::rgba8_unorm;
        }
    };
    for (const auto& imported : materials)
    {
        set_texture_semantic(imported.textures.base_color, texture_semantic::base_color);
        set_texture_semantic(imported.textures.metallic_roughness, texture_semantic::metallic_roughness);
        set_texture_semantic(imported.textures.normal, texture_semantic::normal);
        set_texture_semantic(imported.textures.occlusion, texture_semantic::occlusion);
        set_texture_semantic(imported.textures.emissive, texture_semantic::emissive);
        set_texture_semantic(imported.textures.clear_coat, texture_semantic::clear_coat);
        set_texture_semantic(imported.textures.clear_coat_roughness, texture_semantic::clear_coat);
        set_texture_semantic(imported.textures.clear_coat_normal, texture_semantic::normal);
        set_texture_semantic(imported.textures.anisotropy, texture_semantic::anisotropy);
        set_texture_semantic(imported.textures.thickness, texture_semantic::thickness);
        set_texture_semantic(imported.textures.transmission, texture_semantic::transmission);
    }
    return {.mesh = std::move(mesh),
            .textures = std::move(textures),
            .materials = std::move(materials),
            .skeletons = std::move(skeletons),
            .skin_index = skin_index,
            .message = "loaded GLB mesh"};
}

jobs::job_future<mesh_load_result> load_gltf_mesh_async(jobs::job_system& jobs, std::filesystem::path path,
                                                        jobs::cancellation_token cancellation)
{
    return jobs.submit_future({.name = "render.load_gltf",
                               .priority = jobs::job_priority::normal,
                               .affinity = jobs::job_affinity::io_thread,
                               .cancellation = cancellation},
                              [path = std::move(path)] { return load_gltf_mesh(path); });
}

scene_import_result load_scene_asset(const std::filesystem::path& path, const scene_import_options& options,
                                     scene_import_progress_callback progress)
{
    const auto extension = lowercase(path.extension().string());
    if (extension == ".glb")
    {
        if (!report_progress(progress, scene_import_stage::loading, 0.05f, "Loading GLB"))
            return {.message = "GLB import cancelled"};
        auto mesh_result = load_gltf_mesh(path);
        scene_import_result result;
        result.import_directory = default_import_directory(path, options);
        result.manifest_path = result.import_directory / "import.json";
        result.message = mesh_result.message;
        if (!mesh_result.succeeded()) return result;

        result.meshes.push_back(std::move(mesh_result.mesh));
        result.textures = std::move(mesh_result.textures);
        result.materials = std::move(mesh_result.materials);
        result.skeletons = std::move(mesh_result.skeletons);
        result.nodes.push_back(
            {.name = result.meshes.front().name.empty() ? path.stem().string() : result.meshes.front().name,
             .mesh_index = 0,
             .material_index = result.meshes.front().material_index,
             .skin_index = mesh_result.skin_index});
        report_progress(progress, scene_import_stage::finalizing, 1.0f, "Import complete");
        result.message = "loaded GLB scene";
        return result;
    }

    if (extension == ".gltf")
    {
        return {.diagnostics = {"text glTF import is not wired yet; export GLB for this importer"},
                .message = "text glTF scene import is not supported yet"};
    }

    if (extension == ".obj")
    {
        if (!report_progress(progress, scene_import_stage::loading, 0.05f, "Loading OBJ"))
            return {.message = "OBJ import cancelled"};
        auto mesh_result = load_obj_mesh(path);
        scene_import_result result;
        result.import_directory = default_import_directory(path, options);
        result.manifest_path = result.import_directory / "import.json";
        result.message = mesh_result.message;
        if (!mesh_result.succeeded()) return result;
        result.meshes.push_back(std::move(mesh_result.mesh));
        result.nodes.push_back(
            {.name = result.meshes.front().name.empty() ? path.stem().string() : result.meshes.front().name,
             .mesh_index = 0,
             .material_index = result.meshes.front().material_index});
        report_progress(progress, scene_import_stage::finalizing, 1.0f, "Import complete");
        result.message = "loaded OBJ scene";
        return result;
    }

    if (extension == ".fbx")
    {
#if defined(ARC_RENDER_HAS_UFBX)
        return load_fbx_scene_asset(path, options, progress);
#else
        return {.diagnostics = {"FBX importer is not available; enable ARC_FETCH_UFBX or ARC_USE_SYSTEM_UFBX."},
                .message = "FBX scene import is unavailable in this build"};
#endif
    }

    return {.message = "unsupported scene asset extension: " + extension};
}

scene_import_result load_scene_asset(const std::filesystem::path& path)
{
    scene_import_options options;
    return load_scene_asset(path, options);
}

jobs::job_future<scene_import_result> load_scene_asset_async(jobs::job_system& jobs, std::filesystem::path path,
                                                             scene_import_options options,
                                                             scene_import_progress_callback progress,
                                                             jobs::cancellation_token cancellation)
{
    return jobs.submit_future(
        {.name = "render.import_scene",
         .priority = jobs::job_priority::normal,
         .affinity = jobs::job_affinity::io_thread,
         .cancellation = cancellation},
        [path = std::move(path), options = std::move(options), progress = std::move(progress)]() mutable
        { return load_scene_asset(path, options, std::move(progress)); });
}

} // namespace arc::render
