#include <arc/render/mesh.h>
#include <arc/scene/transforms.h>
#include <arc/persistence/persistence.h>
#include "scene_collision.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>

namespace
{
template <class T> nlohmann::json vector_json(const T& value, std::size_t count)
{
    auto result = nlohmann::json::array();
    for (std::size_t index = 0; index < count; ++index)
        result.push_back(value[index]);
    return result;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc == 4 && std::string_view(argv[1]) == "--seal")
    {
        std::ifstream input(argv[2], std::ios::binary);
        if (!input) return 1;
        const std::string document{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        const auto sealed = arc::persistence::seal_json_document(document);
        if (!sealed.succeeded())
        {
            std::cerr << "Invalid JSON document\n";
            return 1;
        }
        std::ofstream output(argv[3], std::ios::binary);
        output << sealed.text;
        return output ? 0 : 1;
    }
    const bool collision = argc == 7 && std::string_view(argv[4]) == "--collision";
    if (argc != 4 && !collision)
    {
        std::cerr << "Usage: arc-scene-inspect <source> <asset-root> <report.json>\n";
        std::cerr << "       arc-scene-inspect --seal <unsealed.json> <document.json>\n";
        std::cerr << "       arc-scene-inspect <source> <asset-root> <report.json> --collision <selection.json> "
                     "<shape.arccollision>\n";
        return 2;
    }
    arc::render::scene_import_options options;
    options.asset_root = argv[2];
    options.copy_assets = false;
    options.publish_assets = false;
    options.load_textures = false;
    const auto imported = arc::render::load_scene_asset(argv[1], options);
    if (!imported.succeeded())
    {
        std::cerr << imported.message << '\n';
        return 1;
    }
    using nlohmann::json;
    json report{{"format", "arc-scene-inspection"}, {"formatVersion", 1}, {"diagnostics", imported.diagnostics}};
    report["meshes"] = json::array();
    std::uint64_t unique_triangles{}, instance_triangles{}, vertices{};
    for (const auto& mesh : imported.meshes)
    {
        const auto limit = std::numeric_limits<float>::max();
        arc::math::vector3f minimum{limit, limit, limit}, maximum{-limit, -limit, -limit};
        for (const auto& vertex : mesh.vertices)
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                minimum[axis] = std::min(minimum[axis], vertex.position[axis]);
                maximum[axis] = std::max(maximum[axis], vertex.position[axis]);
            }
        unique_triangles += mesh.indices.size() / 3;
        vertices += mesh.vertices.size();
        report["meshes"].push_back({{"name", mesh.name},
                                    {"sourceId", mesh.source_id},
                                    {"aliases", mesh.aliases},
                                    {"vertices", mesh.vertices.size()},
                                    {"triangles", mesh.indices.size() / 3},
                                    {"material", mesh.material_index},
                                    {"minimum", vector_json(minimum, 3)},
                                    {"maximum", vector_json(maximum, 3)}});
    }
    report["nodes"] = json::array();
    std::vector<arc::math::matrix4f> world(imported.nodes.size());
    for (std::size_t index = 0; index < imported.nodes.size(); ++index)
    {
        const auto& node = imported.nodes[index];
        arc::scene::transform_component transform;
        transform.position = node.position;
        transform.rotation = node.rotation;
        transform.scale = node.scale;
        world[index] = arc::scene::local_matrix(transform);
        if (node.parent_index >= 0)
        {
            if (static_cast<std::size_t>(node.parent_index) >= index)
            {
                std::cerr << "Importer did not publish parent-before-child hierarchy\n";
                return 1;
            }
            world[index] = arc::math::matmul(world[node.parent_index], world[index]);
        }
        auto matrix = json::array();
        for (std::size_t row = 0; row < 4; ++row)
            for (std::size_t column = 0; column < 4; ++column)
                matrix.push_back(world[index](row, column));
        const bool drawable = node.mesh_index < imported.meshes.size();
        if (drawable) instance_triangles += imported.meshes[node.mesh_index].indices.size() / 3;
        report["nodes"].push_back(
            {{"name", node.name},
             {"sourceId", node.source_id},
             {"parent", node.parent_index},
             {"mesh", drawable ? json(node.mesh_index) : json(nullptr)},
             {"material", node.material_index < imported.materials.size() ? json(node.material_index) : json(nullptr)},
             {"position", vector_json(node.position, 3)},
             {"rotation", vector_json(node.rotation, 4)},
             {"scale", vector_json(node.scale, 3)},
             {"worldMatrix", std::move(matrix)}});
    }
    report["materials"] = json::array();
    for (const auto& imported_material : imported.materials)
    {
        const auto& material = imported_material.material;
        const auto& paths = imported_material.texture_paths;
        report["materials"].push_back({{"name", material.name},
                                       {"baseColor", vector_json(material.base_color, 4)},
                                       {"metallic", material.metallic},
                                       {"roughness", material.roughness},
                                       {"alphaMode", static_cast<int>(material.alpha_mode)},
                                       {"doubleSided", material.double_sided},
                                       {"emissiveFactor", vector_json(material.emissive_factor, 3)},
                                       {"emissiveStrength", material.emissive_strength},
                                       {"transmission", material.transmission_factor},
                                       {"ior", material.index_of_refraction},
                                       {"textures",
                                        {{"baseColor", paths.base_color},
                                         {"metallicRoughness", paths.metallic_roughness},
                                         {"normal", paths.normal},
                                         {"occlusion", paths.occlusion},
                                         {"emissive", paths.emissive}}}});
    }
    report["counts"] = {{"uniqueTriangles", unique_triangles},
                        {"instanceTriangles", instance_triangles},
                        {"vertices", vertices},
                        {"meshes", imported.meshes.size()},
                        {"nodes", imported.nodes.size()},
                        {"materials", imported.materials.size()}};
    std::ofstream output(argv[3], std::ios::binary);
    output << report.dump(2) << '\n';
    if (!output) return 1;
    std::cout << report["counts"].dump() << '\n';
    if (collision && !write_scene_collision(imported, world, argv[5], argv[6])) return 1;
    return 0;
}
