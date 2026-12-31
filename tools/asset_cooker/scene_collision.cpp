#include "scene_collision.h"

#include <meshoptimizer.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <optional>
#include <map>
#include <set>
#include <stdexcept>

bool write_scene_collision(const arc::render::scene_import_result& scene, std::span<const arc::math::matrix4f> world,
                           const char* selection_path, const char* output_path)
{
    try
    {
        using nlohmann::json;
        std::ifstream input(selection_path);
        const auto recipe = json::parse(input);
        if (recipe.at("formatVersion") != 1) throw std::runtime_error("unsupported collision selection version");
        std::set<std::string> selected;
        for (const auto& id : recipe.at("nodeIds"))
            if (!selected.insert(id.get<std::string>()).second) throw std::runtime_error("duplicate selected node");
        if (selected.empty()) throw std::runtime_error("collision selection is empty");
        const auto matrix = recipe.at("rootMatrix").get<std::vector<float>>();
        if (matrix.size() != 16 ||
            !std::all_of(matrix.begin(), matrix.end(), [](float v) { return std::isfinite(v); }) || matrix[12] != 0 ||
            matrix[13] != 0 || matrix[14] != 0 || matrix[15] != 1)
            throw std::runtime_error("rootMatrix must be a finite row-major affine matrix");
        arc::math::matrix4f root;
        for (unsigned row = 0; row < 4; ++row)
            for (unsigned column = 0; column < 4; ++column)
                root(row, column) = matrix[row * 4 + column];
        const float ratio = recipe.value("targetRatio", 0.25f), tolerance = recipe.value("maxErrorMeters", 0.005f);
        if (!std::isfinite(ratio) || ratio <= 0 || ratio > 1 || !std::isfinite(tolerance) || tolerance < 0 ||
            tolerance > 0.1f)
            throw std::runtime_error("invalid collision simplification settings");

        using point = std::array<float, 3>;
        std::optional<std::array<point, 2>> bounds;
        if (recipe.contains("worldBounds"))
        {
            bounds = std::array<point, 2>{recipe.at("worldBounds").at("minimum").get<point>(),
                                          recipe.at("worldBounds").at("maximum").get<point>()};
            for (unsigned axis = 0; axis < 3; ++axis)
                if (!std::isfinite((*bounds)[0][axis]) || !std::isfinite((*bounds)[1][axis]) ||
                    (*bounds)[0][axis] >= (*bounds)[1][axis])
                    throw std::runtime_error("worldBounds must have finite, increasing extents");
        }
        std::map<point, std::uint32_t> welded;
        std::vector<point> positions;
        std::vector<std::uint32_t> indices;
        std::set<std::array<std::uint32_t, 3>> triangles;
        const auto input_nodes = selected.size();
        std::size_t input_triangles{};
        for (std::size_t index = 0; index < scene.nodes.size(); ++index)
        {
            const auto& node = scene.nodes[index];
            if (!selected.erase(node.source_id)) continue;
            if (node.mesh_index >= scene.meshes.size()) throw std::runtime_error("selected node has no mesh");
            const auto transform = arc::math::matmul(root, world[index]);
            const float determinant =
                transform(0, 0) * (transform(1, 1) * transform(2, 2) - transform(1, 2) * transform(2, 1)) -
                transform(0, 1) * (transform(1, 0) * transform(2, 2) - transform(1, 2) * transform(2, 0)) +
                transform(0, 2) * (transform(1, 0) * transform(2, 1) - transform(1, 1) * transform(2, 0));
            if (!std::isfinite(determinant) || determinant == 0)
                throw std::runtime_error("singular collision transform");
            const auto& mesh = scene.meshes[node.mesh_index];
            std::vector<std::uint32_t> remap;
            remap.reserve(mesh.vertices.size());
            for (const auto& vertex : mesh.vertices)
            {
                point p{};
                for (unsigned axis = 0; axis < 3; ++axis)
                {
                    p[axis] = transform(axis, 3);
                    for (unsigned column = 0; column < 3; ++column)
                        p[axis] += transform(axis, column) * vertex.position[column];
                    if (!std::isfinite(p[axis])) throw std::runtime_error("non-finite collision vertex");
                }
                const auto [entry, added] = welded.emplace(p, static_cast<std::uint32_t>(positions.size()));
                if (added) positions.push_back(p);
                remap.push_back(entry->second);
            }
            input_triangles += mesh.indices.size() / 3;
            for (std::size_t offset = 0; offset + 2 < mesh.indices.size(); offset += 3)
            {
                std::array<std::uint32_t, 3> triangle{remap.at(mesh.indices[offset]),
                                                      remap.at(mesh.indices[offset + 1]),
                                                      remap.at(mesh.indices[offset + 2])};
                if (determinant < 0) std::swap(triangle[1], triangle[2]);
                const auto& a = positions[triangle[0]];
                const auto& b = positions[triangle[1]];
                const auto& c = positions[triangle[2]];
                if (bounds)
                {
                    bool outside{};
                    for (unsigned axis = 0; axis < 3; ++axis)
                        outside |= std::max({a[axis], b[axis], c[axis]}) < (*bounds)[0][axis] ||
                                   std::min({a[axis], b[axis], c[axis]}) > (*bounds)[1][axis];
                    // Retain crossing faces intact so the selection cannot
                    // introduce cracks in walkable floors or tall wall planes.
                    if (outside) continue;
                }
                point cross{};
                for (unsigned axis = 0; axis < 3; ++axis)
                {
                    const auto x = (axis + 1) % 3, y = (axis + 2) % 3;
                    cross[axis] = (b[x] - a[x]) * (c[y] - a[y]) - (b[y] - a[y]) * (c[x] - a[x]);
                }
                if (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2] <= 1.0e-16f) continue;
                // Canonicalize only cyclic order; opposite-facing surfaces are
                // retained because collision winding carries meaning.
                std::rotate(triangle.begin(), std::min_element(triangle.begin(), triangle.end()), triangle.end());
                if (triangles.insert(triangle).second) indices.insert(indices.end(), triangle.begin(), triangle.end());
            }
            // Source selections can exceed the cooked limit: simplification is
            // what makes detailed architectural input suitable for collision.
            if (positions.size() > 4000000 || indices.size() > 12000000)
                throw std::runtime_error("collision source selection exceeds extraction limits");
        }
        if (!selected.empty()) throw std::runtime_error("selected source node was not found: " + *selected.begin());
        if (indices.empty()) throw std::runtime_error("selection has no nondegenerate triangles");
        std::vector<std::uint32_t> simplified(indices.size());
        float error{};
        const auto count = meshopt_simplify(
            simplified.data(), indices.data(), indices.size(), positions[0].data(), positions.size(), sizeof(point),
            std::max<std::size_t>(3, static_cast<std::size_t>(indices.size() * ratio) / 3 * 3), tolerance,
            meshopt_SimplifyLockBorder | meshopt_SimplifyErrorAbsolute, &error);
        simplified.resize(count);
        if (simplified.empty()) throw std::runtime_error("simplifier produced no collision");
        std::map<std::uint32_t, std::uint32_t> compact;
        json vertices = json::array();
        for (auto& index : simplified)
        {
            const auto [entry, added] = compact.emplace(index, static_cast<std::uint32_t>(vertices.size()));
            if (added) vertices.push_back(positions[index]);
            index = entry->second;
        }
        if (compact.size() > 1000000 || simplified.size() > 3000000)
            throw std::runtime_error("simplified collision exceeds cooker limits; reduce the selection or detail");
        const json result{{"version", 1}, {"kind", "mesh"}, {"vertices", std::move(vertices)}, {"indices", simplified}};
        const auto encoded = result.dump();
        if (encoded.size() > 64 * 1024 * 1024) throw std::runtime_error("collision exceeds 64 MiB source limit");
        std::ofstream output(output_path, std::ios::binary);
        output << encoded << '\n';
        if (!output) throw std::runtime_error("could not write collision source");
        std::cout << json{{"selectedNodes", input_nodes},
                          {"sourceTriangles", input_triangles},
                          {"collisionTriangles", count / 3},
                          {"vertices", compact.size()},
                          {"maximumErrorMeters", error}}
                         .dump()
                  << '\n';
        return true;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Collision extraction failed: " << error.what() << '\n';
        return false;
    }
}
