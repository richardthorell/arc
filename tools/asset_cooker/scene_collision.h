#pragma once

#include <arc/render/mesh.h>

#include <span>

// Authoring-only extraction. Selection uses importer source IDs; runtime
// collision loading remains independent of source geometry and this tool.
bool write_scene_collision(const arc::render::scene_import_result& scene, std::span<const arc::math::matrix4f> world,
                           const char* selection_path, const char* output_path);
