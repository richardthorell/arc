#pragma once

#include <arc/assets/cook.h>
#include <arc/project/project.h>

namespace arc::project
{
/** Development-only saved parameter iteration. Structural, shader, texture and
 * scene changes require a new Play session; a rejected candidate never replaces
 * the active catalog or renderer resources. */
[[nodiscard]] project_status validate_material_iteration(const assets::cook_manifest& active,
                                                         const assets::cook_manifest& candidate);

struct runtime_material_iteration_status
{
    std::uint64_t active_generation{};
    std::uint64_t attempted_generation{};
    std::uint64_t rejected_generations{};
    bool acquiring{};
    std::string message;
};
} // namespace arc::project
