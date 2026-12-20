#pragma once

#include <arc/render/ui.h>
#include <arc/scene/components.h>

namespace arc::scene
{
/** Transient runtime drawing owned by the project, not scene-persisted widget state.
 * Lists use logical pixels. scale converts to output pixels (e.g. DPI scale),
 * then offset adds an output-pixel translation.
 * Higher layers draw last; entity identity breaks ties. A world anchor follows the
 * target transform plus world_offset and hides outside the camera clip volume.
 * Labels overlay the scene; they do not test scene depth. */
struct ui_canvas_component
{
    render::ui_draw_list draws;
    std::int32_t layer{};
    float scale{1};
    math::vector2f offset{};
    ecs::entity world_anchor{};
    math::vector3f world_offset{};
};
} // namespace arc::scene
