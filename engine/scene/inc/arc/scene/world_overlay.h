#pragma once

#include <arc/render/render_world.h>

namespace arc::scene
{
/** Transient project-owned world-space feedback, extracted through the existing
 * overlay renderer. Coordinates are already world-space; entity transforms do
 * not apply. Use tested depth for occlusion or always for deliberate x-ray UI.
 * Clear/rebuild as targets move. Destroying/deactivating the entity removes it. */
struct world_overlay_component
{
    render::debug_overlay_stream draws;
};
} // namespace arc::scene
