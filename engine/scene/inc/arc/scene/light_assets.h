#pragma once

#include <arc/ecs/world.h>
#include <arc/scene/cooked_texture_hydration.h>

#include <functional>

namespace arc::scene
{
using light_texture_result = core::result<render::texture_data, std::string>;
using light_texture_loader = std::function<light_texture_result(assets::asset_reference&)>;
using light_assets_result = core::result<std::vector<cooked_texture_upload>, std::string>;

/** Resolve authored cookie/IES references through an editor or cooked-catalog loader.
 * No renderer mutation occurs until every required resource has decoded successfully. */
[[nodiscard]] light_assets_result decode_scene_light_assets(ecs::world& world, const light_texture_loader& loader);

/** Install generation-local handles, clearing unassigned and unavailable resources. */
void bind_scene_light_assets(ecs::world& world, std::span<const cooked_texture_residency> residency);
} // namespace arc::scene
