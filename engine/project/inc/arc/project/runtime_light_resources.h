#pragma once

#include <arc/project/runtime_catalog.h>
#include <arc/scene/light_assets.h>

namespace arc::project
{
/** Decode only integrity-verified active-provider artifacts. Never reads source files. */
[[nodiscard]] scene::light_assets_result decode_cooked_light_assets(runtime_catalog_session& catalog,
                                                                    ecs::world& world);
} // namespace arc::project
