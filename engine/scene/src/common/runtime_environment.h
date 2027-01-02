#pragma once

#include <arc/persistence/persistence.h>
#include <arc/ecs/world.h>

namespace arc::scene::detail
{
// Expand the editor's composite WorldEnvironment record into runtime components.
bool populate_environment_settings(ecs::world& world, ecs::entity entity,
                                   const persistence::archive_component_record& record, std::string& error);
} // namespace arc::scene::detail
