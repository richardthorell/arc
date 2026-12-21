#pragma once

#include <arc/editor/editor_state.h>
#include <arc/persistence/data_asset.h>

namespace arc::editor
{

/** Save an Inspector-authored project component as a reusable typed definition.
 * The selected scene entity is unchanged. Existing files must retain their asset GUID and project type.
 * This native authoring API reuses the project component's stable field IDs and persistence envelope.
 */
[[nodiscard]] persistence::document_save_result
save_project_component_data_asset(const editor_scene_state& scene, ecs::entity_guid entity, ecs::component_type_id type,
                                  assets::asset_guid guid, const std::filesystem::path& path);

} // namespace arc::editor
