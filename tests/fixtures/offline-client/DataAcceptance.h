#pragma once

#include "OfflineFixtureRuntime.reflection.h"
#include <arc/persistence/data_asset.h>
#include <arc/project/runtime_content_service.h>
#include <arc/framework/runtime.h>
#include <arc/scene/runtime_scene.h>

#include <iostream>
#include <stdexcept>

namespace offline_fixture
{
inline constexpr arc::assets::asset_guid data_definition_guid{0xda7a0ff100000001ull, 1};

inline void verify_data_acceptance(arc::framework::runtime& host, arc::framework::runtime_world& world)
{
    (void)world;
    auto* content =
        host.services().find<arc::project::runtime_content_service>(arc::project::runtime_content_service_id);
    if (!content) throw std::runtime_error("Public runtime content service is unavailable");
    const auto bytes = content->read_active_artifact(data_definition_guid, arc::assets::asset_types::data_asset,
                                                     arc::assets::artifact_schemas::data_asset, "definition");
    if (!bytes) throw std::runtime_error("Packaged data definition is missing: " + bytes.error().message);
    arc::scene::runtime_scene_registry schemas;
    if (!OfflineFixture::generated::register_scene_components(schemas))
        throw std::runtime_error("Cannot register data definition schema");
    const auto decoded = arc::persistence::read_data_asset(bytes.value(), data_definition_guid, schemas.components());
    if (!decoded.succeeded()) throw std::runtime_error(decoded.error);
    const auto definition = arc::persistence::decode_data_asset<OfflineFixture::gameplay_stats_component>(
        decoded.document, schemas.components());
    if (!definition || definition.value().health != 37.0F)
        throw std::runtime_error("Packaged typed data definition did not retain its authored value");
    const auto missing =
        content->read_active_artifact({data_definition_guid.high, 99}, arc::assets::asset_types::data_asset,
                                      arc::assets::artifact_schemas::data_asset, "definition");
    const auto wrong_type = content->read_active_artifact(data_definition_guid, arc::assets::asset_types::material,
                                                          arc::assets::artifact_schemas::data_asset, "definition");
    if (missing || wrong_type)
        throw std::runtime_error("Runtime content reference validation accepted an invalid asset");
    std::cout << "ARC offline data definition value " << definition.value().health << '\n';
}
} // namespace offline_fixture
