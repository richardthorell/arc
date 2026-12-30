#include <arc/project/runtime_light_resources.h>
#include <arc/render/cooked_texture.h>
#include <arc/scene/photometric_asset.h>

namespace arc::project
{
scene::light_assets_result decode_cooked_light_assets(runtime_catalog_session& catalog, ecs::world& world)
{
    return scene::decode_scene_light_assets(
        world,
        [&](assets::asset_reference& reference) -> scene::light_texture_result
        {
            if (!reference.guid.valid()) return scene::light_texture_result::failure("Cooked light asset has no GUID");
            const bool ies = reference.expected_type == assets::asset_types::photometric_profile;
            auto bytes = catalog.read_active_artifact(reference.guid, reference.expected_type,
                                                      ies ? assets::artifact_schemas::photometric_profile
                                                          : assets::artifact_schemas::texture);
            if (!bytes) return scene::light_texture_result::failure(bytes.error().message);
            if (!ies) return render::decode_cooked_texture_data(bytes.value());
            const auto profile = scene::decode_photometric_profile_artifact(bytes.value());
            if (!profile) return scene::light_texture_result::failure(profile.error);
            return render::make_photometric_texture(profile.profile);
        });
}
} // namespace arc::project
