#include <arc/scene/light_assets.h>
#include <arc/scene/components.h>

#include <map>

namespace arc::scene
{
namespace
{
template <class Visitor> void visit(ecs::world& world, Visitor&& visitor)
{
    for (const auto entity : world.entities())
    {
        if (auto* light = world.try_get<directional_light_component>(entity))
            visitor(light->cookie_asset, light->cookie_texture, assets::asset_types::texture_2d);
        if (auto* light = world.try_get<point_light_component>(entity))
            visitor(light->ies_profile, light->ies_texture, assets::asset_types::photometric_profile);
        if (auto* light = world.try_get<spot_light_component>(entity))
        {
            visitor(light->cookie_asset, light->cookie_texture, assets::asset_types::texture_2d);
            visitor(light->ies_profile, light->ies_texture, assets::asset_types::photometric_profile);
        }
    }
}
} // namespace

light_assets_result decode_scene_light_assets(ecs::world& world, const light_texture_loader& loader)
{
    std::vector<cooked_texture_upload> uploads;
    std::map<assets::asset_guid, assets::asset_type_id> loaded;
    std::string error;
    visit(world,
          [&](assets::asset_reference& reference, render::texture_handle&, assets::asset_type_id expected)
          {
              if (!error.empty() || (!reference.guid.valid() && reference.path_hint.empty())) return;
              if (reference.expected_type.valid() && reference.expected_type != expected)
              {
                  error = "Light-shaping asset has the wrong type: " + reference.path_hint;
                  return;
              }
              reference.expected_type = expected;
              const auto already_loaded = [&]
              {
                  const auto found = loaded.find(reference.guid);
                  if (found == loaded.end()) return false;
                  if (found->second != expected) error = "Light-shaping GUID has conflicting asset types";
                  return true;
              };
              if (reference.guid.valid() && already_loaded()) return;
              auto texture = loader(reference);
              if (!texture)
              {
                  error = "Light-shaping asset '" + reference.path_hint + "': " + texture.error();
                  return;
              }
              if (!reference.guid.valid())
              {
                  error = "Light-shaping loader did not resolve a stable asset GUID";
                  return;
              }
              // A path-only reference may resolve to a previously decoded GUID.
              if (already_loaded()) return;
              auto& data = texture.value();
              if (data.dimension != render::texture_dimension::texture_2d || data.array_layers != 1u || !data.width ||
                  !data.height)
              {
                  error = "Light-shaping asset must be a nonempty 2D image";
                  return;
              }
              if (data.mips.empty() && data.has_pixels())
                  data.mips.push_back(
                      {.width = data.width, .height = data.height, .offset = 0, .size = data.pixels.size()});
              loaded.emplace(reference.guid, expected);
              uploads.push_back({reference.guid, std::move(texture).value()});
          });
    if (!error.empty()) return light_assets_result::failure(std::move(error));
    return light_assets_result::success(std::move(uploads));
}

void bind_scene_light_assets(ecs::world& world, std::span<const cooked_texture_residency> residency)
{
    visit(world, [&](assets::asset_reference& reference, render::texture_handle& target, assets::asset_type_id)
          { target = find_cooked_scene_texture(residency, reference.guid); });
}
} // namespace arc::scene
