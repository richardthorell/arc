#pragma once

/** @file
 * @brief Materialize validated cooked scene archives into a runtime ECS world.
 */

#include <arc/assets/assets.h>
#include <arc/ecs/identity.h>
#include <arc/ecs/world.h>
#include <arc/persistence/persistence.h>

#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace arc::scene
{

/** Stable authored references from the cooked scene dependency manifest.
 * Renderer resource handles are allocated separately for each renderer generation.
 */
struct cooked_scene_mesh_binding
{
    ecs::entity_guid entity{};
    assets::asset_reference source;
    assets::asset_reference material;
    std::string subresource;
    bool procedural_primitive{};
};

using cooked_scene_mesh_bindings = std::vector<cooked_scene_mesh_binding>;
using cooked_scene_bytes = std::span<const std::byte>;

/** Project-owned schema, migrations and factories used only while loading a scene.
 * Component metadata and factory code must outlive the registry and each load.
 * Built-in registrations are added separately and cannot be overridden.
 */
class runtime_scene_registry final
{
public:
    using factory = std::string (*)(ecs::world&, ecs::entity, const persistence::archive_component_record&,
                                    const persistence::component_persistence_registry&);

    bool register_component(persistence::component_persistence_descriptor descriptor, factory materialize);
    bool register_migration(ecs::component_type_id type, std::uint32_t from, std::uint32_t to,
                            persistence::component_migration migration);

    template <class Component> bool register_component()
    {
        return register_component({&ecs::component_metadata<Component>()},
                                  [](ecs::world& world, ecs::entity entity,
                                     const persistence::archive_component_record& record,
                                     const persistence::component_persistence_registry& components) -> std::string
                                  {
                                      Component value{};
                                      const auto decoded = components.decode(record.type, &value, record);
                                      if (!decoded) return decoded.error().message;
                                      world.emplace<Component>(entity, std::move(value));
                                      return {};
                                  });
    }

    [[nodiscard]] const persistence::component_persistence_registry& components() const noexcept;
    [[nodiscard]] const persistence::schema_migration_registry& migrations() const noexcept;
    [[nodiscard]] factory find_factory(ecs::component_type_id type) const noexcept;

private:
    persistence::component_persistence_registry components_;
    persistence::schema_migration_registry migrations_;
    std::vector<std::pair<ecs::component_type_id, factory>> factories_;
};

/**
 * Decode the same tagged-binary scene archive emitted by the ARC cooker.
 * Returns an empty string on success, or an actionable failure.
 *
 * The destination must initially be empty. Component and hierarchy failures
 * roll back created entities. Unsupported component types fail closed rather
 * than silently producing an incomplete packaged scene.
 */
[[nodiscard]] std::string materialize_cooked_scene(ecs::world& destination, cooked_scene_bytes bytes,
                                                   cooked_scene_mesh_bindings* bindings = nullptr);

/** Load using explicit project registrations, preserving the same transactional rollback contract. */
[[nodiscard]] std::string materialize_cooked_scene(ecs::world& destination, cooked_scene_bytes bytes,
                                                   const runtime_scene_registry& project_components,
                                                   cooked_scene_mesh_bindings* bindings = nullptr);

} // namespace arc::scene
