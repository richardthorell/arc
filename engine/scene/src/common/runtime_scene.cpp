#include <arc/scene/runtime_scene.h>

#include <arc/ecs/hierarchy.h>
#include <arc/scene/components.h>
#include <arc/scene/persistence.h>

#include <algorithm>
#include <exception>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace arc::scene
{
namespace
{

template <class Component>
bool decode_component(ecs::world& destination, ecs::entity entity, const persistence::archive_component_record& record,
                      const persistence::component_persistence_registry& registry, std::string& error)
{
    Component value{};
    const auto status = registry.decode(record.type, &value, record);
    if (!status)
    {
        error = "Cannot decode component '" + record.name + "': " + status.error().message;
        return false;
    }
    // Asset identity is carried by the cooked dependency manifest. Any
    // serialized renderer handles are process-local and must not survive boot.
    if constexpr (std::is_same_v<Component, mesh_renderer_component>)
    {
        value.mesh = render::geometry_resource_handle{};
        value.material = {};
    }
    else if constexpr (std::is_same_v<Component, virtual_mesh_renderer_component> ||
                       std::is_same_v<Component, skinned_mesh_renderer_component>)
    {
        value.mesh = {};
        value.material = {};
    }
    destination.emplace<Component>(entity, std::move(value));
    return true;
}

bool populate_component(ecs::world& destination, ecs::entity entity,
                        const persistence::archive_component_record& record,
                        const persistence::component_persistence_registry& registry,
                        const runtime_scene_registry& project_components, std::string& error)
{
    if (!record.known)
    {
        error = "Cooked scene has an unregistered component '" + record.name + "'";
        return false;
    }
    const auto* persistence = registry.find(record.type);
    if (persistence && persistence->component && record.schema_version != persistence->component->schema_version)
    {
        error = "Cooked component '" + record.name + "' has an unsupported schema version";
        return false;
    }
    const bool custom_serialization =
        persistence && persistence->component && persistence->component->custom_serialization;
    if (!custom_serialization)
        for (const auto& field : record.fields)
        {
            if (!field.known)
            {
                error = "Cooked component '" + record.name + "' has an unsupported field '" + field.name + "'";
                return false;
            }
        }
    if (record.type == ecs::component_metadata<world_environment_component>().id)
    {
        if (!decode_component<world_environment_component>(destination, entity, record, registry, error)) return false;
        if (!destination.has<sky_atmosphere_component>(entity)) destination.emplace<sky_atmosphere_component>(entity);
        if (!destination.has<celestial_sky_component>(entity)) destination.emplace<celestial_sky_component>(entity);
        if (!destination.has<cloud_layers_component>(entity)) destination.emplace<cloud_layers_component>(entity);
        if (!destination.has<environment_lighting_component>(entity))
            destination.emplace<environment_lighting_component>(entity);
        if (!destination.has<height_fog_component>(entity)) destination.emplace<height_fog_component>(entity);
        return true;
    }
#define ARC_DECODE_SCENE_COMPONENT(Type)                                                                               \
    if (record.type == ecs::component_metadata<Type>().id)                                                             \
    return decode_component<Type>(destination, entity, record, registry, error)

    ARC_DECODE_SCENE_COMPONENT(name_component);
    ARC_DECODE_SCENE_COMPONENT(transform_component);
    ARC_DECODE_SCENE_COMPONENT(tag_component);
    ARC_DECODE_SCENE_COMPONENT(active_component);
    ARC_DECODE_SCENE_COMPONENT(bounds_component);
    ARC_DECODE_SCENE_COMPONENT(camera_component);
    ARC_DECODE_SCENE_COMPONENT(mesh_renderer_component);
    ARC_DECODE_SCENE_COMPONENT(virtual_mesh_renderer_component);
    ARC_DECODE_SCENE_COMPONENT(skinned_mesh_renderer_component);
    ARC_DECODE_SCENE_COMPONENT(lod_component);
    ARC_DECODE_SCENE_COMPONENT(instance_group_component);
    ARC_DECODE_SCENE_COMPONENT(render_layer_component);
    ARC_DECODE_SCENE_COMPONENT(mobility_component);
    ARC_DECODE_SCENE_COMPONENT(directional_light_component);
    ARC_DECODE_SCENE_COMPONENT(point_light_component);
    ARC_DECODE_SCENE_COMPONENT(spot_light_component);
    ARC_DECODE_SCENE_COMPONENT(area_light_component);
    ARC_DECODE_SCENE_COMPONENT(reflection_probe_component);
    ARC_DECODE_SCENE_COMPONENT(irradiance_probe_component);
    ARC_DECODE_SCENE_COMPONENT(irradiance_probe_volume_component);
    ARC_DECODE_SCENE_COMPONENT(baked_lighting_component);
    ARC_DECODE_SCENE_COMPONENT(indirect_lighting_component);
    ARC_DECODE_SCENE_COMPONENT(world_environment_component);
    ARC_DECODE_SCENE_COMPONENT(sky_atmosphere_component);
    ARC_DECODE_SCENE_COMPONENT(celestial_sky_component);
    ARC_DECODE_SCENE_COMPONENT(cloud_layers_component);
    ARC_DECODE_SCENE_COMPONENT(environment_lighting_component);
    ARC_DECODE_SCENE_COMPONENT(height_fog_component);
    ARC_DECODE_SCENE_COMPONENT(terrain_component);
    ARC_DECODE_SCENE_COMPONENT(water_component);
    ARC_DECODE_SCENE_COMPONENT(vegetation_component);
    ARC_DECODE_SCENE_COMPONENT(decal_component);
    ARC_DECODE_SCENE_COMPONENT(static_collider_component);
    ARC_DECODE_SCENE_COMPONENT(character_controller_component);
    ARC_DECODE_SCENE_COMPONENT(ecs::prefab_instance_component);
    ARC_DECODE_SCENE_COMPONENT(ecs::world_region_component);
#undef ARC_DECODE_SCENE_COMPONENT
    if (const auto factory = project_components.find_factory(record.type))
    {
        error = factory(destination, entity, record, registry);
        return error.empty();
    }
    error = "Cooked scene component '" + record.name + "' has no runtime ECS factory";
    return false;
}

std::pair<std::string, bool> authored_mesh_source(const persistence::archive_entity_record& record)
{
    if (record.extensions.kind != persistence::archive_value_kind::object) return {};
    for (const auto& extension : record.extensions.object)
    {
        if (extension.name != "assetBinding" || extension.value.kind != persistence::archive_value_kind::object)
            continue;
        std::string subresource;
        bool procedural_primitive = false;
        for (const auto& field : extension.value.object)
        {
            if (field.name == "subresource" && field.value.kind == persistence::archive_value_kind::string)
                subresource = field.value.string;
            else if (field.name == "kind" && field.value.kind == persistence::archive_value_kind::string)
                procedural_primitive = field.value.string == "primitive";
        }
        return {std::move(subresource), procedural_primitive};
    }
    return {};
}

} // namespace

bool runtime_scene_registry::register_component(persistence::component_persistence_descriptor descriptor,
                                                factory materialize)
{
    if (!descriptor.component) return false;
    const auto type = descriptor.component->id;
    if (!components_.register_component(std::move(descriptor))) return false;
    factories_.emplace_back(type, materialize);
    return true;
}

bool runtime_scene_registry::register_migration(ecs::component_type_id type, std::uint32_t from, std::uint32_t to,
                                                persistence::component_migration migration)
{
    return migrations_.register_component(type, from, to, std::move(migration));
}

const persistence::component_persistence_registry& runtime_scene_registry::components() const noexcept
{
    return components_;
}

const persistence::schema_migration_registry& runtime_scene_registry::migrations() const noexcept
{
    return migrations_;
}

runtime_scene_registry::factory runtime_scene_registry::find_factory(ecs::component_type_id type) const noexcept
{
    for (const auto& [candidate, materialize] : factories_)
        if (candidate == type) return materialize;
    return nullptr;
}

std::string materialize_cooked_scene(ecs::world& destination, std::span<const std::byte> bytes,
                                     cooked_scene_mesh_bindings* bindings)
{
    return materialize_cooked_scene(destination, bytes, runtime_scene_registry{}, bindings);
}

std::string materialize_cooked_scene(ecs::world& destination, std::span<const std::byte> bytes,
                                     const runtime_scene_registry& project_components,
                                     cooked_scene_mesh_bindings* bindings)
{
    if (bindings) bindings->clear();
    if (destination.live_count() != 0) return "Cooked scene requires an initially empty ECS world";

    auto components = project_components.components();
    auto migrations = project_components.migrations();
    const auto migration_status = register_persistence_migrations(migrations);
    if (!register_persistence_components(components) || !migration_status)
        return "Cannot initialize runtime scene persistence registry";

    auto archive = persistence::read_tagged_binary(bytes, components, &migrations);
    if (!archive.succeeded()) return "Cannot decode cooked scene: " + archive.error;
    if (!archive.integrity_verified || archive.document.kind != persistence::document_kind::scene ||
        !archive.document.id.valid() || archive.target_identity.empty())
        return "Cooked scene has invalid integrity, identity, kind or cook target";

    // The standalone cooker preserves project records without loading game
    // DLLs. Resolve those records only through this project's explicit schema.
    // Stable IDs take precedence; authored names bind previously unknown fields.
    for (auto& entity : archive.document.entities)
        for (auto& component : entity.components)
        {
            const auto* registered = project_components.components().find(component.type);
            if (!registered || !registered->component) continue;
            component.known = true;
            const auto fields = registered->component->fields;
            for (auto& field : component.fields)
            {
                auto metadata =
                    std::find_if(fields.begin(), fields.end(), [&](const auto& entry) { return entry.id == field.id; });
                if (metadata == fields.end() && !field.known)
                    metadata = std::find_if(fields.begin(), fields.end(),
                                            [&](const auto& entry) { return entry.name == field.name; });
                field.known = metadata != fields.end();
                if (field.known) field.id = metadata->id;
            }
        }

    std::unordered_map<ecs::entity_guid, ecs::entity, ecs::entity_guid_hash> handles;
    handles.reserve(archive.document.entities.size());
    std::vector<ecs::entity> created;
    created.reserve(archive.document.entities.size());
    cooked_scene_mesh_bindings staged_bindings;
    const auto rollback = [&](std::string message)
    {
        for (auto it = created.rbegin(); it != created.rend(); ++it)
            destination.destroy(*it);
        return message;
    };

    try
    {
        // Create every entity first so parent references may point forward.
        for (const auto& record : archive.document.entities)
        {
            if (!record.id.valid() || handles.contains(record.id))
                return rollback("Cooked scene contains a duplicate or invalid entity GUID");
            const auto entity = destination.create();
            created.push_back(entity);
            handles.emplace(record.id, entity);
            destination.emplace<ecs::persistent_id_component>(entity, record.id);
        }

        for (const auto& record : archive.document.entities)
        {
            const auto entity = handles.at(record.id);
            if (record.region.valid())
                return rollback("Cooked scene requires runtime region activation not yet available");
            for (const auto& component : record.components)
            {
                if (component.type == ecs::component_metadata<ecs::persistent_id_component>().id ||
                    component.type == ecs::component_metadata<ecs::hierarchy_component>().id)
                    return rollback("Cooked scene contains a reserved runtime identity/hierarchy component");
                std::string error;
                if (!populate_component(destination, entity, component, components, project_components, error))
                    return rollback("Entity " + ecs::to_string(record.id) + ": " + error);
            }
        }

        // Apply sibling order after all components have been materialized.
        std::vector<const persistence::archive_entity_record*> ordered;
        ordered.reserve(archive.document.entities.size());
        for (const auto& record : archive.document.entities)
            if (record.parent.valid()) ordered.push_back(&record);
        std::sort(ordered.begin(), ordered.end(),
                  [](const auto* a, const auto* b)
                  {
                      if (a->parent != b->parent) return a->parent < b->parent;
                      if (a->sibling_order != b->sibling_order) return a->sibling_order < b->sibling_order;
                      return a->id < b->id;
                  });
        for (const auto* record : ordered)
        {
            const auto parent = handles.find(record->parent);
            if (parent == handles.end() || !ecs::reparent(destination, handles.at(record->id), parent->second))
                return rollback("Cooked scene has missing or cyclic parent for " + ecs::to_string(record->id));
        }

        // GPU handles belong to the renderer generation. Read authored GUIDs
        // from the archive's manifest instead, keyed by the stable entity ID.
        const auto mesh_component_id = ecs::component_metadata<mesh_renderer_component>().id;
        std::unordered_map<ecs::entity_guid, std::size_t, ecs::entity_guid_hash> binding_indices;
        for (const auto& dependency : archive.document.dependencies)
        {
            assets::asset_reference* light_reference = nullptr;
            const bool directional =
                dependency.owner_component == ecs::component_metadata<directional_light_component>().id;
            const bool point = dependency.owner_component == ecs::component_metadata<point_light_component>().id;
            const bool spot = dependency.owner_component == ecs::component_metadata<spot_light_component>().id;
            if (directional || point || spot)
            {
                const auto owner = handles.find(dependency.owner_entity);
                if (owner == handles.end()) return rollback("Cooked light asset has no owning entity");
                if (directional && dependency.owner_field == 1u)
                    if (auto* light = destination.try_get<directional_light_component>(owner->second))
                        light_reference = &light->cookie_asset;
                if (point && dependency.owner_field == 2u)
                    if (auto* light = destination.try_get<point_light_component>(owner->second))
                        light_reference = &light->ies_profile;
                if (spot)
                    if (auto* light = destination.try_get<spot_light_component>(owner->second))
                    {
                        if (dependency.owner_field == 1u) light_reference = &light->cookie_asset;
                        if (dependency.owner_field == 2u) light_reference = &light->ies_profile;
                    }
                if (!light_reference) return rollback("Cooked light asset has an invalid owner or field");
                const auto expected = dependency.owner_field == 1u ? assets::asset_types::texture_2d
                                                                   : assets::asset_types::photometric_profile;
                if (!dependency.reference.guid.valid() || dependency.reference.expected_type != expected)
                    return rollback("Cooked light asset requires a GUID and matching type");
                if (light_reference->guid.valid() && light_reference->guid != dependency.reference.guid)
                    return rollback("Cooked light asset identity disagrees with its manifest");
                *light_reference = dependency.reference;
                continue;
            }
            if (dependency.owner_component != mesh_component_id ||
                (dependency.owner_field != 1u && dependency.owner_field != 2u))
                continue;

            const auto owner = handles.find(dependency.owner_entity);
            if (owner == handles.end() || !destination.has<mesh_renderer_component>(owner->second))
                return rollback("Cooked mesh binding has no owning MeshRenderer entity");
            if (!dependency.reference.guid.valid())
            {
                if (dependency.required) return rollback("Required cooked mesh binding has no asset GUID");
                continue;
            }

            const auto type = dependency.reference.expected_type;
            if (dependency.owner_field == 1u && type.valid() && type != assets::asset_types::unknown &&
                type != assets::asset_types::imported_scene && type != assets::asset_types::static_mesh)
                return rollback("Cooked mesh binding has an incompatible asset type");
            if (dependency.owner_field == 2u && type.valid() && type != assets::asset_types::unknown &&
                type != assets::asset_types::material && type != assets::asset_types::material_instance)
                return rollback("Cooked material binding has an incompatible asset type");

            const auto [it, inserted] = binding_indices.try_emplace(dependency.owner_entity, staged_bindings.size());
            if (inserted) staged_bindings.push_back({.entity = dependency.owner_entity});
            auto& binding = staged_bindings[it->second];
            auto& slot = dependency.owner_field == 1u ? binding.source : binding.material;
            if (slot.guid.valid()) return rollback("Cooked scene contains duplicate mesh/material binding");
            slot = dependency.reference;
        }

        // Preserve authored model subresources and renderer-owned primitives.
        for (const auto& record : archive.document.entities)
        {
            auto found = binding_indices.find(record.id);
            auto [subresource, procedural_primitive] = authored_mesh_source(record);
            if (procedural_primitive)
            {
                const auto owner = handles.find(record.id);
                if (owner == handles.end() || !destination.has<mesh_renderer_component>(owner->second))
                    return rollback("Cooked primitive binding has no owning MeshRenderer entity");
                if (found == binding_indices.end())
                {
                    const auto [inserted, binding_created] =
                        binding_indices.try_emplace(record.id, staged_bindings.size());
                    if (binding_created) staged_bindings.push_back({.entity = record.id});
                    found = inserted;
                }
                staged_bindings[found->second].procedural_primitive = true;
            }
            if (found != binding_indices.end()) staged_bindings[found->second].subresource = std::move(subresource);
        }
    }
    catch (const std::exception& error)
    {
        return rollback(std::string("Cooked scene ECS materialization failed: ") + error.what());
    }
    catch (...)
    {
        return rollback("Cooked scene ECS materialization failed with an unknown exception");
    }

    if (bindings) *bindings = std::move(staged_bindings);
    return {};
}

} // namespace arc::scene
