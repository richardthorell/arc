#include <arc/scene/cooked_mesh_hydration.h>

#include <arc/ecs/hierarchy.h>
#include <arc/scene/components.h>

#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace arc::scene
{
std::string hydrate_cooked_scene_meshes(ecs::world& scene, render::renderer& renderer,
                                        std::span<const cooked_mesh_upload> uploads, cooked_mesh_residencies& residency)
{
    if (!residency.empty()) return "Cooked mesh residency still belongs to an existing renderer generation";
    if (uploads.empty()) return {};

    std::unordered_map<ecs::entity_guid, ecs::entity, ecs::entity_guid_hash> owners;
    for (const auto entity : scene.entities_snapshot())
    {
        const auto* identity = scene.try_get<ecs::persistent_id_component>(entity);
        if (!identity) continue;
        if (!owners.emplace(identity->value, entity).second)
            return "Scene contains duplicate persistent entity identities";
    }

    std::unordered_set<ecs::entity_guid, ecs::entity_guid_hash> unique_uploads;
    std::vector<ecs::entity> destinations;
    destinations.reserve(uploads.size());
    for (const auto& upload : uploads)
    {
        if (!upload.entity.valid() || !unique_uploads.insert(upload.entity).second)
            return "Cooked mesh upload has an invalid or duplicate entity identity";
        const auto found = owners.find(upload.entity);
        if (found == owners.end() || !scene.has<mesh_renderer_component>(found->second))
            return "Cooked mesh upload cannot locate its MeshRenderer entity";
        const auto* component = scene.try_get<mesh_renderer_component>(found->second);
        if (component->mesh.valid()) return "Cooked MeshRenderer still references an older renderer generation";
        const auto& mesh = upload.shared_mesh ? *upload.shared_mesh : upload.mesh;
        if (mesh.vertices.empty() || mesh.indices.empty())
            return "Cooked mesh upload contains no conventional geometry";
        destinations.push_back(found->second);
    }

    cooked_mesh_residencies staged;
    staged.reserve(uploads.size());
    std::unordered_map<const render::mesh_data*, render::mesh_handle> shared_handles;
    for (std::size_t index = 0; index < uploads.size(); ++index)
    {
        const auto& upload = uploads[index];
        const auto* data = upload.shared_mesh ? upload.shared_mesh.get() : &upload.mesh;
        auto found = shared_handles.find(data);
        const auto handle = found != shared_handles.end() ? found->second : renderer.create_mesh(*data);
        if (!handle.valid())
        {
            for (const auto& item : staged)
                static_cast<void>(renderer.destroy_mesh(item.mesh));
            return "Renderer failed to allocate cooked conventional mesh";
        }
        shared_handles.emplace(data, handle);
        staged.push_back({.entity = destinations[index], .mesh = handle});
    }

    std::unordered_map<const render::mesh_data*, geometric::box3f> mesh_bounds;
    for (const auto& item : staged)
    {
        const auto* mesh = renderer.mesh_data_for(item.mesh);
        auto [bounds, inserted] = mesh_bounds.try_emplace(mesh);
        if (inserted)
        {
            const auto& first = mesh->vertices.front();
            const geometric::point3f point{first.position[0], first.position[1], first.position[2]};
            bounds->second = {point, point};
            for (const auto& vertex : mesh->vertices)
                bounds->second = geometric::expand(
                    bounds->second, geometric::point3f{vertex.position[0], vertex.position[1], vertex.position[2]});
        }
        auto& component = scene.get<mesh_renderer_component>(item.entity);
        component.mesh = render::geometry_resource_handle{item.mesh};
        component.representation = render::geometry_representation_policy::conventional;
        // Bounds are derived, not serialized with imported scene bindings. A
        // pivot-sized fallback incorrectly culls off-pivot walls and whole rooms.
        // Rebuild local bounds and let extraction apply the current hierarchy.
        scene.emplace<bounds_component>(item.entity, bounds_component{.local_bounds = bounds->second});
    }
    residency = std::move(staged);
    return {};
}

void release_cooked_scene_meshes(ecs::world& scene, render::renderer& renderer,
                                 cooked_mesh_residencies& residency) noexcept
{
    for (const auto& item : residency)
    {
        if (scene.alive(item.entity))
        {
            auto* component = scene.try_get<mesh_renderer_component>(item.entity);
            if (component && component->mesh.conventional == item.mesh)
                component->mesh = render::geometry_resource_handle{};
        }
        static_cast<void>(renderer.destroy_mesh(item.mesh));
    }
    residency.clear();
}
} // namespace arc::scene
