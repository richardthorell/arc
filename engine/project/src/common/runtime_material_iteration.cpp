#include <arc/project/runtime_material_iteration.h>

#include <map>
#include <tuple>

namespace arc::project
{
project_status validate_material_iteration(const assets::cook_manifest& active, const assets::cook_manifest& candidate)
{
    const auto reject = []
    {
        return project_status::failure({.code = project_error_code::invalid_descriptor,
                                        .field = "content.iteration",
                                        .message = "Only saved material parameters can update during Play; restart "
                                                   "Play for shader, texture, scene or dependency changes"});
    };
    if (active.version != candidate.version ||
        assets::canonical_cook_target(active.target) != assets::canonical_cook_target(candidate.target) ||
        active.roots != candidate.roots || active.bundle_ids != candidate.bundle_ids ||
        active.dependency_closure != candidate.dependency_closure ||
        active.artifacts.size() != candidate.artifacts.size())
        return reject();
    std::map<assets::asset_guid, std::vector<assets::asset_guid>> dependencies;
    for (const auto& edge : active.dependency_edges)
        if (!dependencies.emplace(edge.asset, edge.dependencies).second) return reject();
    for (const auto& edge : candidate.dependency_edges)
    {
        const auto found = dependencies.find(edge.asset);
        if (found == dependencies.end() || found->second != edge.dependencies) return reject();
        dependencies.erase(found);
    }
    if (!dependencies.empty()) return reject();
    using key = std::tuple<assets::asset_guid, assets::artifact_schema_id, std::string>;
    std::map<key, const assets::cook_manifest_artifact*> prior;
    for (const auto& artifact : active.artifacts)
        if (!prior.emplace(key{artifact.asset, artifact.schema, artifact.name}, &artifact).second) return reject();
    for (const auto& artifact : candidate.artifacts)
    {
        const auto found = prior.find({artifact.asset, artifact.schema, artifact.name});
        if (found == prior.end()) return reject();
        const auto& old = *found->second;
        if (old.type != artifact.type || old.schema_version != artifact.schema_version) return reject();
        if (old.hash != artifact.hash || old.size != artifact.size)
        {
            const bool material =
                artifact.type == assets::asset_types::material && artifact.schema == assets::artifact_schemas::material;
            const bool instance = artifact.type == assets::asset_types::material_instance &&
                                  artifact.schema == assets::artifact_schemas::material_instance;
            if (!material && !instance) return reject();
        }
        prior.erase(found);
    }
    return prior.empty() ? project_status::success() : reject();
}
} // namespace arc::project
