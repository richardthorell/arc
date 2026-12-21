#include <arc/editor/data_asset_document.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>

namespace arc::editor
{
namespace
{
using json = nlohmann::json;

bool collect_references(const json& value, json& dependencies)
{
    if (value.is_object())
    {
        if (value.contains("guid") && value.contains("expectedType"))
        {
            if (!value["guid"].is_string() || !value["expectedType"].is_string()) return false;
            const auto guid = assets::parse_asset_guid(value["guid"].get<std::string>());
            const auto type = assets::parse_asset_type_id(value["expectedType"].get<std::string>());
            if (!guid || !guid->valid() || !type || !type->valid()) return false;
            dependencies.push_back({{"guid", assets::to_string(*guid)},
                                    {"expectedType", assets::to_string(*type)},
                                    {"pathHint", value.value("pathHint", std::string{})},
                                    {"required", true}});
        }
        for (const auto& child : value)
            if (!collect_references(child, dependencies)) return false;
    }
    else if (value.is_array())
        for (const auto& child : value)
            if (!collect_references(child, dependencies)) return false;
    return true;
}
} // namespace

persistence::document_save_result
save_project_component_data_asset(const editor_scene_state& scene, ecs::entity_guid entity, ecs::component_type_id type,
                                  assets::asset_guid guid, const std::filesystem::path& path)
{
    const auto failure = [](std::string error) { return persistence::document_save_result{.error = std::move(error)}; };
    if (!entity.valid() || !type.valid() || !guid.valid() || path.extension() != ".arcdata")
        return failure("Data asset authoring requires valid entity/type/asset IDs and an .arcdata path");
    if (!find_entity_by_guid(scene, entity).valid()) return failure("Selected data definition entity no longer exists");
    const auto found = std::find_if(scene.unknown_component_records.begin(), scene.unknown_component_records.end(),
                                    [&](const auto& record) { return record.first == entity; });
    if (found == scene.unknown_component_records.end())
        return failure("Selected entity has no authored project definition");
    const auto records = json::parse(found->second, nullptr, false);
    if (!records.is_object()) return failure("Project component authoring data is malformed");
    try
    {
        const auto component = std::find_if(
            records.begin(), records.end(), [&](const json& value)
            { return value.is_object() && ecs::parse_component_type_id(value.value("typeId", "")) == type; });
        if (component == records.end()) return failure("Selected entity does not contain the requested project type");
        json dependencies = json::array();
        if (!collect_references(*component, dependencies))
            return failure("Data definition has an invalid typed asset reference");
        json source{{"format", "arc.data"},
                    {"formatVersion", persistence::archive_document::current_data_version},
                    {"data", {{"id", assets::to_string(guid)}, {"name", path.stem().string()}}},
                    {"entities", {{{"id", assets::to_string(guid)}, {"components", {{component.key(), *component}}}}}},
                    {"dependencies", std::move(dependencies)}};
        const persistence::component_persistence_registry registry;
        const auto document = persistence::read_reflected_json(source.dump(), registry);
        if (!document.succeeded()) return failure(document.error);
        const auto valid = persistence::validate_data_asset(document.document);
        if (!valid) return failure(valid.error().message);
        std::error_code error;
        if (std::filesystem::exists(path, error))
        {
            const auto previous = persistence::document_store{}.load_json(path);
            if (!previous.succeeded) return failure(previous.error);
            const auto parsed = persistence::read_reflected_json(previous.text, registry);
            if (!parsed.succeeded() || !persistence::validate_data_asset(parsed.document) ||
                parsed.document.id != document.document.id ||
                parsed.document.entities.front().components.front().type != type)
                return failure("Existing data definition has a different identity or project type");
        }
        if (error) return failure("Cannot inspect the existing data asset: " + error.message());
        const auto encoded = persistence::write_reflected_json(document.document, true);
        if (!encoded) return failure(encoded.error().message);
        return persistence::document_store{}.save_json(path, encoded.value());
    }
    catch (const json::exception& error)
    {
        return failure("Project data definition is malformed: " + std::string(error.what()));
    }
}

} // namespace arc::editor
