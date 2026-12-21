#include <arc/persistence/data_asset.h>

#include <algorithm>
#include <unordered_set>

namespace arc::persistence
{

persistence_status validate_data_asset(const archive_document& document)
{
    const auto failure = [](std::string message)
    {
        return persistence_status::failure(
            {.code = persistence_error_code::malformed_archive, .message = std::move(message)});
    };
    if (document.kind != document_kind::data_asset ||
        document.format_version != archive_document::current_data_version || !document.id.valid() ||
        document.root.valid() || document.entities.size() != 1)
        return failure("Data asset requires one definition record and a valid asset identity");
    const auto& record = document.entities.front();
    if (record.id != document.id || record.parent.valid() || record.region.valid() || record.components.size() != 1)
        return failure("Data asset definition cannot contain a hierarchy or multiple types");
    const auto& definition = record.components.front();
    if (!definition.type.valid() || definition.name.empty() || definition.schema_version == 0)
        return failure("Data asset definition schema is incomplete");
    std::unordered_set<ecs::component_field_id> field_ids;
    std::unordered_set<std::string_view> field_names;
    for (const auto& field : definition.fields)
        if (field.id == 0 || field.name.empty() || field.name == "typeId" || field.name == "version" ||
            field.name == "_arcFieldIds" || !field_ids.insert(field.id).second ||
            !field_names.insert(field.name).second)
            return failure("Data asset fields require unique nonzero IDs and non-reserved names");
    for (const auto& dependency : document.dependencies)
    {
        if (!dependency.required) return failure("Data asset dependencies must be required");
        if (!dependency.reference.guid.valid() || !dependency.reference.expected_type.valid())
            return failure("Data asset dependencies require a GUID and expected asset type");
    }
    return persistence_status::success();
}

data_asset_document_result make_data_asset(assets::asset_guid guid, std::string name,
                                           ecs::component_type_id definition_type, const void* definition,
                                           const component_persistence_registry& components,
                                           std::span<const dependency_manifest_entry> dependencies)
{
    archive_document document;
    document.kind = document_kind::data_asset;
    document.format_version = archive_document::current_data_version;
    document.id = {guid.high, guid.low};
    document.name = std::move(name);
    document.dependencies.assign(dependencies.begin(), dependencies.end());
    archive_component_record record;
    const auto encoded = components.encode(definition_type, definition, record);
    if (!encoded) return data_asset_document_result::failure(encoded.error());
    document.entities.push_back({.id = document.id, .components = {std::move(record)}});
    const auto valid = validate_data_asset(document);
    if (!valid) return data_asset_document_result::failure(valid.error());
    return data_asset_document_result::success(std::move(document));
}

archive_result read_data_asset(std::span<const std::byte> bytes, assets::asset_guid expected_guid,
                               const component_persistence_registry& components,
                               const schema_migration_registry* migrations)
{
    auto result = read_tagged_binary(bytes, components, migrations);
    if (!result.succeeded()) return result;
    const auto valid = validate_data_asset(result.document);
    if (!valid)
        result.error = valid.error().message;
    else if (!expected_guid.valid() || result.document.id.high != expected_guid.high ||
             result.document.id.low != expected_guid.low)
        result.error = "Cooked data asset identity does not match the requested GUID";
    return result;
}

data_asset_cook_processor::data_asset_cook_processor()
{
    descriptor_ = {.id = assets::cook_processor_ids::data_asset,
                   .name = "ARC reflected data",
                   .schema = assets::artifact_schemas::data_asset,
                   .input_types = {assets::asset_types::data_asset}};
}

const assets::asset_cook_processor_descriptor& data_asset_cook_processor::descriptor() const noexcept
{
    return descriptor_;
}

std::string data_asset_cook_processor::toolchain_fingerprint() const
{
    return "arc.reflected-data/1";
}

assets::asset_cook_result data_asset_cook_processor::cook(const assets::asset_cook_context& context)
{
    const auto failure = [&](assets::asset_error_code code, std::string message)
    {
        return assets::asset_cook_result{.error = {.code = code,
                                                   .guid = context.asset.guid,
                                                   .path = context.source.source_path,
                                                   .message = std::move(message)}};
    };
    if (context.cancellation.stop_requested())
        return failure(assets::asset_error_code::cancelled, "Data asset cooking was cancelled");
    const component_persistence_registry components;
    const std::string_view source(reinterpret_cast<const char*>(context.source.bytes.data()),
                                  context.source.bytes.size());
    auto document = read_reflected_json(source, components);
    if (!document.succeeded()) return failure(assets::asset_error_code::import_failed, document.error);
    const auto valid = validate_data_asset(document.document);
    if (!valid) return failure(assets::asset_error_code::import_failed, valid.error().message);
    if (document.document.id.high != context.asset.guid.high || document.document.id.low != context.asset.guid.low)
        return failure(assets::asset_error_code::invalid_metadata, "Data asset GUID differs from its metadata sidecar");
    for (const auto& dependency : document.document.dependencies)
    {
        const auto found =
            std::find_if(context.dependencies.begin(), context.dependencies.end(),
                         [&](const auto& candidate) { return candidate.guid == dependency.reference.guid; });
        if (found == context.dependencies.end() ||
            (found != context.dependencies.end() && found->type != dependency.reference.expected_type))
            return failure(assets::asset_error_code::dependency_failed,
                           "Data asset dependency is unresolved or has the wrong type: " +
                               assets::to_string(dependency.reference.guid));
    }
    auto bytes = write_tagged_binary(document.document, assets::canonical_cook_target(context.target));
    if (!bytes) return failure(assets::asset_error_code::import_failed, bytes.error().message);
    return {.artifacts = {{.name = "definition",
                           .extension = ".arcdata.bin",
                           .schema = descriptor_.schema,
                           .schema_version = descriptor_.schema_version,
                           .bytes = std::move(bytes).value()}}};
}

} // namespace arc::persistence
