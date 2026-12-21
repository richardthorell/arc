#pragma once

#include <arc/persistence/persistence.h>
#include <arc/assets/cook.h>

namespace arc::persistence
{

/** A data asset reuses a reflected component schema without creating a runtime entity.
 * Its single archive entity is a storage record only; its identity equals the asset GUID.
 * Project field IDs, codecs, Inspector metadata and migrations remain the same as components.
 * Version 1 supports required GUID dependencies; optional references are rejected explicitly.
 */
[[nodiscard]] persistence_status validate_data_asset(const archive_document& document);

using data_asset_document_result = core::result<archive_document, persistence_error>;

[[nodiscard]] data_asset_document_result make_data_asset(assets::asset_guid guid, std::string name,
                                                         ecs::component_type_id definition_type, const void* definition,
                                                         const component_persistence_registry& components,
                                                         std::span<const dependency_manifest_entry> dependencies = {});

/** Read a cooked definition, validating its GUID, schema and shape before project decode. */
[[nodiscard]] archive_result read_data_asset(std::span<const std::byte> bytes, assets::asset_guid expected_guid,
                                             const component_persistence_registry& components,
                                             const schema_migration_registry* migrations = nullptr);

template <class T>
[[nodiscard]] core::result<T, persistence_error> decode_data_asset(const archive_document& document,
                                                                   const component_persistence_registry& components)
{
    using result = core::result<T, persistence_error>;
    const auto valid = validate_data_asset(document);
    if (!valid) return result::failure(valid.error());
    const auto& record = document.entities.front().components.front();
    const auto& type = ecs::component_metadata<T>();
    if (record.type != type.id || record.schema_version != type.schema_version)
        return result::failure(
            {.code = persistence_error_code::decode_failed,
             .component = record.type,
             .message = "Data asset definition type or schema version does not match the requested type"});
    T value{};
    const auto decoded = components.decode(type.id, &value, record);
    if (!decoded) return result::failure(decoded.error());
    return result::success(std::move(value));
}

/** Standard cooker preserves project field IDs without loading executable project modules. */
class data_asset_cook_processor final : public assets::asset_cook_processor
{
public:
    data_asset_cook_processor();
    [[nodiscard]] const assets::asset_cook_processor_descriptor& descriptor() const noexcept override;
    [[nodiscard]] std::string toolchain_fingerprint() const override;
    [[nodiscard]] assets::asset_cook_result cook(const assets::asset_cook_context& context) override;

private:
    assets::asset_cook_processor_descriptor descriptor_;
};

} // namespace arc::persistence
