#pragma once

#include <arc/framework/service.h>
#include <arc/project/runtime_catalog.h>

namespace arc::project
{
inline constexpr auto runtime_content_service_id = framework::make_runtime_service_id("arc.project.content");

/** Read-only GUID access to the active packaged content. Available during scene
 * activation and fixed systems; borrow the service only until runtime shutdown.
 * Reads are synchronous: load definitions at activation, not every frame. */
class runtime_content_service final : public framework::runtime_service
{
public:
    explicit runtime_content_service(runtime_catalog_session& catalog) noexcept : catalog_(&catalog) {}
    [[nodiscard]] framework::runtime_service_id id() const noexcept override
    {
        return runtime_content_service_id;
    }
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "Runtime Content";
    }
    [[nodiscard]] runtime_artifact_read_result read_active_artifact(assets::asset_guid guid, assets::asset_type_id type,
                                                                    assets::artifact_schema_id schema,
                                                                    std::string_view name = {})
    {
        if (!catalog_) return runtime_artifact_read_result::failure({.message = "Runtime content service has stopped"});
        return catalog_->read_active_artifact(guid, type, schema, name);
    }
    void on_shutdown(framework::runtime_service_context&) noexcept override
    {
        catalog_ = nullptr;
    }

private:
    runtime_catalog_session* catalog_{};
};
} // namespace arc::project
