#pragma once

#include <arc/assets/remote_content_discovery.h>
#include <arc/assets/remote_content_generation.h>
#include <arc/project/runtime_material_iteration.h>

#include <chrono>
#include <functional>

namespace arc::project
{
/** Owned by the paired Development session, destroyed before its CAS/catalog. */
class runtime_content_iteration
{
public:
    runtime_content_iteration(jobs::job_system& jobs, io::async_file_service& files, assets::derived_data_cache& cache,
                              assets::cooked_asset_catalog& catalog, std::string origin,
                              http::content_http_limits limits, assets::remote_content_expectations expected,
                              assets::remote_content_release initial, assets::cook_manifest manifest,
                              std::string provider, assets::remote_release_fetch_executor discovery_executor = {},
                              assets::remote_generation_fetch_executor transfer_executor = {});
    ~runtime_content_iteration();
    void tick(const std::function<project_status()>& apply);
    [[nodiscard]] const runtime_material_iteration_status& status() const noexcept
    {
        return status_;
    }

private:
    struct candidate_result
    {
        std::shared_ptr<assets::remote_content_artifact_provider> provider;
        std::string error;
        bool retryable{};
    };
    void reject(std::string message);
    jobs::job_system& jobs_;
    io::async_file_service& files_;
    assets::derived_data_cache& cache_;
    assets::cooked_asset_catalog& catalog_;
    std::string origin_;
    http::content_http_limits limits_;
    assets::remote_content_expectations expected_;
    assets::remote_release_fetch_executor discovery_executor_;
    assets::remote_generation_fetch_executor transfer_executor_;
    assets::remote_content_release active_;
    assets::cook_manifest manifest_;
    std::string provider_;
    std::string previous_provider_;
    std::optional<assets::remote_content_release> candidate_;
    jobs::cancellation_source cancellation_;
    jobs::job_future<assets::remote_release_discovery_result> discovery_;
    jobs::job_future<candidate_result> preparation_;
    std::chrono::steady_clock::time_point next_poll_{};
    std::int32_t priority_{101};
    runtime_material_iteration_status status_;
};
} // namespace arc::project
