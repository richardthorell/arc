#include "runtime_content_iteration.h"

#include <arc/assets/remote_content_retention.h>

namespace arc::project
{
runtime_content_iteration::runtime_content_iteration(
    jobs::job_system& jobs, io::async_file_service& files, assets::derived_data_cache& cache,
    assets::cooked_asset_catalog& catalog, std::string origin, http::content_http_limits limits,
    assets::remote_content_expectations expected, assets::remote_content_release initial,
    assets::cook_manifest manifest, std::string provider, assets::remote_release_fetch_executor discovery_executor,
    assets::remote_generation_fetch_executor transfer_executor)
    : jobs_(jobs), files_(files), cache_(cache), catalog_(catalog), origin_(std::move(origin)),
      limits_(std::move(limits)), expected_(std::move(expected)), discovery_executor_(std::move(discovery_executor)),
      transfer_executor_(std::move(transfer_executor)), active_(std::move(initial)), manifest_(std::move(manifest)),
      provider_(std::move(provider))
{
    status_.active_generation = status_.attempted_generation = active_.generation;
}

runtime_content_iteration::~runtime_content_iteration()
{
    cancellation_.request_cancel();
    if (discovery_.valid()) discovery_.handle().wait();
    if (preparation_.valid()) preparation_.handle().wait();
}

void runtime_content_iteration::reject(std::string message)
{
    ++status_.rejected_generations;
    status_.message = std::move(message);
    status_.acquiring = false;
    candidate_.reset();
}

void runtime_content_iteration::tick(const std::function<project_status()>& apply)
{
    if (preparation_.valid())
    {
        if (!preparation_.ready()) return;
        auto result = preparation_.handle().wait_result().succeeded()
                          ? preparation_.get()
                          : candidate_result{.error = "Content acquisition job failed", .retryable = true};
        preparation_ = {};
        if (!result.provider)
        {
            if (result.retryable)
            {
                // An interrupted transfer must not blacklist an otherwise valid
                // saved generation. Retry after a bounded delay when connectivity returns.
                status_.message = std::move(result.error);
                status_.acquiring = false;
                status_.attempted_generation = active_.generation;
                candidate_.reset();
                next_poll_ = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            }
            else
                reject(std::move(result.error));
            return;
        }
        auto compatible = validate_material_iteration(manifest_, result.provider->manifest());
        if (!compatible)
        {
            reject(compatible.error().message);
            return;
        }
        if (priority_ >= 1000000)
        {
            reject("Content generation limit reached; restart Play");
            return;
        }

        // No world callback runs inside this host-frame transaction. Decode and
        // validate every replacement before the presenter queues any GPU upload.
        std::string mounted;
        auto accepted = catalog_.mount_remote_provider(result.provider, priority_++, &mounted);
        if (!accepted)
        {
            reject(accepted.error().message);
            return;
        }
        auto applied = project_status::success();
        try
        {
            applied = apply();
        }
        catch (const std::exception& error)
        {
            applied = project_status::failure({.code = project_error_code::process_failed, .message = error.what()});
        }
        catch (...)
        {
            applied = project_status::failure(
                {.code = project_error_code::process_failed, .message = "Material presenter failed"});
        }
        if (!applied)
        {
            static_cast<void>(catalog_.unmount_provider(mounted));
            reject(applied.error().message);
            return;
        }
        if (!previous_provider_.empty()) static_cast<void>(catalog_.unmount_provider(previous_provider_));
        previous_provider_ = std::move(provider_);
        provider_ = std::move(mounted);
        manifest_ = result.provider->manifest();
        // Cache retention is housekeeping after a successful in-memory commit;
        // failure cannot invalidate the currently mounted verified resources.
        const auto retained = assets::retain_remote_content_generations(cache_, *candidate_, active_);
        active_ = std::move(*candidate_);
        candidate_.reset();
        status_.active_generation = active_.generation;
        status_.acquiring = false;
        status_.message =
            retained.succeeded() ? "Saved material parameters applied" : "Material applied; cache retention failed";
        return;
    }
    if (discovery_.valid())
    {
        if (!discovery_.ready()) return;
        auto found = discovery_.handle().wait_result().succeeded()
                         ? discovery_.get()
                         : assets::remote_release_discovery_result{.error = "Content lookup failed"};
        discovery_ = {};
        if (!found.succeeded())
        {
            status_.message = "Content server unavailable; retaining active materials";
            return;
        }
        if (found.release->generation <= status_.attempted_generation) return;
        candidate_ = std::move(*found.release);
        status_.attempted_generation = candidate_->generation;
        status_.acquiring = true;
        const auto candidate = *candidate_;
        preparation_ = jobs_.submit_future(
            {.name = "project.material_iteration.prepare"},
            [this, candidate]() -> candidate_result
            {
                auto acquired = assets::acquire_remote_generation(jobs_, files_, cache_, candidate,
                                                                  {.origin = origin_, .http = limits_},
                                                                  cancellation_.token(), transfer_executor_);
                if (!acquired.handle().wait_result().succeeded())
                    return {.error = "Content transfer job failed; retaining active materials", .retryable = true};
                const auto transferred = acquired.get();
                if (!transferred.succeeded())
                {
                    using code = http::content_http_error_code;
                    const auto error = transferred.transport_error;
                    const bool retryable = error == code::timeout || error == code::network_failure ||
                                           error == code::transport_unavailable || error == code::rate_limited ||
                                           transferred.cache_error == assets::remote_object_cache_error::cache_failure;
                    return {.error = "Content transfer failed; retaining active materials", .retryable = retryable};
                }
                if (cancellation_.stop_requested()) return {.error = "Content iteration stopped"};
                auto provider = assets::remote_content_artifact_provider::create(candidate, cache_, files_);
                if (!provider) return {.error = provider.error().message};
                return {.provider = std::move(provider).value()};
            });
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now < next_poll_) return;
    next_poll_ = now + std::chrono::seconds(1);
    // Accept the current release in discovery and compare generations locally;
    // an unchanged descriptor is ordinary idle state, not a failed update.
    discovery_ =
        assets::discover_remote_release(jobs_, origin_, expected_, limits_, cancellation_.token(), discovery_executor_);
}
} // namespace arc::project
