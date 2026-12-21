#pragma once

#include <arc/framework/application.h>
#include <arc/framework/capabilities.h>
#include <arc/framework/module.h>
#include <arc/framework/runtime_world.h>
#include <arc/framework/service.h>
#include <arc/input/input.h>
#include <arc/jobs/jobs.h>

#include <chrono>
#include <functional>
#include <vector>

namespace arc::framework
{

/** Identifies a UI routing scope; owners can remove only their own registration. */
struct input_interceptor_token
{
    std::uint64_t value{};
    [[nodiscard]] bool valid() const noexcept
    {
        return value != 0;
    }
};

struct surface_extent
{
    std::uint32_t width{}, height{};
};

/**
 * @brief Platform-neutral application runtime.
 *
 * The runtime owns lifecycle ordering, frame timing, config normalization, and
 * event dispatch. Platform entry code owns windows and operating-system loops.
 */
class runtime
{
public:
    explicit runtime(application& app);
    runtime(application& app, application_config config);
    ~runtime();

    /**
     * @brief Normalize user-provided configuration into usable defaults.
     */
    [[nodiscard]] static application_config normalize_config(application_config config);

    /**
     * @brief Start the application lifecycle if it has not already started.
     */
    void start();

    /**
     * @brief Advance one frame and call `application::on_update`.
     */
    frame_time tick();

    /**
     * @brief Advance one outer frame by an explicit wall-clock delta.
     *
     * This is the deterministic entry point used by headless hosts and tests.
     */
    frame_time advance(double wall_delta_seconds);

    /** Optional host hook after fixed-tick simulation, before presentation extraction.
     * Invoked on the runtime frame thread, with worlds no longer executing.
     * Intended for controlled host integration; no hook runs by default.
     */
    void set_before_presentation_hook(std::function<void()> hook);

    /**
     * @brief Dispatch a platform-neutral event to the application.
     */
    void dispatch(const event& value);

    /** Push a UI routing scope. Only the most recently pushed live interceptor runs;
     * removing it restores the previous scope. Removing an older scope leaves the top
     * unchanged, supporting scene activation rollback and old-world cleanup.
     * Return true from the callback to consume an input event before module/application
     * callbacks and simulation snapshots. Lifecycle events are observed but cannot be
     * consumed. Press ownership persists through repeats/releases, even across scope changes.
     * Call on the runtime thread outside dispatch/scheduled work; mutation from inside
     * the interceptor fails. The callback must not reenter dispatch, advance or shutdown.
     * Physical input()/input_player frame polling is independent; fixed gameplay uses
     * the routed system_context::input() stream. UI can continue routing while paused. */
    [[nodiscard]] input_interceptor_token push_input_interceptor(std::function<bool(const event&)> interceptor);
    [[nodiscard]] bool remove_input_interceptor(input_interceptor_token token) noexcept;

    /**
     * @brief Request that the runtime stop after the current platform loop iteration.
     */
    void request_stop() noexcept;

    /**
     * @brief Shut down the application lifecycle if it is active.
     */
    void shutdown();

    /**
     * @brief Return whether the runtime should continue ticking.
     */
    [[nodiscard]] bool running() const noexcept;

    /**
     * @brief Return whether the lifecycle has been started.
     */
    [[nodiscard]] bool started() const noexcept;

    /**
     * @brief Return normalized application configuration.
     */
    [[nodiscard]] const application_config& config() const noexcept;

    /** Latest host-reported physical client extent, initially the configured
     * size. Zero dimensions indicate an unavailable/minimized surface. New
     * scene/UI scopes can query it without waiting for another resize event. */
    [[nodiscard]] surface_extent surface_size() const noexcept
    {
        return surface_size_;
    }

    /** @brief Replace the immutable capability snapshot supplied by the platform host. */
    void set_platform_capabilities(platform_capabilities capabilities) noexcept;

    /** @brief Return the capability snapshot supplied by the active platform host. */
    [[nodiscard]] const platform_capabilities& platform() const noexcept;

    /**
     * @brief Return the runtime-owned physical input and player mapping system.
     */
    [[nodiscard]] input::input_system& input() noexcept
    {
        return input_;
    }

    /**
     * @brief Return the runtime-owned physical input and player mapping system.
     */
    [[nodiscard]] const input::input_system& input() const noexcept
    {
        return input_;
    }

    /**
     * @brief Return the shared runtime job system.
     */
    [[nodiscard]] jobs::job_system& jobs() noexcept;

    /**
     * @brief Return the runtime-owned memory service.
     */
    [[nodiscard]] memory::memory_system& memory() noexcept;

    /**
     * @brief Return transient CPU arenas with frame and tick lifetimes.
     */
    [[nodiscard]] memory::frame_arena& frame_memory() noexcept;
    [[nodiscard]] memory::tick_arena& tick_memory() noexcept;

    /**
     * @brief Return the shared runtime module manager.
     */
    [[nodiscard]] module_manager& modules() noexcept;
    [[nodiscard]] runtime_service_registry& services() noexcept;
    [[nodiscard]] runtime_world_manager& worlds() noexcept;
    [[nodiscard]] const runtime_world_manager& worlds() const noexcept;

    void pause() noexcept;
    void resume() noexcept;
    [[nodiscard]] bool paused() const noexcept;
    bool step(std::uint32_t ticks = 1) noexcept;
    bool set_time_scale(double value) noexcept;
    [[nodiscard]] double time_scale() const noexcept;
    [[nodiscard]] simulation_tick current_tick() const noexcept;
    [[nodiscard]] std::uint64_t discarded_ticks() const noexcept;

    [[nodiscard]] world_snapshot_result capture_snapshot(runtime_world_id world, std::string label = {});
    [[nodiscard]] world_snapshot_result restore_snapshot(world_snapshot_id snapshot);

private:
    using clock = std::chrono::steady_clock;
    bool route_button(const simulation_input_command& command, bool& consumed);

    application* app_{};
    application_config config_{};
    surface_extent surface_size_{};
    platform_capabilities platform_capabilities_{};
    input::input_system input_{};
    memory::memory_system memory_{};
    memory::system_memory_resource frame_memory_resource_{memory_, memory::memory_domain::frame,
                                                          memory::make_memory_tag("runtime.frame")};
    memory::system_memory_resource tick_memory_resource_{memory_, memory::memory_domain::tick,
                                                         memory::make_memory_tag("runtime.tick")};
    memory::frame_arena frame_arena_{256u * 1024u, &frame_memory_resource_};
    memory::tick_arena tick_arena_{128u * 1024u, &tick_memory_resource_};
    jobs::job_system jobs_{};
    runtime_service_registry services_;
    runtime_world_manager worlds_{memory_};
    module_context module_context_;
    module_manager modules_;
    bool modules_registered_{};
    bool services_registered_{};
    bool worlds_registered_{};
    bool started_{};
    bool running_{};
    bool paused_{};
    std::uint32_t pending_steps_{};
    double accumulator_seconds_{};
    double explicit_total_seconds_{};
    std::uint64_t discarded_ticks_{};
    simulation_tick current_tick_{};
    clock::time_point start_time_{};
    clock::time_point last_frame_time_{};
    frame_time current_time_{};
    std::function<void()> before_presentation_hook_{};
    std::vector<simulation_input_command> pending_input_;
    std::vector<simulation_input_command> sampled_input_;
    std::vector<simulation_input_command> frame_input_;
    std::uint64_t input_revision_{};
    struct input_press_owner
    {
        simulation_input_kind kind{};
        std::int32_t code{};
        bool consumed{};
    };
    std::vector<input_press_owner> input_press_owners_;
    struct input_interceptor_scope
    {
        input_interceptor_token token{};
        std::function<bool(const event&)> callback;
    };
    std::vector<input_interceptor_scope> input_interceptors_;
    std::uint64_t next_input_interceptor_token_{1};
    bool dispatching_input_{};
    bool input_focused_{true};
    bool cancel_sampled_input_{};
    bool cancel_sampled_pointer_input_{};
};

} // namespace arc::framework
