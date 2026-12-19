#pragma once

#include <arc/assets/assets.h>
#include <arc/framework/runtime_world.h>
#include <arc/project/project.h>

#include <mutex>
#include <optional>

namespace arc::project
{

inline constexpr auto runtime_scene_control_id = framework::make_runtime_service_id("arc.project.scene_control");

struct [[nodiscard]] scene_transition_result
{
    std::uint64_t request{};
    framework::runtime_world_id previous_world{};
    framework::runtime_world_id world{};
    std::optional<project_error> error;
};

/** Packaged gameplay requests one transition at a time. The session consumes it
 * at the next host frame boundary, including while simulation is paused.
 * Methods are thread-safe for fixed-step systems. A zero request ID means busy
 * or invalid arguments; failed content loads are reported without stopping play. */
class runtime_scene_control final : public framework::runtime_service
{
public:
    [[nodiscard]] framework::runtime_service_id id() const noexcept override
    {
        return runtime_scene_control_id;
    }
    [[nodiscard]] std::string_view name() const noexcept override
    {
        return "Runtime Scene Control";
    }
    [[nodiscard]] std::uint64_t load(framework::runtime_world_id world, assets::asset_guid scene);
    [[nodiscard]] std::uint64_t restart(framework::runtime_world_id world);
    [[nodiscard]] std::optional<scene_transition_result> last_result() const;

private:
    friend class packaged_runtime_session;
    struct request
    {
        std::uint64_t id{};
        framework::runtime_world_id world{};
        std::optional<assets::asset_guid> scene;
    };
    std::uint64_t enqueue(framework::runtime_world_id world, std::optional<assets::asset_guid> scene);
    std::optional<request> take();
    void complete(scene_transition_result result);

    mutable std::mutex mutex_;
    std::optional<request> pending_;
    std::optional<scene_transition_result> result_;
    std::uint64_t next_request_{1};
    bool executing_{};
};

} // namespace arc::project
