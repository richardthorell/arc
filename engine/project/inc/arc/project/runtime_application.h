#pragma once

/** @file
 * @brief Packaged game/server registrations and explicit startup-world assembly.
 */

#include <arc/framework/runtime.h>
#include <arc/project/runtime_catalog.h>
#include <arc/scene/runtime_scene.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace arc::project
{
class runtime_physics_service;

/** A verified, bounded cooked scene payload, held until world registration. */
struct packaged_scene_payload
{
    assets::asset_guid guid{};
    std::string artifact_name;
    io::file_buffer bytes;
    scene::cooked_scene_mesh_bindings render_bindings;
    framework::runtime_world_id world{};
};

/**
 * Shared runtime hooks supplied by the game/module integration layer.
 * These are in-process callbacks, not an editor workspace or a native loader.
 * D1.6/D1.7 hosts supply the module implementation and game-specific scene
 * materializer; there is no fallback to an empty or placeholder client world.
 */
struct packaged_game_registrations
{
    std::function<void(framework::runtime_service_registry&)> services;
    std::function<void(framework::module_registry&)> modules;
    /** Required when startup scenes are present; must populate the provided world or report failure. */
    std::function<project_status(framework::runtime_world&, const packaged_scene_payload&,
                                 scene::cooked_scene_mesh_bindings&)>
        materialize_scene;
    /** Optional server world assembly for dedicated servers with no startup scene. */
    std::function<project_status(framework::runtime_world&)> initialize_headless_world;
    /** Called once after the scene's systems start, before its first frame.
     * Install systems in materialize_scene. Register input/subscription cleanup
     * with world.on_stop and background jobs with world.track_job. */
    std::function<project_status(framework::runtime&, framework::runtime_world&)> activate_scene;
};

/** Keeps a structured project_error across framework::runtime::start's exception boundary. */
class packaged_runtime_startup_error final : public std::runtime_error
{
public:
    explicit packaged_runtime_startup_error(project_error error);
    [[nodiscard]] const project_error& detail() const noexcept;

private:
    project_error error_;
};

struct packaged_application_request
{
    const runtime_boot_context& boot;
    runtime_catalog_session& catalog;
    packaged_game_registrations registrations;
    framework::application_config config;
    /** Trusted Development-only active authoring scene. D0 startup scenes
     * remain immutable; this only selects the verified C9 remote root. */
    std::optional<assets::asset_guid> startup_scene_override;
};

class packaged_runtime_application final : public framework::application
{
public:
    ~packaged_runtime_application() override;

    packaged_runtime_application(const packaged_runtime_application&) = delete;
    packaged_runtime_application& operator=(const packaged_runtime_application&) = delete;

    [[nodiscard]] framework::application_config configure() const override;
    void register_services(framework::runtime_service_registry& services) override;
    void register_modules(framework::module_registry& modules) override;
    void register_worlds(framework::runtime_world_manager& worlds) override;

    [[nodiscard]] const std::vector<packaged_scene_payload>& scenes() const noexcept;
    [[nodiscard]] runtime_launch_role role() const noexcept;

private:
    friend class packaged_runtime_session;
    friend core::result<std::unique_ptr<packaged_runtime_application>, project_error>
    prepare_packaged_application(packaged_application_request request);

    packaged_runtime_application(runtime_launch_role role, framework::application_config config,
                                 packaged_game_registrations registrations, std::vector<packaged_scene_payload> scenes,
                                 runtime_catalog_session& catalog, std::optional<runtime_benchmark_options> benchmark);

    runtime_launch_role role_{runtime_launch_role::client};
    framework::application_config config_;
    packaged_game_registrations registrations_;
    std::vector<packaged_scene_payload> scenes_;
    runtime_catalog_session* catalog_{};
    runtime_physics_service* physics_{};
    std::optional<runtime_benchmark_options> benchmark_;
};

using packaged_application_result = core::result<std::unique_ptr<packaged_runtime_application>, project_error>;

/**
 * Before starting framework::runtime, verify every selected startup artifact
 * is readable and SHA-256 matches the cooked database metadata. This prevents
 * partial world creation on missing/corrupt startup content.
 *
 * Creates an application whose register_worlds supplies an explicit world for
 * every ordered startup scene, or one explicit headless server world. A scene
 * materializer failure prevents the framework's implicit default world.
 * Caller owns the app and keeps the catalog session alive until shutdown.
 */
[[nodiscard]] packaged_application_result prepare_packaged_application(packaged_application_request request);

/** Read a bounded scene from the mounted catalog and verify its content hash. */
[[nodiscard]] core::result<packaged_scene_payload, project_error> read_packaged_scene(runtime_catalog_session& catalog,
                                                                                      assets::asset_guid guid);

} // namespace arc::project
