#include "BistroData.h"
#include "Walkthrough.h"

#include <arc/jobs/jobs.h>
#include <arc/project/runtime_benchmark_service.h>
#include <arc/project/runtime_physics_service.h>
#include <arc/scene/ui_canvas.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace
{
using namespace arc;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}

physics::collision_asset load(const char* path)
{
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    require(static_cast<bool>(file), "Cannot open authored collision");
    const std::string text{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    const auto cooked = physics::cook_collision_asset(text);
    if (!cooked) throw std::runtime_error(cooked.error());
    auto decoded = physics::decode_collision_asset(cooked.value());
    if (!decoded) throw std::runtime_error(decoded.error());
    return std::move(decoded.value());
}

struct services final : ecs::runtime_service_provider
{
    project::runtime_physics_service physics;
    project::runtime_benchmark_service benchmark{{.bookmark = "walk-route"}};
    void* find_service(ecs::runtime_service_id id) noexcept override
    {
        if (id == scene::physics_transform_authority_service::service_id) return &physics;
        if (id == project::runtime_benchmark_service_id) return &benchmark;
        return nullptr;
    }
    const void* find_service(ecs::runtime_service_id id) const noexcept override
    {
        return const_cast<services*>(this)->find_service(id);
    }
};

void exercise(const std::array<physics::collision_asset, 2>& collision, unsigned fps)
{
    memory::memory_system memory;
    memory::tick_arena tick_memory;
    memory::frame_arena frame_memory;
    jobs::job_system jobs(jobs::job_system::single_threaded_config());
    services provider;
    framework::runtime_world world(memory, {1}, {.install_placeholder_systems = false});
    auto& entities = world.entities();
    const std::array<assets::asset_guid, 2> ids{{{1, 1}, {1, 2}}};
    for (const auto id : ids)
    {
        const auto entity = entities.create();
        entities.emplace<scene::transform_component>(entity);
        entities.emplace<scene::static_collider_component>(entity).shape.guid = id;
    }
    const auto player = entities.create();
    entities.emplace<scene::transform_component>(player).position = Bistro::data::spawn;
    entities.emplace<scene::name_component>(player).value = "Bistro Player";
    auto& controller = entities.emplace<scene::character_controller_component>(player);
    controller.height = Bistro::data::height;
    controller.radius = Bistro::data::radius;
    controller.max_slope_degrees = Bistro::data::slopeLimitDegrees;
    controller.step_height = Bistro::data::stepHeight;
    controller.jump_speed = Bistro::data::jumpSpeed;
    const auto camera = entities.create();
    entities.emplace<scene::transform_component>(camera);
    entities.emplace<scene::camera_component>(camera);
    entities.emplace<scene::name_component>(camera).value = "Bistro Camera";
    const auto attached = provider.physics.attach(
        world, [&](assets::asset_guid id)
        { return physics::world_result<physics::collision_asset>::success(collision[id == ids[0] ? 0 : 1]); });
    if (!attached) throw std::runtime_error(attached.error());
    require(Bistro::install_walkthrough(world), "Cannot install Bistro gameplay");
    world.start();
    // Desktop presentation may happen before the first fixed simulation tick.
    require(world.run_presentation(jobs, {{0}}, 1.0f / fps, 0.0f, &provider, nullptr, tick_memory, frame_memory, 0)
                .succeeded(),
            "Initial walking presentation failed");
    require(provider.benchmark.view_selected, "Initial presentation did not accept the walking camera");
    frame_memory.reset();
    std::uint64_t presented{};
    for (std::uint64_t step = 1; step <= 60 * 300; ++step)
    {
        provider.benchmark.elapsed_seconds = step <= 60 ? 0.0 : static_cast<double>(step - 60) / 60.0;
        const framework::simulation_tick tick{{step}};
        const auto result = world.run_fixed(jobs, tick, &provider, nullptr, tick_memory, frame_memory, 0);
        if (!result.succeeded()) throw std::runtime_error(std::string(world.fault_message()));
        tick_memory.reset();
        while (presented < step * fps / 60)
        {
            require(
                world.run_presentation(jobs, tick, 1.0f / fps, 0.5f, &provider, nullptr, tick_memory, frame_memory, 0)
                    .succeeded(),
                "Walking camera presentation failed");
            frame_memory.reset();
            ++presented;
        }
        if (provider.benchmark.project_metrics["traversalLaps"] >= 3) break;
    }
    const auto& metrics = provider.benchmark.project_metrics;
    require(metrics.at("traversalLaps") >= 3, "Walking benchmark did not complete three laps");
    require(provider.benchmark.view_selected, "Walking benchmark did not present its player camera");
    std::cout << "Bistro gameplay route: " << fps << " Hz, " << metrics.at("waypointsReached") << " waypoints, "
              << metrics.at("traversalLaps") << " laps\n";
    world.stop();
    require(provider.physics.world_count() == 0, "Walking benchmark retained its physics world");
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc != 3)
            throw std::runtime_error("Usage: BistroWalkingBenchmarkCheck exterior.arccollision interior.arccollision");
        const std::array collision{load(argv[1]), load(argv[2])};
        for (const unsigned fps : {30u, 60u, 120u})
            exercise(collision, fps);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
