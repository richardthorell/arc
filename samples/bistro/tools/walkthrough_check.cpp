#include "Walkthrough.h"
#include <arc/project/runtime_physics_service.h>
#include <arc/scene/ui_canvas.h>
#include <arc/jobs/jobs.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
using namespace arc;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
struct services final : ecs::runtime_service_provider
{
    project::runtime_physics_service physics;
    void* find_service(ecs::runtime_service_id id) noexcept override
    {
        return id == scene::physics_transform_authority_service::service_id ? &physics : nullptr;
    }
    const void* find_service(ecs::runtime_service_id id) const noexcept override
    {
        return id == scene::physics_transform_authority_service::service_id ? &physics : nullptr;
    }
};

math::vector3f exercise(unsigned fps)
{
    memory::memory_system memory;
    memory::tick_arena tick_memory;
    memory::frame_arena frame_memory;
    jobs::job_system jobs(jobs::job_system::single_threaded_config());
    services provider;
    framework::runtime_world world(memory, {1}, {.install_placeholder_systems = false});
    auto& entities = world.entities();
    const auto floor = entities.create();
    entities.emplace<scene::transform_component>(floor).position = {0, -0.5f, 0};
    entities.emplace<scene::static_collider_component>(floor).shape.guid = {1, 2};
    const auto player = entities.create();
    entities.emplace<scene::transform_component>(player).position = {-12, 0.7f, 6};
    entities.emplace<scene::name_component>(player).value = "Bistro Player";
    entities.emplace<scene::character_controller_component>(player);
    const auto camera = entities.create();
    entities.emplace<scene::transform_component>(camera);
    entities.emplace<scene::camera_component>(camera);
    entities.emplace<scene::name_component>(camera).value = "Bistro Camera";
    require(
        static_cast<bool>(provider.physics.attach(world,
                                                  [](assets::asset_guid) {
                                                      return physics::world_result<physics::collision_asset>::success(
                                                          {physics::box_shape{{100, 0.5f, 100}}});
                                                  })),
        "Cannot attach physics");
    require(Bistro::install_walkthrough(world), "Cannot install actual Bistro gameplay systems");
    const framework::runtime_entity owner{world.id(), player};
    world.start();
    std::uint64_t fixed{}, presented{};
    const auto step = [&](std::span<const ecs::simulation_input_command> commands = {})
    {
        framework::simulation_tick tick{{++fixed}};
        ecs::simulation_input_snapshot input{.commands = commands};
        require(world.run_fixed(jobs, tick, &provider, &input, tick_memory, frame_memory, 0).succeeded(),
                "Scheduled gameplay fixed step failed");
        tick_memory.reset();
        while (presented < fixed * fps / 60)
        {
            require(
                world.run_presentation(jobs, tick, 1.0f / fps, 0.5f, &provider, nullptr, tick_memory, frame_memory, 0)
                    .succeeded(),
                "Camera/HUD presentation failed");
            frame_memory.reset();
            ++presented;
        }
    };
    const auto key = [&](int code, bool down)
    {
        const std::array commands{ecs::simulation_input_command{.kind = ecs::simulation_input_kind::key,
                                                                .action = down ? ecs::simulation_input_action::pressed
                                                                               : ecs::simulation_input_action::released,
                                                                .code = code}};
        step(commands);
    };
    const auto position = [&] { return provider.physics.character(owner)->position; };
    for (unsigned i = 0; i < 60; ++i)
        step();
    require(provider.physics.character(owner)->grounded, "Player failed to ground");
    require(entities.has<scene::ui_canvas_component>(camera), "Deferred HUD attachment failed");
    const auto initial = position();
    key('W', true);
    for (unsigned i = 1; i < 60; ++i)
        step();
    const auto traveled = position() - initial;
    require(math::length(traveled) > 2.6f && math::length(traveled) < 3.1f, "Walking speed is incorrect");
    const std::array lost{ecs::simulation_input_command{.kind = ecs::simulation_input_kind::focus, .value = 0}};
    step(lost);
    const auto stopped = position();
    for (unsigned i = 0; i < 30; ++i)
        step();
    require(math::length(position() - stopped) < 0.001f, "Focus loss did not stop movement");
    const std::array gained{ecs::simulation_input_command{.kind = ecs::simulation_input_kind::focus, .value = 1}};
    step(gained);
    for (unsigned i = 0; i < 30; ++i)
        step();
    require(math::length(position() - stopped) < 0.001f, "Held input survived focus loss");
    key(27, true);
    key(27, false);
    key('W', true);
    for (unsigned i = 0; i < 20; ++i)
        step();
    require(math::length(position() - stopped) < 0.001f, "Pause key did not suspend movement");
    key(27, true);
    key(27, false);
    for (unsigned i = 0; i < 20; ++i)
        step();
    require(math::length(position() - stopped) < 0.001f, "Unpause retained held movement");
    key(0x1010, true); // Editor Shift uses its normalized host code.
    key('W', true);
    for (unsigned i = 1; i < 60; ++i)
        step();
    require(math::length(position() - stopped) > 4.8f, "Editor Shift did not enable sprint");
    key('W', false);
    key(0x1010, false);
    key(32, true);
    for (unsigned i = 0; i < 8; ++i)
        step();
    require(position()[1] > stopped[1] + 0.2f, "Jump input did not lift the capsule");
    key(32, false);
    step(lost);
    const std::array reset_tap{
        ecs::simulation_input_command{.kind = ecs::simulation_input_kind::focus, .value = 1},
        ecs::simulation_input_command{
            .kind = ecs::simulation_input_kind::key, .action = ecs::simulation_input_action::pressed, .code = 'R'},
        ecs::simulation_input_command{
            .kind = ecs::simulation_input_kind::key, .action = ecs::simulation_input_action::released, .code = 'R'}};
    step(reset_tap);
    for (unsigned i = 0; i < 60; ++i)
        step();
    require(std::abs(position()[0] + 12) < 0.001f && std::abs(position()[2] - 6) < 0.001f,
            "A reset tap in the focus-regain step did not restore the authored spawn");
    key(114, true); // F3: free flight.
    key(114, false);
    key('W', true);
    for (unsigned i = 0; i < 20; ++i)
        step();
    require(std::abs(position()[0] + 12) < 0.001f, "Free flight moved the suspended capsule");
    key('W', false);
    key(114, true);
    key(114, false);
    require(position()[0] > -11.5f, "Returning from flight did not teleport to the valid camera position");
    world.pause();
    world.resume();
    step();
    world.stop();
    require(provider.physics.world_count() == 0, "Stop retained a physics world");
    return traveled;
}
} // namespace

int main()
{
    try
    {
        const auto baseline = exercise(30);
        for (const unsigned fps : {60u, 120u, 30u})
            require(arc::math::length(exercise(fps) - baseline) < 0.001f, "Presentation rate changed movement");
        std::cout << "Bistro scheduled movement, HUD, focus, jump, reset, flight and cleanup passed at 30/60/120 Hz\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
