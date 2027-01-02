#include <arc/project/runtime_physics_service.h>
#include <arc/scene/hierarchy.h>
#include <arc/jobs/jobs.h>
#include <chrono>
#include <future>

#include <catch2/catch_test_macros.hpp>

namespace
{
using namespace arc;
constexpr assets::asset_guid floor_asset{1, 2};
ecs::entity add_floor(framework::runtime_world& world, float x = 0)
{
    auto entity = world.entities().create();
    world.entities().emplace<scene::transform_component>(entity).position = {x, -0.5f, 0};
    world.entities().emplace<scene::static_collider_component>(entity).shape.guid = floor_asset;
    return entity;
}
ecs::entity add_character(framework::runtime_world& world)
{
    auto entity = world.entities().create();
    world.entities().emplace<scene::transform_component>(entity).position = {0, 0.1f, 0};
    world.entities().emplace<scene::character_controller_component>(entity);
    return entity;
}
physics::world_result<physics::collision_asset> load_floor(assets::asset_guid guid)
{
    if (guid != floor_asset) return physics::world_result<physics::collision_asset>::failure("Missing fixture");
    return physics::world_result<physics::collision_asset>::success({physics::box_shape{{20, 0.5f, 20}}});
}
} // namespace

TEST_CASE("Physics fixed ticks complete when the runtime advances on a render thread", "[physics]")
{
    using namespace arc;
    memory::memory_system memory;
    memory::tick_arena tick_memory;
    memory::frame_arena frame_memory;
    jobs::job_system jobs({.worker_count = 1, .io_worker_count = 0, .enable_render_thread = true});
    jobs.register_main_thread();
    framework::runtime_world world(memory, {4}, {.install_placeholder_systems = false});
    add_floor(world);
    const auto character = add_character(world);
    project::runtime_physics_service service;
    REQUIRE(service.attach(world, load_floor));
    REQUIRE(service.input({world.id(), character}, {{3, 0, 0}}));
    world.start();
    std::promise<bool> completion;
    auto completed = completion.get_future();
    const auto frame =
        jobs.submit({.affinity = jobs::job_affinity::render_thread},
                    [&] {
                        completion.set_value(
                            world.run_fixed(jobs, {{1}}, nullptr, nullptr, tick_memory, frame_memory, 0).succeeded());
                    });
    const bool independent = completed.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    // Recover the old main-thread affinity failure so a regression fails an
    // assertion instead of leaving the suite's render worker stranded.
    if (!independent) jobs.pump_main_thread();
    frame.wait();
    CHECK(independent);
    REQUIRE(completed.get());
    CHECK(service.character({world.id(), character})->position[0] > 0);
    world.stop();
    CHECK(service.world_count() == 0);
}

TEST_CASE("Physics runs once between movement and presentation in the runtime scheduler", "[physics]")
{
    using namespace arc;
    memory::memory_system memory;
    memory::tick_arena tick_memory;
    memory::frame_arena frame_memory;
    jobs::job_system jobs(jobs::job_system::single_threaded_config());
    framework::runtime_world world(memory, {4}, {.install_placeholder_systems = false});
    add_floor(world);
    const auto character = add_character(world);
    project::runtime_physics_service service;
    REQUIRE(service.attach(world, load_floor));
    bool accepted = true;
    float observed{};
    REQUIRE(world.systems().add(
        {.name = "fixture.movement", .phase = ecs::system_phase::movement, .execute = [&](ecs::system_context&) {
             accepted = accepted && service.input({world.id(), character}, {{3, 0, 0}});
         }}));
    REQUIRE(world.systems().add({.name = "fixture.presentation",
                                 .phase = ecs::system_phase::presentation_extraction,
                                 .components = {ecs::reads<scene::transform_component>()},
                                 .execute = [&](ecs::system_context&) {
                                     observed = world.entities().get<scene::transform_component>(character).position[0];
                                 }}));
    world.start();
    framework::simulation_tick tick;
    for (unsigned index = 1; index <= 60; ++index)
    {
        tick.id = {index};
        REQUIRE(world.run_fixed(jobs, tick, nullptr, nullptr, tick_memory, frame_memory, 0).succeeded());
        tick_memory.reset();
    }
    CHECK(accepted);
    const auto position = service.character({world.id(), character})->position[0];
    CHECK(position > 2.99f);
    CHECK(position < 3.01f);
    for (unsigned frame = 0; frame < 120; ++frame)
        REQUIRE(world.run_presentation(jobs, tick, 1.0f / 120, 0.5f, nullptr, nullptr, tick_memory, frame_memory, 0)
                    .succeeded());
    CHECK(observed == position);
    CHECK(service.character({world.id(), character})->position[0] == position);
    world.stop();
    CHECK(service.world_count() == 0);
}

TEST_CASE("Physics runtime owns scene collision and invalidates transform leases at stop", "[physics]")
{
    using namespace arc;
    memory::memory_system memory;
    framework::runtime_world world(memory, {1}, {.install_placeholder_systems = false});
    const auto floor = add_floor(world);
    const auto character = add_character(world);
    project::runtime_physics_service service;
    REQUIRE(service.attach(world, load_floor));
    CHECK_FALSE(service.attach(world, load_floor));
    world.start();
    CHECK(service.owner(world.id(), floor) == scene::physics_transform_owner::static_body);
    REQUIRE(service.input({world.id(), character}, {{3, 0, 0}}));
    for (int i = 0; i < 60; ++i)
        REQUIRE(service.update(world.id(), 1.0 / 60.0));
    REQUIRE(service.character({world.id(), character}));
    CHECK(service.character({world.id(), character})->position[0] > 2.9f);
    CHECK(world.entities().get<scene::transform_component>(character).position[0] > 2.9f);
    auto local = world.entities().get<scene::transform_component>(character);
    auto hold = service.acquire(world.id(), character, local);
    REQUIRE(hold);
    CHECK(hold->valid());
    CHECK_FALSE(service.acquire(world.id(), character, local));
    CHECK_FALSE(service.input({world.id(), character}, {{6, 0, 0}}));
    local.position = {7, 1, 0};
    REQUIRE(hold->set_pose(local));
    REQUIRE(service.update(world.id(), 0.1));
    CHECK(service.character({world.id(), character})->position[0] == 7);
    CHECK(service.character({world.id(), character})->position[1] == 1);
    local.position = {7, -0.5f, 0};
    CHECK_FALSE(hold->set_pose(local));
    CHECK(service.character({world.id(), character})->position[1] == 1);
    world.stop();
    CHECK(service.world_count() == 0);
    CHECK_FALSE(hold->valid());
    CHECK_FALSE(hold->set_pose(local));
    CHECK_FALSE(service.character({world.id(), character}));
    hold.reset();
}

TEST_CASE("Physics scene initialization is atomic and shares decoded collision assets", "[physics]")
{
    using namespace arc;
    memory::memory_system memory;
    framework::runtime_world world(memory, {2}, {.install_placeholder_systems = false});
    add_floor(world);
    add_floor(world, 50);
    auto character = add_character(world);
    project::runtime_physics_service service;
    unsigned reads{};
    const auto loader = [&](assets::asset_guid guid)
    {
        ++reads;
        return load_floor(guid);
    };
    world.entities().get<scene::transform_component>(character).scale = {2, 1, 1};
    CHECK_FALSE(service.attach(world, loader));
    CHECK(service.world_count() == 0);
    CHECK(world.systems().size() == 0);
    world.entities().get<scene::transform_component>(character).scale = math::vector3f::one;
    reads = 0;
    REQUIRE(service.attach(world, loader));
    CHECK(reads == 1);
    REQUIRE(world.entities().destroy(character));
    REQUIRE(service.update(world.id(), 0));
    const auto replacement = add_character(world);
    CHECK(service.owner(world.id(), replacement) == scene::physics_transform_owner::unbound);
    CHECK_FALSE(service.input({world.id(), character}, {{1, 0, 0}}));
    world.stop();
    CHECK(service.world_count() == 0);
}

TEST_CASE("Physics character reset pause and parent transforms preserve world-space motion", "[physics]")
{
    using namespace arc;
    memory::memory_system memory;
    framework::runtime_world world(memory, {3}, {.install_placeholder_systems = false});
    add_floor(world);
    auto parent = world.entities().create();
    world.entities().emplace<scene::transform_component>(parent).position = {5, 0, 0};
    auto character = add_character(world);
    REQUIRE(scene::reparent(world.entities(), character, parent, {}, scene::reparent_transform_policy::preserve_local));
    project::runtime_physics_service service;
    REQUIRE(service.attach(world, load_floor));
    world.start();
    REQUIRE(service.teleport({world.id(), character}, {8, 1, 0}));
    CHECK(world.entities().get<scene::transform_component>(character).position[0] == 3);
    REQUIRE(service.input({world.id(), character}, {{3, 0, 0}, true}));
    const auto input_epoch = service.input_epoch(world.id());
    world.pause();
    CHECK(service.input_epoch(world.id()) != input_epoch);
    CHECK_FALSE(service.input({world.id(), character}, {{3, 0, 0}, true}));
    world.resume();
    REQUIRE(service.update(world.id(), 1.0 / 60.0));
    CHECK(service.character({world.id(), character})->position[0] == 8);
    REQUIRE(service.suspend({world.id(), character}, true));
    auto before = service.character({world.id(), character})->position;
    REQUIRE(service.update(world.id(), 0.1));
    for (std::size_t axis = 0; axis < 3; ++axis)
        CHECK(service.character({world.id(), character})->position[axis] == before[axis]);
    REQUIRE(service.suspend({world.id(), character}, false));
    REQUIRE(service.update(world.id(), 0.1));
    CHECK(service.character({world.id(), character})->position[1] < before[1]);
}
