#include <arc/scene/mesh_particles.h>
#include <arc/scene/render_scene.h>

#include <catch2/catch_test_macros.hpp>

#include <utility>

namespace
{
using namespace arc;
ecs::entity make_prototype(ecs::world& world)
{
    const auto entity = world.create();
    world.emplace<scene::transform_component>(entity);
    world.emplace<scene::bounds_component>(entity, scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
    world.emplace<scene::mesh_renderer_component>(
        entity,
        scene::mesh_renderer_component{.mesh = render::mesh_handle{1, 1}, .material = {2, 1}, .visible = false});
    return entity;
}
} // namespace

TEST_CASE("mesh particles submit bounded instances and retire visible draws on expiration", "[scene][vfx]")
{
    ecs::world world;
    const auto prototype = make_prototype(world);
    const auto camera = world.create();
    world.emplace<scene::camera_component>(camera);
    world.emplace<scene::transform_component>(camera).position = {0, 0, 5};
    scene::mesh_particle_pool pool;
    REQUIRE(pool.create(world, prototype, 8));
    CHECK(world.live_count() == 10);
    vfx::cpu_particle_emitter emitter;
    vfx::cpu_burst_definition definition;
    definition.emitter.capacity = {8, 8};
    definition.size = 0.25F;
    REQUIRE(emitter.configure(definition));
    render::renderer renderer;
    for (unsigned cycle = 0; cycle != 128; ++cycle)
    {
        REQUIRE(emitter.burst(3) == 3);
        REQUIRE(pool.synchronize(world, emitter));
        CHECK(pool.visible_count() == 3);
        CHECK(scene::render_scene(world, renderer, 640, 480).submitted_draw_count == 3);
        for (const auto entity : pool.entities())
        {
            const auto& mesh = std::as_const(world).get<scene::mesh_renderer_component>(entity);
            CHECK(mesh.mesh == std::as_const(world).get<scene::mesh_renderer_component>(prototype).mesh);
            CHECK(mesh.material == std::as_const(world).get<scene::mesh_renderer_component>(prototype).material);
        }
        REQUIRE(emitter.step(1));
        REQUIRE(pool.synchronize(world, emitter));
        CHECK(pool.visible_count() == 0);
        CHECK(scene::render_scene(world, renderer, 640, 480).submitted_draw_count == 0);
        CHECK(world.live_count() == 10);
    }
    const auto stale = pool.entities().front();
    REQUIRE(pool.destroy(world));
    CHECK_FALSE(world.alive(stale));
    CHECK(world.live_count() == 2);
    REQUIRE(pool.destroy(world));
    REQUIRE(pool.create(world, prototype, 8));
    CHECK_FALSE(world.alive(stale));
    REQUIRE(pool.destroy(world));
}

TEST_CASE("mesh particle pools reject foreign worlds missing components and oversized emitters", "[scene][vfx]")
{
    ecs::world world, foreign;
    const auto prototype = make_prototype(world);
    scene::mesh_particle_pool pool;
    REQUIRE(pool.create(world, prototype, 2));
    REQUIRE_FALSE(pool.create(world, prototype, 2));
    vfx::cpu_particle_emitter emitter;
    vfx::cpu_burst_definition definition;
    definition.emitter.capacity = {4, 4};
    REQUIRE(emitter.configure(definition));
    REQUIRE(emitter.burst(3) == 3);
    CHECK_FALSE(pool.synchronize(world, emitter));
    CHECK_FALSE(pool.synchronize(foreign, emitter));
    CHECK_FALSE(pool.destroy(foreign));
    CHECK(pool.visible_count() == 0);
    emitter.reset();
    REQUIRE(emitter.burst(1) == 1);
    const auto first = pool.entities().front();
    const auto second = pool.entities().back();
    REQUIRE(world.remove<scene::bounds_component>(second));
    CHECK_FALSE(pool.synchronize(world, emitter));
    CHECK_FALSE(std::as_const(world).get<scene::mesh_renderer_component>(first).visible);
    REQUIRE(world.destroy(second));
    const auto reused = world.create();
    REQUIRE(pool.destroy(world));
    CHECK(world.alive(reused));
    CHECK_FALSE(world.alive(first));
}

TEST_CASE("mesh particles bind hydrated resources without scheduled structural mutation", "[scene][vfx]")
{
    ecs::world world;
    const auto prototype = make_prototype(world);
    scene::mesh_particle_pool pool;
    REQUIRE(pool.allocate(world, 2));
    vfx::cpu_particle_emitter emitter;
    REQUIRE(emitter.configure({}));
    REQUIRE(emitter.burst(1) == 1);
    REQUIRE_FALSE(pool.synchronize(world, emitter));
    const auto count = world.live_count();
    world.begin_scheduled_execution();
    bool bound{}, synchronized{};
    REQUIRE_NOTHROW(bound = pool.bind(world, prototype));
    REQUIRE(bound);
    REQUIRE_NOTHROW(synchronized = pool.synchronize(world, emitter));
    REQUIRE(synchronized);
    CHECK(world.live_count() == count);
    CHECK(pool.visible_count() == 1);
    world.end_scheduled_execution();
    REQUIRE(pool.destroy(world));
}

TEST_CASE("mesh particles require authored prototype bounds in addition to hydrated handles", "[scene][vfx]")
{
    ecs::world world;
    const auto prototype = make_prototype(world);
    REQUIRE(world.remove<scene::bounds_component>(prototype));
    scene::mesh_particle_pool pool;
    REQUIRE(pool.allocate(world, 2));
    REQUIRE_FALSE(pool.bind(world, prototype));
    for (const auto particle : pool.entities())
        CHECK_FALSE(std::as_const(world).get<scene::mesh_renderer_component>(particle).mesh.valid());

    world.emplace<scene::bounds_component>(prototype,
                                           scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
    world.begin_scheduled_execution();
    bool bound{};
    REQUIRE_NOTHROW(bound = pool.bind(world, prototype));
    REQUIRE(bound);
    world.end_scheduled_execution();
    for (const auto particle : pool.entities())
        CHECK(std::as_const(world).get<scene::mesh_renderer_component>(particle).mesh.valid());
    REQUIRE(pool.destroy(world));
}
