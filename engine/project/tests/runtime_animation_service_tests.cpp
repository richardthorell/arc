#include <arc/project/runtime_animation_service.h>
#include <arc/render/renderer.h>
#include <arc/scene/components.h>

#include <catch2/catch_test_macros.hpp>

namespace
{
arc::render::animated_mesh_asset make_asset()
{
    using namespace arc;
    render::animated_mesh_asset asset;
    asset.mesh.name = "Animation test";
    asset.mesh.vertices = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}};
    asset.mesh.skin_vertices.resize(3);
    asset.mesh.indices = {0, 1, 2};
    asset.skeleton.joints = {{"root"}};
    asset.skeleton.inverse_bind_matrices = {math::identity<float, 4>()};
    asset.clips = {{.name = "idle", .duration_seconds = 1, .looping = true},
                   {.name = "move",
                    .duration_seconds = 1,
                    .looping = true,
                    .tracks = {{.joint = 0, .translations = {{0, {0, 0, 0}}, {1, {2, 0, 0}}}}},
                    .events = {{0.5F, "contact"}}}};
    return asset;
}
} // namespace

TEST_CASE("ANIM-1 runtime palettes isolate instances share resources and retire destroyed entities")
{
    using namespace arc;
    memory::memory_system memory;
    framework::runtime_world world{memory, {42}, {.install_placeholder_systems = false}};
    render::renderer renderer;
    project::runtime_animation_service service;
    REQUIRE(service.attach(world, renderer));
    CHECK_FALSE(service.attach(world, renderer));
    const auto asset = service.register_asset(world.id(), make_asset(), {.name = "Animation test"});
    REQUIRE(asset);
    for (unsigned cycle = 0; cycle < 64; ++cycle)
    {
        const auto first = world.entities().create(), second = world.entities().create();
        world.entities().emplace<scene::skinned_mesh_renderer_component>(first);
        world.entities().emplace<scene::skinned_mesh_renderer_component>(second);
        REQUIRE(service.bind({world.id(), first}, asset, "move"));
        REQUIRE(service.bind({world.id(), second}, asset, "idle"));
        const auto a = world.entities().get<scene::skinned_mesh_renderer_component>(first);
        const auto b = world.entities().get<scene::skinned_mesh_renderer_component>(second);
        CHECK(a.mesh == b.mesh);
        CHECK(a.material == b.material);
        CHECK(a.skin_matrices != b.skin_matrices);
        CHECK_FALSE(service.release_asset(asset));
        REQUIRE(service.update(world.id(), 0.5F));
        REQUIRE(renderer.skin_palette_data_for(a.skin_matrices));
        CHECK(renderer.skin_palette_data_for(a.skin_matrices)->current[0](0, 3) == 1);
        CHECK(renderer.skin_palette_data_for(b.skin_matrices)->current[0](0, 3) == 0);
        REQUIRE(service.events({world.id(), first}).size() == 1);
        CHECK(service.events({world.id(), first})[0].name == "contact");
        REQUIRE(service.joint_model_matrix({world.id(), first}, "root"));
        CHECK(service.joint_model_matrix({world.id(), first}, "root")->operator()(0, 3) == 1);
        CHECK_FALSE(service.joint_model_matrix({world.id(), first}, "missing"));
        CHECK_FALSE(service.transition({world.id(), first}, "missing", 0.2F));
        CHECK_FALSE(service.bind({{99}, first}, asset, "idle"));
        REQUIRE(service.transition({world.id(), first}, "idle", 0.5F));
        REQUIRE(service.update(world.id(), 0.25F));
        CHECK(renderer.skin_palette_data_for(a.skin_matrices)->current[0](0, 3) == 0.5F);
        CHECK(renderer.skin_palette_data_for(a.skin_matrices)->previous[0](0, 3) == 1);
        REQUIRE(world.entities().destroy(first));
        CHECK_FALSE(service.seek({world.id(), first}, 0));
        REQUIRE(service.update(world.id(), 0));
        CHECK_FALSE(renderer.skin_palette_alive(a.skin_matrices));
        CHECK(service.instance_count() == 1);
        REQUIRE(service.unbind({world.id(), second}));
        CHECK_FALSE(renderer.skin_palette_alive(b.skin_matrices));
        CHECK_FALSE(world.entities().get<scene::skinned_mesh_renderer_component>(second).skin_matrices.valid());
        REQUIRE(world.entities().destroy(second));
        CHECK(service.instance_count() == 0);
    }
    REQUIRE(service.release_asset(asset));
    CHECK(service.asset_count() == 0);
    CHECK_FALSE(service.release_asset(asset));
    service.detach(world.id());
    CHECK_FALSE(service.available(world.id()));
}

TEST_CASE("ANIM-1 detach releases active palettes and restores authored component state")
{
    using namespace arc;
    memory::memory_system memory;
    framework::runtime_world world{memory, {7}, {.install_placeholder_systems = false}};
    render::renderer renderer;
    project::runtime_animation_service service;
    CHECK_FALSE(service.register_asset(world.id(), make_asset(), {}));
    REQUIRE(service.attach(world, renderer));
    const auto asset = service.register_asset(world.id(), make_asset(), {});
    REQUIRE(asset);
    const auto entity = world.entities().create();
    CHECK_FALSE(service.bind({world.id(), entity}, asset, "idle"));
    auto& component = world.entities().emplace<scene::skinned_mesh_renderer_component>(entity);
    component.visible = false;
    REQUIRE(service.bind({world.id(), entity}, asset, "idle"));
    const auto owned = component;
    REQUIRE(renderer.mesh_alive(owned.mesh));
    REQUIRE(renderer.material_alive(owned.material));
    REQUIRE(renderer.skin_palette_alive(owned.skin_matrices));
    service.detach(world.id());
    CHECK_FALSE(renderer.mesh_alive(owned.mesh));
    CHECK_FALSE(renderer.material_alive(owned.material));
    CHECK_FALSE(renderer.skin_palette_alive(owned.skin_matrices));
    CHECK_FALSE(component.mesh.valid());
    CHECK_FALSE(component.visible);
    CHECK(service.instance_count() == 0);
    CHECK(service.asset_count() == 0);
    CHECK_FALSE(service.seek({world.id(), entity}, 0));
    CHECK_FALSE(service.transition({world.id(), entity}, "idle", 0));
    service.detach(world.id());
}
