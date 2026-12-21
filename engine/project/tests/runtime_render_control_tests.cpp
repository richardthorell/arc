#include <arc/project/runtime_render_control.h>
#include <arc/render/renderer.h>
#include <arc/scene/render_scene.h>

#include <catch2/catch_test_macros.hpp>
#include <array>
#include <cstring>
#include <limits>

namespace
{
using namespace arc;
struct fixture
{
    memory::memory_system memory;
    framework::runtime_world world{memory, {1}, {.install_placeholder_systems = false}};
    render::renderer renderer;
    project::runtime_render_control controls;
    render::material_handle parent;
    ecs::entity first, second;

    fixture()
    {
        auto program = std::make_shared<render::material_runtime_program>();
        program->parameter_block_size = 4;
        program->parameter_defaults.resize(4);
        program->parameters.push_back({.id = {91},
                                       .name = "Weight",
                                       .type = render::shader_parameter_type::float32,
                                       .offset = 0,
                                       .size = 4,
                                       .has_range = true,
                                       .minimum = 0,
                                       .maximum = 1});
        parent = renderer.create_material({.runtime_program = program});
        const auto camera = world.entities().create();
        world.entities().emplace<scene::camera_component>(camera);
        world.entities().emplace<scene::transform_component>(camera).position = {0, 0, 5};
        for (auto* entity : {&first, &second})
        {
            *entity = world.entities().create();
            world.entities().emplace<scene::transform_component>(*entity);
            auto& mesh = world.entities().emplace<scene::mesh_renderer_component>(*entity);
            mesh.mesh = render::mesh_handle{1, 1};
            mesh.material = parent;
        }
        REQUIRE(controls.attach(world, renderer));
    }
    auto set(ecs::entity entity, float value)
    {
        const std::array overrides{render::material_parameter_override{.id = {91}, .value = value}};
        return controls.set_material_parameters({world.id(), entity}, overrides);
    }
};
} // namespace

TEST_CASE("PLAY-2 runtime material edits isolate shared assets and preserve last good values")
{
    fixture f;
    REQUIRE(f.set(f.first, 0.25f));
    REQUIRE(f.set(f.second, 0.75f));
    const auto first = f.world.entities().get<scene::mesh_renderer_component>(f.first).material;
    const auto second = f.world.entities().get<scene::mesh_renderer_component>(f.second).material;
    CHECK(first != second);
    CHECK(first != f.parent);
    REQUIRE(f.renderer.material_data_for(f.parent));
    CHECK(f.renderer.material_data_for(f.parent)->parameters.empty());
    float encoded{};
    std::memcpy(&encoded, f.renderer.material_data_for(first)->runtime_program->parameter_defaults.data(), 4);
    CHECK(encoded == 0.25f);
    CHECK(f.controls.instance_count() == 2);
    const auto revision = f.world.entities()
                              .component_change_for(f.first, ecs::component_type<scene::mesh_renderer_component>())
                              .revision;
    f.controls.collect(f.world.id());
    CHECK(f.world.entities()
              .component_change_for(f.first, ecs::component_type<scene::mesh_renderer_component>())
              .revision == revision);

    REQUIRE_FALSE(f.set(f.first, 2));
    REQUIRE_FALSE(f.set(f.first, std::numeric_limits<float>::quiet_NaN()));
    const std::array bad{render::material_parameter_override{.id = {92}, .value = 0.5f}};
    REQUIRE_FALSE(f.controls.set_material_parameters({f.world.id(), f.first}, bad));
    std::memcpy(&encoded, f.renderer.material_data_for(first)->runtime_program->parameter_defaults.data(), 4);
    CHECK(encoded == 0.25f);
    CHECK(f.controls.instance_count() == 2);
    CHECK(f.world.entities()
              .component_change_for(f.first, ecs::component_type<scene::mesh_renderer_component>())
              .revision == revision);

    CHECK(scene::render_scene(f.world.entities(), f.renderer, 640, 480).submitted_draw_count == 2);
    f.world.entities().get<scene::mesh_renderer_component>(f.first).visible = false;
    CHECK(scene::render_scene(f.world.entities(), f.renderer, 640, 480).submitted_draw_count == 1);
    REQUIRE(f.controls.reset_material_parameters({f.world.id(), f.first}));
    CHECK(f.world.entities().get<scene::mesh_renderer_component>(f.first).material == f.parent);
    CHECK_FALSE(f.renderer.material_data_for(first));
    CHECK(f.controls.instance_count() == 1);
    f.controls.detach(f.world.id());
    CHECK(f.controls.instance_count() == 0);
    CHECK(f.world.entities().get<scene::mesh_renderer_component>(f.second).material == f.parent);
    CHECK_FALSE(f.renderer.material_data_for(second));
    CHECK_FALSE(f.set(f.first, 0.5f));
}

TEST_CASE("PLAY-2 destroyed meshes and renderer reattachment retire runtime materials")
{
    fixture f;
    auto stale = f.first;
    for (unsigned cycle = 0; cycle < 128; ++cycle)
    {
        REQUIRE(f.set(f.first, 0.5f));
        const auto handle = f.world.entities().get<scene::mesh_renderer_component>(f.first).material;
        REQUIRE(f.world.entities().destroy(f.first));
        f.controls.collect(f.world.id());
        CHECK(f.controls.instance_count() == 0);
        CHECK_FALSE(f.renderer.material_data_for(handle));
        CHECK_FALSE(f.set(stale, 0.5f));
        f.first = f.world.entities().create();
        f.world.entities().emplace<scene::mesh_renderer_component>(f.first).material = f.parent;
        f.controls.detach(f.world.id());
        REQUIRE(f.controls.attach(f.world, f.renderer));
    }
    REQUIRE(f.set(f.second, 0.5f));
    f.world.entities().get<scene::mesh_renderer_component>(f.second).material = f.parent;
    f.controls.collect(f.world.id());
    CHECK(f.controls.instance_count() == 0);
    CHECK_FALSE(f.controls.set_material_parameters({{2}, f.second}, {}));
}

TEST_CASE("PLAY-2 rejects malformed reflected numeric parameter storage without publishing an instance")
{
    struct invalid_layout
    {
        std::uint32_t offset, size, block;
    };
    const std::array malformed{
        invalid_layout{4, 4, 4}, invalid_layout{0, 3, 4},
        invalid_layout{0, 8, 4}, invalid_layout{0, 4, 3},
        invalid_layout{0, 4, 0}, invalid_layout{std::numeric_limits<std::uint32_t>::max(), 4, 4}};
    for (const auto layout : malformed)
    {
        CAPTURE(layout.offset, layout.size, layout.block);
        fixture f;
        auto material = *f.renderer.material_data_for(f.parent);
        auto program = std::make_shared<render::material_runtime_program>(*material.runtime_program);
        program->parameters.front().offset = layout.offset;
        program->parameters.front().size = layout.size;
        program->parameter_block_size = layout.block;
        material.runtime_program = std::move(program);
        REQUIRE(f.renderer.update_material(f.parent, material));
        const auto revision = f.world.entities()
                                  .component_change_for(f.first, ecs::component_type<scene::mesh_renderer_component>())
                                  .revision;
        const auto changed = f.set(f.first, 0.5f);
        REQUIRE_FALSE(changed);
        CHECK(changed.error().message.find("layout") != std::string::npos);
        CHECK(f.controls.instance_count() == 0);
        CHECK(std::as_const(f.world.entities()).get<scene::mesh_renderer_component>(f.first).material == f.parent);
        CHECK(f.world.entities()
                  .component_change_for(f.first, ecs::component_type<scene::mesh_renderer_component>())
                  .revision == revision);
        CHECK(f.renderer.material_data_for(f.parent)->parameters.empty());
    }
}
