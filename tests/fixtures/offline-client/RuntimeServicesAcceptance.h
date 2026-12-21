#pragma once

#include <arc/project/runtime_render_control.h>
#include <arc/scene/components.h>
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace offline_fixture
{
inline bool install_runtime_services(arc::framework::runtime_world& world)
{
    using namespace arc;
    struct state
    {
        ecs::entity target{};
        render::material_handle original{};
        std::size_t entities{};
        bool began{}, finished{}, changed{};
    };
    auto value = std::make_shared<state>();
    world.on_stop([id = world.id()] { std::cout << "ARC offline services stopped " << id.value << '\n'; });
    std::cout << "ARC offline services installed " << world.id().value << '\n';
    if (!world.systems().add(
            {.name = "offline.services.commands",
             .phase = ecs::system_phase::gameplay_commands,
             .components = {{ecs::component_type<scene::mesh_renderer_component>(), ecs::component_access_mode::write},
                            {ecs::component_type<scene::name_component>(), ecs::component_access_mode::read}},
             .exclusive_world_access = true,
             .execute = [value, id = world.id()](ecs::system_context& context)
             {
                 if (value->began) return;
                 value->began = true;
                 value->entities = context.owner().live_count();
                 const auto pending = context.commands().create();
                 context.commands().add(pending, scene::name_component{"Offline Deferred Service Probe"});
                 if (context.owner().live_count() != value->entities)
                     throw std::runtime_error("Runtime structural operation was not deferred");
                 auto* control = context.service<project::runtime_render_control>(project::runtime_render_control_id);
                 if (!control) throw std::runtime_error("Public render control service is missing");
                 if (!control->available(id)) return; // Bootstrap-only client has no renderer.
                 context.owner().view<scene::name_component, scene::mesh_renderer_component>().each(
                     [&](ecs::entity entity, const scene::name_component& name,
                         const scene::mesh_renderer_component& mesh)
                     {
                         if (name.value != "Imported Textured Box") return;
                         value->target = entity;
                         value->original = mesh.material;
                     });
                 if (!value->target.valid()) throw std::runtime_error("Runtime material fixture target is missing");
                 const std::array overrides{render::material_parameter_override{
                     .id = {2182421657251318348ull}, .value = math::vector4f{1, 0.1f, 0.2f, 1}}};
                 const auto result = control->set_material_parameters({id, value->target}, overrides);
                 if (!result) throw std::runtime_error(result.error().message);
                 auto* mesh = context.write<scene::mesh_renderer_component>(value->target);
                 if (mesh->material == value->original) throw std::runtime_error("Runtime edited a shared material");
                 mesh->visible = false;
                 value->changed = true;
             }}))
        return false;
    return world.systems().add(
        {.name = "offline.services.observe",
         .phase = ecs::system_phase::movement,
         .components = {{ecs::component_type<scene::mesh_renderer_component>(), ecs::component_access_mode::write},
                        {ecs::component_type<scene::name_component>(), ecs::component_access_mode::read}},
         .exclusive_world_access = true,
         .execute = [value, id = world.id()](ecs::system_context& context)
         {
             if (value->finished) return;
             if (!value->began || context.owner().live_count() != value->entities + 1)
                 throw std::runtime_error("Deferred service probe was not committed at the phase boundary");
             unsigned probes{};
             context.owner().view<scene::name_component>().each(
                 [&](ecs::entity entity, const scene::name_component& name)
                 {
                     if (name.value != "Offline Deferred Service Probe") return;
                     ++probes;
                     context.commands().destroy(entity);
                 });
             if (probes != 1) throw std::runtime_error("Duplicate runtime service callback");
             if (value->changed)
             {
                 auto* mesh = context.write<scene::mesh_renderer_component>(value->target);
                 if (mesh->visible) throw std::runtime_error("Project visibility edit did not reach the next phase");
                 mesh->visible = true;
                 auto* control = context.service<project::runtime_render_control>(project::runtime_render_control_id);
                 if (!control->reset_material_parameters({id, value->target}) || mesh->material != value->original ||
                     control->instance_count() != 0)
                     throw std::runtime_error("Runtime material reset leaked an instance");
                 std::cout << "ARC offline material and visibility verified\n";
             }
             value->finished = true;
             std::cout << "ARC offline deferred services verified\n";
         }});
}
} // namespace offline_fixture
