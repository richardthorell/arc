#pragma once

#include "Shared.h"
#include "CameraAcceptance.h"
#include "PointerAcceptance.h"
#include "UiAcceptance.h"
#include "Interaction.h"
#include "OfflineFixtureRuntime.reflection.h"
#include <arc/framework/runtime_world.h>
#include <iostream>
#include <stdexcept>

namespace offline_fixture
{
inline bool install(arc::framework::runtime_world& world)
{
    verify_camera(world.entities());
    verify_pointer_input(world.entities());
    if (!install_interaction(world, install_ui(world.entities()))) return false;
    using component = OfflineFixture::gameplay_stats_component;
    return world.systems().add(
        {.name = "offline.fixed-step",
         .phase = arc::ecs::system_phase::gameplay_commands,
         .components = {{arc::ecs::component_type<component>(), arc::ecs::component_access_mode::write}},
         .execute = [completed = false](arc::ecs::system_context& context) mutable
         {
             if (completed) return;
             bool visited = false;
             context.owner().view<component>().each(
                 [&](arc::ecs::entity entity, const component&)
                 {
                     auto* value = context.write<component>(entity);
                     if (value->health != 73.0F) throw std::runtime_error("Cooked project value was not 73");
                     value->health = fixed_step(value->health);
                     std::cout << "ARC offline client value " << value->health << '\n';
                     visited = true;
                 });
             if (!visited) throw std::runtime_error("Cooked project component is missing");
             completed = true;
         }});
}
} // namespace offline_fixture
