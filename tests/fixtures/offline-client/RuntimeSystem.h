#pragma once

#include "Shared.h"
#include "CameraAcceptance.h"
#include "PointerAcceptance.h"
#include "UiAcceptance.h"
#include "Interaction.h"
#include "PrefabAcceptance.h"
#include "SpatialAcceptance.h"
#include "RuntimeServicesAcceptance.h"
#include "DataAcceptance.h"
#include "AudioAcceptance.h"
#include "AnimationAcceptance.h"
#include "ParticleAcceptance.h"
#include "QaAcceptance.h"
#include "DistributionAcceptance.h"
#include "OfflineFixtureRuntime.reflection.h"
#include <arc/framework/module.h>
#include <arc/framework/runtime_world.h>
#include <iostream>
#include <stdexcept>

namespace offline_fixture
{
class journal_retirement final : public arc::framework::module
{
public:
    std::string_view name() const override
    {
        return "offline.journal-retirement";
    }

    void on_update(arc::framework::module_context& context, const arc::framework::frame_time&) override
    {
        // Module updates follow joined fixed/presentation systems and command flushes,
        // including paused presentation frames. This fixture reads current state and
        // has no journal consumers. Any future consumer must acknowledge its cursor
        // before this owner retires history; engine worlds retain their normal policy.
        auto* worlds = context.worlds();
        if (!worlds) throw std::runtime_error("Fixture journal owner has no runtime worlds");
        for (const auto id : worlds->ordered_worlds())
        {
            auto& entities = worlds->find(id)->entities();
            entities.discard_changes_through({entities.revision()});
        }
    }
};

inline bool install(arc::framework::runtime_world& world, bool graphics = false, bool audio_device_output = false)
{
    verify_prefabs(world.entities());
    verify_spatial_acceptance();
    if (!install_runtime_services(world)) return false;
    if (!install_audio_acceptance(world, audio_device_output)) return false;
    verify_camera(world.entities());
    verify_pointer_input(world.entities());
    if (!graphics && (!install_animation(world) || !install_particles(world))) return false;
    if (!graphics && !install_interaction(world, install_ui(world.entities()))) return false;
    if (!graphics && !install_qa(world)) return false;
    if (graphics)
        for (const auto entity : world.entities().entities())
        {
            const auto* name = world.entities().try_get<arc::scene::name_component>(entity);
            auto* transform = world.entities().try_get<arc::scene::transform_component>(entity);
            if (name && name->value == "Floor" && transform)
            {
                transform->scale = {3, 3, 3};
                transform->dirty = true;
            }
        }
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
