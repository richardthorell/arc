#pragma once

#include <arc/scene/hierarchy.h>

#include "Interaction.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace offline_fixture
{
inline std::string qa_environment_value(const char* name)
{
#if defined(_MSC_VER)
    std::size_t size{};
    if (::getenv_s(&size, nullptr, 0, name) != 0 || size <= 1) return {};
    std::string value(size, '\0');
    if (::getenv_s(&size, value.data(), value.size(), name) != 0 || size == 0)
        throw std::runtime_error("Cannot read QA environment");
    value.resize(size - 1);
    return value;
#else
    const auto* value = std::getenv(name);
    return value ? value : "";
#endif
}

/** Project-owned workload and event policy, enabled only by the external QA runner. */
inline bool install_qa(arc::framework::runtime_world& world)
{
    using namespace arc;
    if (qa_environment_value("ARC_OFFLINE_QA_CONFIG").empty()) return true;
    std::size_t dense_count = 512;
    if (const auto text = qa_environment_value("ARC_OFFLINE_QA_DENSE_ENTITIES"); !text.empty())
    {
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, dense_count);
        if (result.ec != std::errc{} || result.ptr != end || dense_count == 0 || dense_count > 4096) return false;
    }
    struct state
    {
        std::vector<ecs::entity> dense, spawned;
        scene::mesh_renderer_component prototype;
        std::shared_ptr<interaction> ui;
        std::uint64_t last_tick{}, fixed_ticks{}, effects_events{}, spawn_commands{}, spawned_count{},
            destroyed_count{};
        bool initialized{}, dense_visible{}, spawn_requested{}, verify_spawn{}, verify_destroy{};
    };
    auto value = std::make_shared<state>();
    auto& entities = world.entities();
    value->dense.reserve(dense_count);
    value->spawned.reserve(16);
    for (std::size_t index = 0; index < dense_count; ++index)
    {
        const auto entity = entities.create();
        value->dense.push_back(entity);
        entities.emplace<scene::name_component>(entity,
                                                scene::name_component{"Offline QA dense " + std::to_string(index)});
        auto& transform = entities.emplace<scene::transform_component>(entity);
        transform.position = {static_cast<float>(index % 32) * 0.35F - 5.5F, 0.25F,
                              static_cast<float>(index / 32) * 0.35F - 2.5F};
        transform.scale = {0.12F, 0.12F, 0.12F};
        entities.emplace<scene::mesh_renderer_component>(entity, scene::mesh_renderer_component{.visible = false});
        entities.emplace<scene::bounds_component>(entity,
                                                  scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
    }
    entities.view<interaction_component>().each([&](ecs::entity, const interaction_component& component)
                                                { value->ui = component.state; });
    if (!value->ui) return false;
    std::cout << "ARC offline QA fixture installed {\"world\":" << world.id().value
              << ",\"denseEntities\":" << dense_count << "}\n";
    world.on_stop(
        [value, &world]
        {
            std::size_t active{};
            for (auto entity : value->spawned)
                active += world.entities().alive(entity) ? 1 : 0;
            std::cout << "ARC offline QA fixture stopped {\"world\":" << world.id().value
                      << ",\"fixedTicks\":" << value->fixed_ticks << ",\"routedP\":" << value->effects_events
                      << ",\"spawnCommands\":" << value->spawn_commands << ",\"spawned\":" << value->spawned_count
                      << ",\"destroyed\":" << value->destroyed_count << ",\"activeSpawned\":" << active
                      << ",\"denseVisible\":" << (value->dense_visible ? value->dense.size() : 0)
                      << ",\"worldActions\":" << value->ui->world_actions << ",\"value\":" << value->ui->value
                      << ",\"paused\":" << (value->ui->paused ? "true" : "false") << "}\n";
        });
    return world.systems().add(
        {.name = "offline.qa",
         .phase = ecs::system_phase::ai,
         .components = {ecs::reads<scene::name_component>(), ecs::writes<scene::mesh_renderer_component>(),
                        ecs::writes<scene::transform_component>()},
         .exclusive_world_access = true,
         .execute = [value](ecs::system_context& context)
         {
             const auto require = [](bool condition)
             {
                 if (!condition) throw std::runtime_error("QA fixture lifecycle invariant failed");
             };
             require(context.tick_id().value > value->last_tick);
             value->last_tick = context.tick_id().value;
             ++value->fixed_ticks;
             if (!value->initialized)
             {
                 context.owner().view<scene::name_component, scene::mesh_renderer_component>().each(
                     [&](ecs::entity, const scene::name_component& name, const scene::mesh_renderer_component& mesh)
                     {
                         if (name.value == "Imported Textured Box") value->prototype = mesh;
                     });
                 // Bootstrap-only verification has no renderer; the normal QA entry always hydrates first.
                 if (!value->prototype.mesh.valid()) return;
                 value->initialized = true;
                 for (auto entity : value->dense)
                 {
                     auto mesh = value->prototype;
                     mesh.visible = false;
                     context.owner().get<scene::mesh_renderer_component>(entity) = mesh;
                 }
             }
             if (value->verify_spawn)
             {
                 context.owner().view<scene::name_component>().each(
                     [&](ecs::entity entity, const scene::name_component& name)
                     {
                         if (name.value == "Offline QA spawned") value->spawned.push_back(entity);
                     });
                 require(value->spawned.size() == 16);
                 value->spawned_count += value->spawned.size();
                 value->verify_spawn = false;
             }
             if (value->verify_destroy)
             {
                 for (auto entity : value->spawned)
                     require(!context.owner().alive(entity));
                 value->destroyed_count += value->spawned.size();
                 value->spawned.clear();
                 value->verify_destroy = false;
             }
             for (const auto& command : context.input().commands)
             {
                 if (command.kind != ecs::simulation_input_kind::key ||
                     command.action != ecs::simulation_input_action::pressed || command.repeat)
                     continue;
                 if (command.code == 80) ++value->effects_events;
                 if (command.code == 68 || command.code == 81)
                 {
                     value->dense_visible = command.code == 68;
                     for (auto entity : value->dense)
                         context.owner().get<scene::mesh_renderer_component>(entity).visible = value->dense_visible;
                 }
                 if (command.code != 78) continue;
                 ++value->spawn_commands;
                 value->spawn_requested = !value->spawn_requested;
                 if (value->spawn_requested)
                 {
                     require(value->spawned.empty());
                     for (unsigned index = 0; index < 16; ++index)
                     {
                         const auto pending = context.commands().create();
                         context.commands().add(pending, scene::name_component{"Offline QA spawned"});
                         scene::transform_component transform;
                         transform.position = {static_cast<float>(index) * 0.25F - 2.0F, 0.3F, 1.0F};
                         transform.scale = {0.1F, 0.1F, 0.1F};
                         context.commands().add(pending, transform);
                         context.commands().add(pending, value->prototype);
                         context.commands().add(pending,
                                                scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
                     }
                     value->verify_spawn = true;
                 }
                 else
                 {
                     require(value->spawned.size() == 16);
                     for (auto entity : value->spawned)
                         context.commands().destroy(entity);
                     value->verify_destroy = true;
                 }
             }
             if (value->dense_visible)
                 for (std::size_t index = 0; index < value->dense.size(); ++index)
                 {
                     auto& transform = context.owner().get<scene::transform_component>(value->dense[index]);
                     transform.position[1] = 0.3F + 0.1F * std::sin(static_cast<float>(value->fixed_ticks) * 0.02F +
                                                                    static_cast<float>(index) * 0.1F);
                     transform.dirty = true;
                 }
         }});
}
} // namespace offline_fixture
