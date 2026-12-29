#pragma once

#include <arc/framework/runtime_world.h>
#include <arc/project/runtime_render_control.h>
#include <arc/scene/mesh_particles.h>
#include <arc/scene/persistence.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace offline_fixture
{

inline constexpr arc::ecs::entity_guid particle_prototype_id{0xce11000000004000ull, 0x8000000000000081ull};

/** Reuse the fixture's generated mesh asset through a distinct hidden authoring prototype. */
inline void author_particle_prototype(arc::persistence::archive_document& document,
                                      const arc::persistence::component_persistence_registry& components)
{
    using namespace arc;
    const auto source =
        std::find_if(document.entities.begin(), document.entities.end(),
                     [](const auto& entity)
                     {
                         for (const auto& component : entity.components)
                             if (component.name == "Name")
                                 for (const auto& field : component.fields)
                                     if (field.name == "value" && field.value.string == "Imported Textured Box")
                                         return true;
                         return false;
                     });
    if (source == document.entities.end()) throw std::runtime_error("Particle mesh prototype source missing");
    const auto source_id = source->id;
    auto prototype = *source;
    prototype.id = particle_prototype_id;
    prototype.parent = {};
    prototype.region = {};
    prototype.sibling_order = 81;
    for (auto& component : prototype.components)
    {
        const auto encode = [&](const auto& value)
        {
            persistence::archive_component_record replacement;
            const auto result = components.encode(component.type, &value, replacement);
            if (!result) throw std::runtime_error(result.error().message);
            component = std::move(replacement);
        };
        if (component.name == "Name") encode(scene::name_component{"Offline Particle Prototype"});
        if (component.name == "Transform") encode(scene::transform_component{.position = {-2.5F, 1.4F, 0}});
        if (component.name == "MeshRenderer") encode(scene::mesh_renderer_component{.visible = false});
    }
    // Mesh hydration supplies renderer handles, not ECS bounds. The generated
    // Box.glb vertices occupy [-1, 1] on each axis, which the particle pool copies.
    const auto bounds_type = ecs::component_metadata<scene::bounds_component>().id;
    if (std::none_of(prototype.components.begin(), prototype.components.end(),
                     [bounds_type](const auto& component) { return component.type == bounds_type; }))
    {
        const scene::bounds_component bounds{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}};
        persistence::archive_component_record record;
        const auto encoded = components.encode(bounds_type, &bounds, record);
        if (!encoded) throw std::runtime_error(encoded.error().message);
        prototype.components.push_back(std::move(record));
    }
    std::vector<persistence::dependency_manifest_entry> dependencies;
    for (const auto& dependency : document.dependencies)
        if (dependency.owner_entity == source_id)
        {
            auto copy = dependency;
            copy.owner_entity = particle_prototype_id;
            dependencies.push_back(std::move(copy));
        }
    document.dependencies.insert(document.dependencies.end(), dependencies.begin(), dependencies.end());
    document.entities.push_back(std::move(prototype));
}

/** P key presses are project events; simulation and rendering use only installed SDK APIs. */
inline bool install_particles(arc::framework::runtime_world& world)
{
    using namespace arc;
    struct state
    {
        vfx::cpu_particle_emitter emitter;
        scene::mesh_particle_pool pool;
        bool initialized{}, rendered{};
        std::uint32_t bursts{};
    };
    auto value = std::make_shared<state>();
    vfx::cpu_burst_definition definition;
    definition.emitter.capacity = {32, 16};
    definition.emitter.lifetime_min = definition.emitter.lifetime_max = 1.2F;
    definition.emitter.space = vfx::simulation_space::world;
    definition.emitter.initial_velocity = {0, 2.5F, 0};
    definition.velocity_spread = {2, 1.5F, 0.6F};
    definition.acceleration = {0, -3, 0};
    definition.size = 0.16F;
    definition.seed = 418;
    if (!value->emitter.configure(definition) || !value->emitter.set_origin({-2.5F, 1.4F, 0})) return false;
    if (!value->pool.allocate(world.entities(), definition.emitter.capacity.max_particles)) return false;
    unsigned particle_index{};
    for (const auto particle : value->pool.entities())
        world.entities().emplace<scene::name_component>(
            particle, scene::name_component{"Offline particle " + std::to_string(particle_index++)});
    world.on_stop(
        [value, &world]
        {
            const bool destroyed = value->pool.destroy(world.entities());
            value->emitter.reset();
            std::cout << "ARC offline particles stopped live=" << value->emitter.particles().size()
                      << " pool=" << value->pool.entities().size() << " clean=" << destroyed << '\n';
        });
    std::cout << "ARC offline particles installed\n";
    return world.systems().add(
        {.name = "offline.particles",
         .phase = ecs::system_phase::abilities,
         .components = {ecs::reads<scene::name_component>(), ecs::writes<scene::transform_component>(),
                        ecs::writes<scene::mesh_renderer_component>(), ecs::writes<scene::bounds_component>()},
         .exclusive_world_access = true,
         .execute = [value, id = world.id()](ecs::system_context& context)
         {
             if (!value->initialized)
             {
                 const auto* control =
                     context.service<project::runtime_render_control>(project::runtime_render_control_id);
                 value->rendered = control && control->available(id);
                 if (value->rendered)
                 {
                     ecs::entity prototype;
                     context.owner().view<scene::name_component>().each(
                         [&](ecs::entity entity, const auto& name)
                         {
                             if (name.value == "Offline Particle Prototype") prototype = entity;
                         });
                     if (!value->pool.bind(context.owner(), prototype))
                         throw std::runtime_error("Particle prototype was not hydrated before fixed simulation");
                 }
                 value->initialized = true;
             }
             const auto previous = value->emitter.particles().size();
             if (!value->emitter.step(context.fixed_delta_seconds()))
                 throw std::runtime_error("Invalid particle simulation time");
             if (previous && value->emitter.particles().empty()) std::cout << "ARC offline particles expired\n";
             for (const auto& command : context.input().commands)
                 if (command.kind == ecs::simulation_input_kind::key &&
                     command.action == ecs::simulation_input_action::pressed && command.code == 80 && !command.repeat)
                 {
                     const auto admitted = value->emitter.burst(16);
                     ++value->bursts;
                     std::cout << "ARC offline particle burst " << value->bursts << " accepted=" << admitted
                               << " live=" << value->emitter.particles().size() << '\n';
                 }
             if (value->rendered && !value->pool.synchronize(context.owner(), value->emitter))
                 throw std::runtime_error("Particle scene synchronization failed");
         }});
}

} // namespace offline_fixture
