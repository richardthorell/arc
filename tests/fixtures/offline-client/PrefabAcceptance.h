#pragma once

#include <arc/ecs/ecs.h>
#include <arc/scene/components.h>

#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace offline_fixture
{
struct prefab_state
{
    unsigned health{100};
    arc::ecs::entity child{};
};

struct prefab_definition_reference
{
    std::shared_ptr<const std::array<float, 3>> definition;
};

inline void verify_prefabs(arc::ecs::world& runtime)
{
    using namespace arc;
    const auto require = [](bool condition)
    {
        if (!condition) throw std::runtime_error("Public SDK runtime prefab acceptance failed");
    };
    scene::mesh_renderer_component mesh;
    bool found_mesh = false;
    std::as_const(runtime).view<scene::mesh_renderer_component>().each(
        [&](ecs::entity, const scene::mesh_renderer_component& value)
        {
            mesh = value;
            found_mesh = true;
        });
    require(found_mesh);
    const auto definition = std::make_shared<const std::array<float, 3>>(std::array<float, 3>{1, 2, 3});
    const ecs::entity_guid root_id{0x505245464142ull, 1};
    const ecs::entity_guid child_id{0x505245464142ull, 2};
    const std::array references{child_id};
    const auto source = ecs::entity_template_builder("Offline runtime prefab")
                            .id(root_id)
                            .component(mesh)
                            .component(prefab_definition_reference{definition})
                            .component_with_references<prefab_state>(references, [](std::span<const ecs::entity> values)
                                                                     { return prefab_state{100, values[0]}; })
                            .child(ecs::entity_template_builder("Child").id(child_id).component(prefab_state{}).build())
                            .build();

    const auto exercise = [&](ecs::world& owner, unsigned cycles, memory::memory_system* tracked)
    {
        const auto initial_count = owner.live_count();
        ecs::entity_command_buffer commands;
        ecs::entity stale;
        std::size_t resident_bytes{};
        std::size_t resident_allocations{};
        for (unsigned cycle = 0; cycle < cycles; ++cycle)
        {
            const auto first = source.instantiate_instance(commands);
            const auto second = source.instantiate_instance(commands);
            commands.patch<prefab_state>(first.root, [](prefab_state& value) { value.health = 25; });
            commands.patch<prefab_state>(second.root, [](prefab_state& value) { value.health = 75; });
            const auto spawned = commands.flush(owner);
            require(spawned.succeeded());
            const auto first_root = spawned.resolve(first.root);
            const auto second_root = spawned.resolve(second.root);
            const auto first_child = spawned.resolve(first.find(child_id));
            const auto second_child = spawned.resolve(second.find(child_id));
            const auto& read = std::as_const(owner);
            require(!owner.alive(stale) && owner.live_count() == initial_count + 4);
            require(first_child != second_child);
            require(read.get<prefab_state>(first_root).health == 25);
            require(read.get<prefab_state>(second_root).health == 75);
            require(read.get<prefab_state>(first_root).child == first_child);
            require(read.get<prefab_state>(second_root).child == second_child);
            require(read.get<ecs::hierarchy_component>(first_child).parent == first_root);
            require(read.get<scene::mesh_renderer_component>(first_root).mesh == mesh.mesh);
            require(read.get<scene::mesh_renderer_component>(second_root).material == mesh.material);
            require(read.get<prefab_definition_reference>(first_root).definition.get() == definition.get());
            require(read.get<prefab_definition_reference>(second_root).definition.get() == definition.get());
            require(definition.use_count() == 4);
            commands.destroy_hierarchy(first_root);
            require(commands.flush(owner).succeeded());
            require(!owner.alive(first_root) && !owner.alive(first_child));
            require(owner.alive(second_root) && owner.alive(second_child));
            require(read.get<prefab_state>(second_root).health == 75);
            commands.destroy_hierarchy(second_root);
            require(commands.flush(owner).succeeded());
            require(owner.live_count() == initial_count && definition.use_count() == 2);
            commands.patch<prefab_state>(first_root, [](prefab_state& value) { value.health = 0; });
            require(!commands.flush(owner).succeeded());
            stale = first_root;
            if (tracked)
            {
                // This private stress world has no external change consumers.
                owner.discard_changes_through({owner.revision()});
                require(owner.structural_changes().empty());
                const auto snapshot = tracked->snapshot();
                if (cycle == 0)
                {
                    resident_bytes = snapshot.global_bytes_outstanding;
                    resident_allocations = snapshot.tracked_allocation_count;
                }
                else
                {
                    require(snapshot.global_bytes_outstanding == resident_bytes);
                    require(snapshot.tracked_allocation_count == resident_allocations);
                }
            }
        }
        return resident_bytes;
    };
    exercise(runtime, 2, nullptr);
    memory::memory_system tracked({.track_live_allocations = true, .capture_call_stacks = false});
    ecs::world stress(tracked, 0x50524546);
    const auto resident_bytes = exercise(stress, 256, &tracked);
    std::cout << "ARC offline prefabs verified: cycles=256 instances=512 live=0 shared=1 stale=rejected residentBytes="
              << resident_bytes << '\n';
}
} // namespace offline_fixture
