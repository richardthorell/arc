#include <arc/ecs/ecs.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace arc::ecs::tests
{
struct position
{
    float x{};
    float y{};
};

struct velocity
{
    float x{};
    float y{};
};

struct hidden
{
};

struct prefab_links
{
    entity child{};
    entity sibling{};
};

struct prefab_resource
{
    std::shared_ptr<const std::vector<int>> asset;
};
} // namespace arc::ecs::tests

namespace arc::ecs
{
template <> struct component_traits<tests::position>
{
    static constexpr bool reflected = true;
    static constexpr std::string_view canonical_name = "arc.tests.position";
    static constexpr component_type_id id{0x1000, 0x1};
    static constexpr std::array<component_field_descriptor, 2> fields{{
        {1,
         "x",
         "X",
         reflected_field_kind::floating_point,
         reflected_field_flags::serialized | reflected_field_flags::editable | reflected_field_flags::prefab_override,
         component_field_descriptor::invalid_offset,
         0,
         {},
         {},
         {},
         {},
         {},
         {},
         {}},
        {2,
         "y",
         "Y",
         reflected_field_kind::floating_point,
         reflected_field_flags::serialized | reflected_field_flags::editable | reflected_field_flags::prefab_override,
         component_field_descriptor::invalid_offset,
         0,
         {},
         {},
         {},
         {},
         {},
         {},
         {}},
    }};
    static constexpr component_descriptor descriptor{
        id, canonical_name, "Position", 1, sizeof(tests::position), alignof(tests::position), fields, false, false, {}};
};
} // namespace arc::ecs

using namespace arc::ecs;
using namespace arc::ecs::tests;

TEST_CASE("ECS entities and stable paged components")
{
    world owner;
    const entity first = owner.create();
    position* address = &owner.emplace<position>(first, position{1.0f, 2.0f});
    for (int index = 0; index < 700; ++index)
    {
        const entity value = owner.create();
        owner.emplace<position>(value, position{static_cast<float>(index), 0.0f});
    }
    REQUIRE(&std::as_const(owner).get<position>(first) == address);
    REQUIRE(owner.destroy(first));
    REQUIRE_FALSE(owner.alive(first));
}

TEST_CASE("Prepared queries update after structural changes")
{
    world owner;
    owner.prepare_query<position, velocity>();
    const entity first = owner.create();
    owner.emplace<position>(first);
    REQUIRE(owner.view<position, velocity>().entities().empty());
    owner.emplace<velocity>(first);

    std::size_t count{};
    owner.view<position, velocity>().each([&](entity, const position&, const velocity&) { ++count; });
    REQUIRE(count == 1);
    owner.remove<velocity>(first);
    REQUIRE(owner.view<position, velocity>().entities().empty());
}

TEST_CASE("Prepared queries support exclusions and optional declarations")
{
    world owner;
    owner.prepare_typed_query<query_read<position>, query_optional<velocity>, query_exclude<hidden>>();
    const entity visible = owner.create();
    const entity excluded = owner.create();
    owner.emplace<position>(visible);
    owner.emplace<position>(excluded);
    owner.emplace<hidden>(excluded);

    std::vector<entity> matched;
    for (const entity value : owner.query<query_read<position>, query_optional<velocity>, query_exclude<hidden>>())
        matched.push_back(value);
    REQUIRE(matched == std::vector<entity>{visible});

    owner.remove<hidden>(excluded);
    matched.clear();
    for (const entity value : owner.query<query_read<position>, query_optional<velocity>, query_exclude<hidden>>())
        matched.push_back(value);
    REQUIRE(matched == std::vector<entity>{visible, excluded});
}

TEST_CASE("Frozen component registries assign deterministic compact indices")
{
    component_type_registry first;
    REQUIRE(first.register_component<velocity>());
    REQUIRE(first.register_component<position>());
    REQUIRE_FALSE(first.register_component<position>());
    REQUIRE(first.freeze());
    REQUIRE_FALSE(first.register_component<hidden>());

    component_type_registry second;
    REQUIRE(second.register_component<position>());
    REQUIRE(second.register_component<velocity>());
    REQUIRE(second.freeze());

    REQUIRE(first.runtime_index(component_type<position>()) == second.runtime_index(component_type<position>()));
    REQUIRE(first.runtime_index(component_type<velocity>()) == second.runtime_index(component_type<velocity>()));
    REQUIRE(first.descriptor(first.runtime_index(component_type<position>())) == &component_metadata<position>());
    REQUIRE(first.runtime_index(component_type<hidden>()) == invalid_runtime_component_index);
}

TEST_CASE("Prepared query iteration performs no tracked allocations")
{
    ::arc::memory::memory_system memory;
    world owner(memory, 77u);
    owner.prepare_typed_query<query_read<position>>();
    for (int index = 0; index < 128; ++index)
        owner.emplace<position>(owner.create(), position{static_cast<float>(index), 0.0f});

    std::size_t warm_count{};
    for (const entity value : owner.query<query_read<position>>())
        warm_count += value.valid() ? 1u : 0u;
    REQUIRE(warm_count == 128u);
    const auto before = memory.snapshot().tracked_allocation_count;
    for (int repeat = 0; repeat < 100; ++repeat)
    {
        std::size_t count{};
        for (const entity value : owner.query<query_read<position>>())
            count += value.valid() ? 1u : 0u;
        REQUIRE(count == 128u);
    }
    REQUIRE(memory.snapshot().tracked_allocation_count == before);
}

TEST_CASE("World move assignment keeps component storage resources alive")
{
    world destination;
    destination.emplace<position>(destination.create(), position{1.0f, 2.0f});

    world source;
    const entity retained = source.create();
    source.emplace<position>(retained, position{7.0f, 9.0f});
    source.prepare_typed_query<query_read<position>>();

    destination = std::move(source);
    REQUIRE(destination.live_count() == 1);
    REQUIRE(destination.get<position>(retained).x == 7.0f);
    std::size_t query_count{};
    for (const entity value : destination.query<query_read<position>>())
        query_count += value.valid() ? 1u : 0u;
    REQUIRE(query_count == 1);
}

TEST_CASE("Field revisions preserve independent change cursors")
{
    world owner;
    const entity value = owner.create();
    owner.emplace<position>(value);
    const change_cursor before{owner.revision()};
    REQUIRE(owner.patch_field<position>(value, 1, [](position& component) { component.x = 42.0f; }));

    const auto changes = owner.changes_since<position>(before);
    const auto found = changes.begin();
    REQUIRE(found != changes.end());
    REQUIRE(((*found).fields & 1u) != 0);
    REQUIRE(std::as_const(owner).get<position>(value).x == 42.0f);
}

TEST_CASE("Dirty consumers and structural tombstones are independent")
{
    world owner;
    const entity value = owner.create();
    owner.emplace<position>(value);
    const change_cursor extraction{owner.revision()};
    const change_cursor replication = extraction;
    REQUIRE(owner.patch_field<position>(value, 2, [](position& component) { component.y = 9.0f; }));

    const auto extracted = owner.changes_since<position>(extraction);
    const auto replicated = owner.changes_since<position>(replication);
    REQUIRE(extracted.begin() != extracted.end());
    REQUIRE(replicated.begin() != replicated.end());
    REQUIRE(((*extracted.begin()).fields & 2u) != 0u);
    REQUIRE(((*replicated.begin()).fields & 2u) != 0u);

    const auto structural_before = owner.structural_changes().size();
    REQUIRE(owner.remove<position>(value));
    REQUIRE(owner.destroy(value));
    const auto structural = owner.structural_changes();
    REQUIRE(structural.size() >= structural_before + 2u);
    REQUIRE(structural[structural.size() - 2u].kind == structural_change_kind::component_removed);
    REQUIRE(structural.back().kind == structural_change_kind::entity_destroyed);
}

TEST_CASE("Command buffers resolve deferred entities deterministically")
{
    world owner;
    entity_command_buffer later({1, 2, 0});
    entity_command_buffer earlier({1, 1, 0});
    const deferred_entity created = earlier.create();
    earlier.add<position>(created, position{7.0f, 9.0f});

    std::vector<entity_command_buffer*> buffers{&later, &earlier};
    const command_flush_result result = entity_command_buffer::flush_ordered(owner, buffers);
    REQUIRE(result.succeeded());
    REQUIRE(result.applied == 2);
    REQUIRE(owner.live_count() == 1);
    REQUIRE(std::as_const(owner).view<position>().entities().begin() !=
            std::as_const(owner).view<position>().entities().end());
}

TEST_CASE("Command buffers support default and explicit sort keys")
{
    entity_command_buffer default_buffer;
    const entity_command_buffer::sort_key default_key{};

    REQUIRE(default_buffer.key() == default_key);
    REQUIRE(default_buffer.id() != 0);

    const entity_command_buffer::sort_key requested_key{3, 7, 11};
    entity_command_buffer keyed_buffer(requested_key);

    REQUIRE(keyed_buffer.key() == requested_key);
    REQUIRE(keyed_buffer.id() != 0);
    REQUIRE(keyed_buffer.id() != default_buffer.id());
}

TEST_CASE("System scheduler orders write conflicts and permits commands")
{
    world owner;
    const entity value = owner.create();
    owner.emplace<position>(value);
    arc::jobs::job_system jobs(arc::jobs::job_system::single_threaded_config());
    system_scheduler scheduler;
    std::vector<int> order;
    deferred_entity created;

    REQUIRE(scheduler.add({.name = "move",
                           .components = {writes<position>()},
                           .execute = [&](system_context& context)
                           {
                               order.push_back(1);
                               context.write<position>(value)->x = 5.0f;
                           }}));
    REQUIRE(scheduler.add({.name = "observe",
                           .components = {reads<position>()},
                           .execute = [&](system_context& context)
                           {
                               order.push_back(2);
                               REQUIRE(context.read<position>(value)->x == 5.0f);
                               const deferred_entity made = context.commands().create();
                               created = made;
                               context.commands().add<velocity>(made, velocity{1.0f, 1.0f});
                           }}));

    const system_run_result result = scheduler.run(owner, jobs, 1.0f / 60.0f);
    REQUIRE(result.succeeded());
    REQUIRE(order == std::vector<int>{1, 2});
    REQUIRE(owner.live_count() == 2);
    REQUIRE(owner.has<velocity>(result.commands.resolve(created)));
}

TEST_CASE("System scheduler honors forward dependencies and validates declared access")
{
    world owner;
    const entity value = owner.create();
    owner.emplace<position>(value);
    arc::jobs::job_system jobs(arc::jobs::job_system::single_threaded_config());
    system_scheduler ordered;
    std::vector<int> order;

    REQUIRE(ordered.add({.name = "consumer",
                         .components = {reads<position>()},
                         .after = {"producer"},
                         .execute = [&](system_context& context)
                         {
                             order.push_back(2);
                             REQUIRE(context.read<position>(value)->x == 11.0f);
                         }}));
    REQUIRE(ordered.add({.name = "producer",
                         .components = {writes<position>()},
                         .execute = [&](system_context& context)
                         {
                             order.push_back(1);
                             context.write<position>(value)->x = 11.0f;
                         }}));
    REQUIRE(ordered.run(owner, jobs, 1.0f / 60.0f).succeeded());
    REQUIRE(order == std::vector<int>{1, 2});

    system_scheduler invalid;
    REQUIRE(invalid.add({.name = "undeclared",
                         .components = {reads<position>()},
                         .execute = [&](system_context& context) { (void)context.write<position>(value); }}));
    const auto result = invalid.run(owner, jobs, 1.0f / 60.0f);
    REQUIRE_FALSE(result.succeeded());
    REQUIRE(result.errors.size() == 1);
    REQUIRE(result.errors.front().system == "undeclared");
}

TEST_CASE("System schedules freeze after validation and reject impossible phase dependencies")
{
    system_scheduler valid;
    REQUIRE(valid.add({.name = "input", .phase = system_phase::input, .execute = [](system_context&) {}}));
    REQUIRE(valid.add(
        {.name = "movement", .phase = system_phase::movement, .after = {"input"}, .execute = [](system_context&) {}}));
    REQUIRE(valid.freeze().empty());
    REQUIRE(valid.frozen());
    REQUIRE_FALSE(valid.add({.name = "late", .execute = [](system_context&) {}}));
    REQUIRE_FALSE(valid.remove("input"));

    system_scheduler invalid;
    REQUIRE(invalid.add({.name = "future", .phase = system_phase::physics, .execute = [](system_context&) {}}));
    REQUIRE(invalid.add(
        {.name = "past", .phase = system_phase::movement, .after = {"future"}, .execute = [](system_context&) {}}));
    const auto errors = invalid.freeze();
    REQUIRE(errors.size() == 1);
    REQUIRE_FALSE(invalid.frozen());
}

TEST_CASE("Intrusive hierarchy traverses without snapshots")
{
    world owner;
    const entity root = owner.create();
    const entity first = owner.create();
    const entity second = owner.create();
    owner.emplace<hierarchy_component>(root);
    owner.emplace<hierarchy_component>(first);
    owner.emplace<hierarchy_component>(second);
    REQUIRE(reparent(owner, first, root));
    REQUIRE(reparent(owner, second, root));

    std::vector<entity> values;
    for (const entity child : children(owner, root))
        values.push_back(child);
    REQUIRE(values == std::vector<entity>{first, second});
    REQUIRE(is_descendant(owner, second, root));
}

TEST_CASE("Templates, prefab overrides, and regions expose stable contracts")
{
    entity_template value =
        entity_template_builder("Mover").component(position{2.0f, 3.0f}).component(velocity{1.0f, 0.0f}).build();
    world owner;
    entity_command_buffer commands;
    value.instantiate(commands);
    REQUIRE(commands.flush(owner).succeeded());
    REQUIRE(owner.view<position, velocity>().entities().begin() != owner.view<position, velocity>().entities().end());

    prefab_instance_component instance;
    prefab_override override_value{
        .key = {generate_entity_guid(), component_type<position>(), 1, prefab_override_kind::field},
        .value = {std::byte{1}}};
    REQUIRE(set_prefab_override(instance, override_value));
    REQUIRE(has_prefab_override(instance, override_value.key));
    REQUIRE(revert_prefab_override(instance, override_value.key));

    prefab_asset variant;
    variant.guid = generate_entity_guid();
    const prefab_reference direct_base{.guid = generate_entity_guid(), .path_hint = "prefabs/base.arcprefab"};
    REQUIRE(valid_prefab_base(variant, direct_base, {}));
    const std::array cyclic_ancestry{generate_entity_guid(), variant.guid};
    REQUIRE_FALSE(valid_prefab_base(variant, direct_base, cyclic_ancestry));
    REQUIRE_FALSE(
        valid_prefab_base(variant, prefab_reference{.guid = variant.guid, .path_hint = "prefabs/self.arcprefab"}, {}));

    world_partition partition;
    const world_region_id region{generate_entity_guid()};
    REQUIRE(partition.add_region(
        {.id = region, .name = "Main", .state = world_region_state::loaded, .always_loaded = true}));
    const entity region_entity = owner.create();
    REQUIRE(partition.assign(owner, region_entity, region));
}

TEST_CASE("Runtime template instances remap references and destroy independent subtrees")
{
    const entity_guid root_id{0x505245464142ull, 1};
    const entity_guid child_id{0x505245464142ull, 2};
    const entity_guid sibling_id{0x505245464142ull, 3};
    const auto asset = std::make_shared<const std::vector<int>>(std::initializer_list<int>{3, 5, 8});
    const std::array references{child_id, sibling_id};
    const entity_template source =
        entity_template_builder("Independent")
            .id(root_id)
            .component(position{1, 2})
            .component(prefab_resource{asset})
            .component_with_references<prefab_links>(references, [](std::span<const entity> values)
                                                     { return prefab_links{values[0], values[1]}; })
            .child(entity_template_builder("Child").id(child_id).component(position{3, 4}).build())
            .child(entity_template_builder("Sibling").id(sibling_id).component(position{5, 6}).build())
            .build();
    world owner;
    const entity parent = owner.create();
    entity_command_buffer commands;
    const auto first = source.instantiate_instance(commands, parent);
    const auto second = source.instantiate_instance(commands, parent);
    commands.patch<position>(first.root, [](position& value) { value.x = 11; });
    commands.patch<position>(second.root, [](position& value) { value.x = 22; });
    const auto spawned = commands.flush(owner);
    REQUIRE(spawned.succeeded());
    const entity first_root = spawned.resolve(first.root);
    const entity second_root = spawned.resolve(second.root);
    const entity first_child = spawned.resolve(first.find(child_id));
    const entity second_child = spawned.resolve(second.find(child_id));
    const auto& read = std::as_const(owner);
    REQUIRE(read.get<position>(first_root).x == 11);
    REQUIRE(read.get<position>(second_root).x == 22);
    REQUIRE(read.get<prefab_links>(first_root).child == first_child);
    REQUIRE(read.get<prefab_links>(second_root).child == second_child);
    REQUIRE(read.get<prefab_links>(first_root).sibling == spawned.resolve(first.find(sibling_id)));
    REQUIRE(first_child != second_child);
    REQUIRE(read.get<hierarchy_component>(parent).child_count == 2);
    REQUIRE(read.get<hierarchy_component>(first_child).parent == first_root);
    REQUIRE(read.get<prefab_resource>(first_root).asset.get() == asset.get());
    REQUIRE(read.get<prefab_resource>(second_root).asset.get() == asset.get());
    commands.destroy_hierarchy(first_root);
    REQUIRE(commands.flush(owner).succeeded());
    REQUIRE_FALSE(owner.alive(first_root));
    REQUIRE_FALSE(owner.alive(first_child));
    REQUIRE(owner.alive(second_root));
    REQUIRE(owner.alive(second_child));
    REQUIRE(read.get<hierarchy_component>(parent).first_child == second_root);
    REQUIRE(read.get<hierarchy_component>(parent).child_count == 1);
    REQUIRE(read.get<hierarchy_component>(second_root).previous_sibling == entity{});
    const auto third = source.instantiate_instance(commands, parent);
    const auto respawned = commands.flush(owner);
    REQUIRE(respawned.succeeded());
    REQUIRE(read.get<position>(respawned.resolve(third.root)).x == 1);
    REQUIRE_FALSE(owner.alive(first_root));
    commands.patch<position>(first_root, [](position& value) { value.x = 99; });
    REQUIRE_FALSE(commands.flush(owner).succeeded());
    commands.destroy_hierarchy(parent);
    REQUIRE(commands.flush(owner).succeeded());
    REQUIRE(owner.live_count() == 0);
    REQUIRE(asset.use_count() == 2); // Caller and immutable template default.
}

TEST_CASE("Template validation and stale deferred references cannot target a later recording")
{
    world owner;
    entity_command_buffer commands;
    const entity_guid child_id{0x505245464142ull, 2};
    const std::array references{child_id};
    auto invalid = entity_template_builder()
                       .component_with_references<prefab_links>(references, [](std::span<const entity> values)
                                                                { return prefab_links{values[0], {}}; })
                       .build();
    REQUIRE_THROWS_AS(invalid.instantiate_instance(commands), std::invalid_argument);
    REQUIRE(commands.empty());
    invalid.children.push_back(entity_template_builder().id(child_id).build());
    invalid.children.push_back(entity_template_builder().id(child_id).build());
    REQUIRE_THROWS_AS(invalid.instantiate_instance(commands), std::invalid_argument);
    REQUIRE(commands.empty());
    const auto previous = commands.create();
    const auto first = commands.flush(owner);
    REQUIRE(first.succeeded());
    const auto replacement = commands.create();
    REQUIRE(previous != replacement);
    commands.add(previous, position{99, 99});
    const auto second = commands.flush(owner);
    REQUIRE_FALSE(second.succeeded());
    REQUIRE_FALSE(owner.has<position>(second.resolve(replacement)));
    REQUIRE_FALSE(owner.has<position>(first.resolve(previous)));
    const auto cancelled = commands.create();
    commands.clear();
    REQUIRE(commands.create() != cancelled);
}

TEST_CASE("Prefab spawn cycles retain bounded ECS resources after journal acknowledgement")
{
    arc::memory::memory_system memory;
    world owner(memory, 0x50524546);
    const auto asset = std::make_shared<const std::vector<int>>(std::initializer_list<int>{3, 5, 8});
    const auto source = entity_template_builder()
                            .component(prefab_resource{asset})
                            .child(entity_template_builder().component(position{1, 2}).build())
                            .build();
    entity_command_buffer commands;
    std::size_t resident_bytes{};
    std::size_t allocations{};
    entity stale;
    for (int cycle = 0; cycle < 256; ++cycle)
    {
        const auto first = source.instantiate(commands);
        const auto second = source.instantiate(commands);
        const auto spawned = commands.flush(owner);
        REQUIRE(spawned.succeeded());
        REQUIRE_FALSE(owner.alive(stale));
        REQUIRE(owner.live_count() == 4);
        REQUIRE(asset.use_count() == 4);
        stale = spawned.resolve(first);
        commands.destroy_hierarchy(stale);
        commands.destroy_hierarchy(spawned.resolve(second));
        REQUIRE(commands.flush(owner).succeeded());
        REQUIRE(owner.live_count() == 0);
        REQUIRE(asset.use_count() == 2);
        owner.discard_changes_through({owner.revision()});
        REQUIRE(owner.structural_changes().empty());
        REQUIRE(owner.changes_since<position>({}).begin() == owner.changes_since<position>({}).end());
        const auto snapshot = memory.snapshot();
        if (cycle == 0)
        {
            resident_bytes = snapshot.global_bytes_outstanding;
            allocations = snapshot.tracked_allocation_count;
        }
        else
        {
            REQUIRE(snapshot.global_bytes_outstanding == resident_bytes);
            REQUIRE(snapshot.tracked_allocation_count == allocations);
        }
    }
}

TEST_CASE("Journal retirement preserves unacknowledged events and current component revisions")
{
    world owner;
    const auto first = owner.create();
    owner.emplace<position>(first, position{1, 2});
    const change_cursor acknowledged{owner.revision()};
    const auto second = owner.create();
    owner.emplace<position>(second, position{3, 4});
    const auto current = owner.component_change_for(first, component_type<position>());
    owner.discard_changes_through(acknowledged);
    REQUIRE(owner.component_change_for(first, component_type<position>()).revision == current.revision);
    for (const auto& change : owner.structural_changes())
        REQUIRE(change.revision > acknowledged.revision);
    std::size_t retained{};
    for (const auto& change : owner.changes_since<position>({}))
    {
        REQUIRE(change.value == second);
        ++retained;
    }
    REQUIRE(retained == 1);
}

TEST_CASE("Repeated component updates retain bounded journals after every consumer acknowledges")
{
    std::size_t slow_interval{};
    SECTION("every frame")
    {
        slow_interval = 1;
    }
    SECTION("a slower consumer retains eight frames")
    {
        slow_interval = 8;
    }
    arc::memory::memory_system memory;
    world owner(memory, 0x4a4f5552);
    std::array<entity, 512> entities;
    for (auto& value : entities)
    {
        value = owner.create();
        owner.emplace<position>(value);
    }
    change_cursor fast{owner.revision()}, slow = fast;
    owner.discard_changes_through(slow);
    std::size_t resident_bytes{}, allocations{};
    for (std::size_t frame = 1; frame <= 256; ++frame)
    {
        for (const auto value : entities)
            owner.get<position>(value).x = static_cast<float>(frame);
        const change_cursor current{owner.revision()};
        const auto consume = [&](change_cursor cursor)
        {
            std::size_t count{};
            change_revision previous = cursor.revision;
            for (const auto change : owner.changes_since<position>(cursor))
            {
                REQUIRE(change.revision > previous);
                previous = change.revision;
                ++count;
            }
            REQUIRE(previous == current.revision);
            return count;
        };
        REQUIRE(consume(fast) == entities.size());
        fast = current;
        if (frame % slow_interval == 0)
        {
            // A fast reader does not consume or expire another reader's events.
            REQUIRE(consume(slow) == entities.size() * slow_interval);
            slow = current;
        }
        owner.discard_changes_through({std::min(fast.revision, slow.revision)});
        REQUIRE(owner.component_change_for(entities.back(), component_type<position>()).revision == current.revision);
        const auto snapshot = memory.snapshot();
        if (frame == slow_interval)
        {
            resident_bytes = snapshot.global_bytes_outstanding;
            allocations = snapshot.tracked_allocation_count;
        }
        else if (frame > slow_interval)
        {
            REQUIRE(snapshot.global_bytes_outstanding == resident_bytes);
            REQUIRE(snapshot.tracked_allocation_count == allocations);
        }
    }
    REQUIRE(owner.changes_since<position>({}).begin() == owner.changes_since<position>({}).end());
    REQUIRE(std::as_const(owner).get<position>(entities.back()).x == 256.0F);
}

TEST_CASE("Hierarchy destruction rejects stale and cyclic links before mutating live entities")
{
    world owner;
    const auto root = owner.create();
    const auto child = owner.create();
    REQUIRE(reparent(owner, child, root));
    SECTION("stale child after a direct entity destruction")
    {
        REQUIRE(owner.destroy(child));
        REQUIRE_FALSE(destroy_hierarchy(owner, root));
        REQUIRE(owner.alive(root));
        REQUIRE(owner.live_count() == 1);
    }
    SECTION("sibling cycle")
    {
        owner.get<hierarchy_component>(child).next_sibling = child;
        REQUIRE_FALSE(destroy_hierarchy(owner, root));
        REQUIRE(owner.live_count() == 2);
    }
    SECTION("parent and child cycle")
    {
        owner.get<hierarchy_component>(root).parent = child;
        auto& links = owner.get<hierarchy_component>(child);
        links.first_child = root;
        links.child_count = 1;
        REQUIRE_FALSE(destroy_hierarchy(owner, root));
        REQUIRE(owner.live_count() == 2);
    }
}
