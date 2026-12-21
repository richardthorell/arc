# ARC ECS

`arc-ecs` is ARC's backend-neutral entity/component foundation. Include it with:

```cpp
#include <arc/ecs/ecs.h>
```

The module owns stable entity and component identities, stable-address paged
pools, prepared allocation-free queries, independent change cursors,
deterministic structural command buffers, access-aware system scheduling,
intrusive hierarchy, entity templates, prefab metadata, archive and replication
visitors, and initial world-partition contracts.

Scene-specific components remain in `arc-scene`. Scene-facing APIs use
`arc::ecs::world`, `arc::ecs::entity`, and `arc::ecs::entity_guid` directly;
the obsolete scene compatibility aliases have been removed.

Reflected scene component IDs and editor field metadata originate in
`engine/scene/schema/components.arccomponents.json`. CMake runs
`tools/ecs_codegen.py` and fails verification when the checked-in TypeScript
metadata is stale. Stable schema IDs are persistence contracts and must not be
derived from C++ type or field names.

Prepared queries must be registered before a hot execution path:

```cpp
world.prepare_typed_query<
    query_read<transform>,
    query_optional<velocity>,
    query_exclude<disabled>>();

for (entity value : world.query<
         query_read<transform>,
         query_optional<velocity>,
         query_exclude<disabled>>())
{
    // Query creation and iteration perform no allocation after preparation.
}
```

Systems declare component access up front. Independent read-only work may
overlap; write hazards, explicit dependencies, and phase boundaries form the
execution DAG. Structural changes produced while systems run must go through
the system's `entity_command_buffer` and become visible at synchronization
points.

Runtime prefab construction uses `entity_template`. Give referenced nodes stable
local GUIDs with `entity_template_builder::id`, and construct components that
refer to children with `component_with_references`. `instantiate_instance`
records all creations before resolving each instance's references and hierarchy.
Apply per-instance overrides through `commands.patch`, then resolve retained
entity handles with `command_flush_result::resolve`. Immutable asset handles in
component defaults stay shared. The runtime template API does not read editor
prefab archives or apply editor prefab variants.

Use `entity_command_buffer::destroy_hierarchy` to remove an instance subtree and
repair its parent's sibling links at a phase boundary. Both retained entity
handles and deferred handles are generation checked; a deferred handle belongs
to one recording and cannot be reused after flush or clear.

Change journals retain entries until explicitly acknowledged. At a synchronization
point, `world::discard_changes_through` retires entries through the minimum cursor
acknowledged by **all** consumers, keeping storage capacity for subsequent frames.
Do not retire entries based on only one consumer's cursor. Retiring journals does
not change current component revisions and invalidates outstanding journal ranges.
