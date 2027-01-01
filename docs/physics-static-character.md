# Static collision and capsule characters

ARC's `arc-physics` library implements `physics::backend` and `physics::world`
with Jolt 5.6.0. Public headers contain ARC types. A world retains backend
initialization, so destroying its factory does not invalidate bodies. Handles
are unique across worlds and are never recycled. Serialize all world operations,
including reads and destruction; ownership may transfer between threads while
the world is idle.

`project::runtime_physics_service` attaches authored `StaticCollider` and
`CharacterController` components before a runtime world starts. The packaged
bootstrap and editor Play use this service. Its `arc.physics.step` system runs
in the physics phase with exclusive world access, after movement and before
abilities, AI, replication and presentation. It may execute on any worker and
does not depend on the application's main thread pumping jobs when the editor
advances the runtime from its viewport thread. Jolt uses its single-thread job
implementation; the ARC scheduler owns ordering. Parallel solver jobs are not
enabled.

The solver uses 60 Hz fixed steps, at most eight per call, and reports dropped
elapsed time and presentation interpolation. Character states contain previous
and current feet positions; cameras interpolate those positions. Input contains
horizontal velocity in meters/second and a latched jump request. Pause and focus
loss clear input. Teleport clears velocity, pending jump and interpolation
history; an overlapping destination is rejected without changing the accepted
pose. Jump, ground snapping, sliding, slopes and stairs are solver operations.

Static shapes are loaded once per asset per attachment and scaled into the body
geometry. Boxes and meshes support nonuniform and mirrored scale; spheres and
capsules require uniform scale. Sheared or singular transforms are rejected.
Character capsules remain upright and require unit world scale. Parent transforms
are resolved when reading and publishing positions.

Static collision is immutable while attached. Changes to static geometry or
new controller components require world recreation. Removing an entity or
disabling/removing its component retires its binding on the next physics update.
World stop releases the solver immediately and invalidates outstanding transform
holds. Holds suspend only the selected character, preserve its accepted position,
and resume with cleared velocity. Static-body edits remain outside the hold API.

## Collision assets

Author `.arccollision` files with version 1 and one geometry kind:

```json
{"version":1,"kind":"box","halfExtents":[2,0.5,2]}
```

Other kinds are `sphere` (`radius`), `capsule` (`radius`, `halfHeight`), and
`mesh` (`vertices` as XYZ arrays, `indices` as triangle triples). Dimensions are
meters. Static meshes should be simplified collision geometry. Invalid values,
indices and unsupported versions fail cooking. The normal asset cooker emits
canonical `ARC_COLLISION_1` data under the collision artifact schema. Packages
load this data by GUID, without source paths or Jolt-specific serialized objects.
Editor Play uses the same cooker/decoder on the registered authoring source.

The SDK exports the existing `ARC::physics` target and supports
`find_package(ARC CONFIG REQUIRED COMPONENTS Physics)`. Jolt's static archive and
license are included in the SDK; Jolt headers are not part of ARC's public API.
The installed-SDK smoke fixture relocates the SDK, links an external executable,
and grounds a character after releasing its backend factory.

## Remaining scope

Dynamic bodies, constraints, public contacts/triggers, collision layers and scene
queries are not implemented by this milestone. Characters do not collide with
other characters. Runtime snapshot/rollback of solver state and parallel Jolt
jobs remain future work. These limitations keep #592–#596 partially or entirely
open; static characters do not complete those broader tickets. End-to-end Live
Play latency acceptance remains part of #1199.
