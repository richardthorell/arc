# VFX foundation and CPU mesh particles

`<arc/vfx/cpu_particles.h>` provides a deterministic, event-driven CPU burst
emitter. Configure a maximum particle count and per-call spawn limit before
playback. `burst()` admits only the available capacity; `step()` integrates
constant acceleration and retires particles at their lifetime. Particle storage
does not grow during simulation. Reset clears particles, retains storage, and
restores the configured random seed.

Local-space particles follow the emitter origin; world-space particles retain
their birth origin. Invalid time/origin/configuration requests preserve current
state. This implementation always runs on the CPU and requires no GPU simulation
capabilities. Automatic spawn-rate/looping policy remains caller-owned.

`<arc/scene/mesh_particles.h>` adapts this simulation to normal mesh rendering.
Create a bounded pool from a hydrated scene mesh prototype at an exclusive world
boundary. It shares immutable mesh/material handles and updates ordinary scene
transforms and visibility, so existing culling, instancing and Vulkan mesh draws
apply without a new backend API. If hydration follows world installation, call
`allocate()` before scheduling and `bind()` after hydration; binding only updates
existing components and is safe in an exclusive scheduled system. Synchronize before extraction. Destroy the pool
while its owning world still exists, before releasing the borrowed renderer
resources. A runtime world's `on_stop` callback is a suitable cleanup boundary.

This fallback uses opaque mesh particles with lifetime-based size reduction.
Billboard blending, GPU simulation, authored effect graphs, collision and large
particle workloads remain separate work.
