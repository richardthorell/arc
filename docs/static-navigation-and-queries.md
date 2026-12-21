# Static navigation and gameplay queries

The public scene query API in `<arc/scene/query.h>` provides filtered raycasts,
axis-aligned overlaps and sweeps, and `overlap_scene_radius`. Radius queries test
spheres against conservative transformed entity bounds. They include tangency,
reject non-finite inputs and negative radii, and share the existing inactive,
hidden and ignored-entity filters. Results follow ECS iteration order; projects
that need a gameplay ordering should sort explicitly. These are scene queries,
not rigid-body collision contacts.

`<arc/navigation/static_navigation.h>` adds `find_path` for a finite flat XZ
surface and project-supplied static axis-aligned blockers. The input surface owns
no geometry: its blocker span must remain valid for the synchronous call. Results
own their waypoint storage and do not retain references to the inputs.

The upright agent's radius shrinks the surface boundary and expands blocker
rectangles conservatively. Its height and layer mask determine relevant blockers.
The start and goal must be on the surface elevation and outside blocked interiors.
Tangency at the clearance boundary is permitted. The solver returns `unreachable`
for invalid input or disconnected destinations. With `allow_partial_path`, a
reachable route longer than `max_path_length` is truncated and marked `partial`;
unreachable goals do not produce a guessed partial route.

This first solver builds a deterministic visibility graph per request, evaluating
edges on demand with O(B) scratch memory and O(B³) worst-case work for B blockers.
It suits small static layouts and permits project-level route caching. It does
not implement slopes, steps, dynamic avoidance, navigation mesh generation or
terrain tile streaming. Future terrain navigation remains an independently
derived product of the unified terrain system described in
[the terrain roadmap](terrain-roadmap.md).

## Acceptance and measurements

`arc-navigation-static-tests` covers routing around and through overlapping
blockers, radius clearance, a narrow corridor, height and layer filtering,
unreachable/invalid endpoints, path-length limits and deterministic repeat calls.
It independently samples complete routes against the original obstacle bounds.
Scene tests exercise radius tangency, spherical rather than cubic distance,
filters, deletion, cached/scaled world transforms and finite-radius overflow.

The external offline fixture's `SpatialAcceptance.h` builds separate query worlds
containing 256, 2,048 and 8,192 moving entities. For each size it updates all entities
over eight ticks and checks 64 radius and 64 directional queries against project
reference geometry. Radius references use distance to translation-only boxes;
ray references intersect the six faces rather than calling ARC's slab helper.
Filter expectations are computed from project records. Timings separately report
entity updates and query calls; reference calculations are outside those timers.
The fixture also routes 64 agents around three static blockers, moves each along
its waypoints at a fixed tick, checks clearance throughout and rejects a corridor
that is too narrow for a larger agent.

These are reproducible CPU baselines, with no hardware-dependent pass threshold.
They deliberately retain the existing linear scene traversal so a spatial index
can be chosen using representative game distributions, query frequency, update
cost and recorded hardware. They do not establish a frame budget or complete the
broader physics/navigation roadmap tickets.

The clean `9fdfeee4` SDK run on Windows x64 RelWithDebInfo recorded the following
totals on an Intel Core i7-6700K (MSVC 19.44.35222.0). No build ran concurrently.
Each row includes eight full entity updates, 64 radius queries and 64 ray queries;
query columns exclude the independent reference calculations.

| Entities | Updates, total ms | Radius queries, total ms | Ray queries, total ms |
|---|---:|---:|---:|
| 256 | 0.1254 | 3.8673 | 3.5094 |
| 2,048 | 1.2266 | 31.0856 | 28.0133 |
| 8,192 | 4.7597 | 130.8530 | 122.5920 |

Routing 64 agents around three blockers took 0.3819 ms in total. They completed
640 movement ticks with radius 0.5 clearance; the wider-agent corridor query
reported unreachable. These measurements show the cost of the current linear
queries and provide a baseline for choosing an index; they are not frame budgets.
Raw output is in `out/build/offline-gameplay-9fdfeee4-run2/relocated/stdout.txt`.
