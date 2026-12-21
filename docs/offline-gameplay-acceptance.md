# Offline gameplay acceptance

This batch covers DATA-1 and PLAY-1/2/3 from the revised offline milestone.
The lanes share the [installed SDK fixture](offline-client-acceptance.md), while
their deterministic tests run independently. See the
[milestone status](offline-milestone-status.md) for completion tracking.

## Public APIs and scope

| Lane | API | Behavior and limits |
|---|---|---|
| DATA-1 | `<arc/persistence/data_asset.h>` | `.arcdata` stores one reflected project definition, retaining component schema versions, stable field IDs and existing migration codecs. Required dependencies use asset GUIDs. Optional dependencies are rejected in format version 1. |
| PLAY-1 | `<arc/ecs/template.h>`, `<arc/ecs/command_buffer.h>` | `instantiate_instance` returns the deferred root and source-ID mapping. `component_with_references` resolves child references within each instance. Deferred patches give independent mutable values; `destroy_hierarchy` removes an instance safely. These are runtime C++ templates; loading an authored `.arcprefab` archive into a runtime template is separate work. |
| PLAY-2 | `<arc/project/runtime_content_service.h>`, `<arc/project/runtime_render_control.h>` | Project code reads verified cooked artifacts by GUID and applies per-entity numeric material overrides. Mesh visibility uses the existing component. Material instances retain shared cooked materials and are retired on reset, entity destruction or world detachment. Content reads are synchronous; load definitions during activation. |
| PLAY-3 | `<arc/scene/query.h>`, `<arc/navigation/static_navigation.h>` | Filtered radius queries use conservative world bounds. Directional queries reuse raycasting. Static navigation routes upright agents on a finite flat XZ surface around axis-aligned blockers, applying radius, height and layer clearance. |

The native editor exports an Inspector-authored project component through
`save_project_component_data_asset` in `<arc/editor/data_asset_document.h>`.
It preserves typed references and existing asset identity without changing the
selected scene entity. Document-level scene dependencies survive load/save;
entity-owned renderer bindings continue to be rebuilt from current components.
This exercises native Inspector commands and authoring APIs. A standalone
Electron data editor is outside this batch.

Runtime services are borrowed only for the active session. Project systems use
declared access, existing fixed phases and deferred structural commands; teardown
callbacks belong to the owning world. Material control covers numeric parameters,
with ordinary failure when a world has no attached renderer. Texture replacement
and material graph authoring are outside this API.

Static navigation is intended for small layouts: its visibility graph uses
O(B) scratch storage and O(B³) work for B blockers. It does not add a terrain
product, navmesh builder, dynamic avoidance or rigid-body backend. Scene queries
remain linear scans; the fixture records scaling before choosing an index.

## Evidence method

The external project compiles against the installed SDK, cooks its saved scene
and dependency closure, and launches from a relocated package with sanitized
discovery paths. Its acceptance headers exercise:

- **Data:** Inspector value 37 exported as a typed definition, source rename,
  GUID-based packaged loading, and missing/wrong-type rejection. Persistence
  tests additionally cover migration, dependency inclusion, malformed schemas,
  manager rename and loading after source/cache removal.
- **Prefabs:** two independent root/child instances with distinct overrides,
  remapped child handles, shared mesh/material handles and immutable definitions.
  A tracked stress world runs 256 cycles, destroys one instance while retaining
  the other, rejects stale handles and checks resident allocation stability.
- **Services:** deferred creation observed at the next phase, visibility changes,
  independent material parameters, reset to the original material, and matching
  lifecycle installation/stop counts through repeated packaged restarts.
- **Queries/navigation:** 256, 2,048 and 8,192 moving bounds, each with 64 radius
  and 64 directional queries checked against independent reference calculations.
  Sixty-four agents follow static routes around three blockers; every movement
  step checks clearance. A narrow passage accepts one radius and rejects a
  larger agent. Logs report update, query and route timings without a universal
  performance threshold.

The GPU `--render` lane also retains the existing UI/interaction captures and
repeated scene restarts. Numeric material/visibility acceptance checks service
state and renderer integration; it does not introduce a new approved image
baseline for every parameter edit.

## Validation

Validated on Windows x64/Vulkan RelWithDebInfo using clean SDK commit
`9fdfeee4793b5a56d19c64cb06351642bc43b910` (MSVC 19.44.35222.0).
Evidence is retained locally in `out/build/offline-gameplay-9fdfeee4-run2/`.
The final fixture uses the SDK's existing `ARC::navigation` CMake target.

- Default build and all **1,008 CTest tests** passed. Two cooker checks were
  rerun successfully after supplying the pinned Slang compiler to CTest.
- **140 Python tooling tests** and dependency-policy checks passed.
- The full native editor run exercised **189 cases**. It exposed a malformed
  test entity and a repeated-reload DLL staging collision; both were fixed.
  All **39 affected project/Play/dependency cases (478 assertions)** then passed,
  including stopped and active Play reload; the initial run had passed 187 of
  189 cases. Staged filenames now advance independently of authored module
  generation numbers.
- The installed-SDK external project built, authored Inspector value 37, saved
  and reopened scene value 73, and reported value 63 in two editor Play sessions.
  After renaming the definition source it cooked, packaged and loaded value 37
  by GUID from the relocated client.
- The CPU bootstrap and **14 rendered sessions** passed the prefab, query,
  navigation and service checks. Installation/stop counts matched, material
  instances retired, and all **28 retained UI/interaction captures** passed.
  The existing renderer restart report retained two materials, two textures and
  two geometry resources. The tracked prefab stress world stabilized at 89,368
  resident bytes and returned to zero live entities after 256 cycles.

See [query/navigation measurements](static-navigation-and-queries.md) for the
recorded CPU baseline. No build ran concurrently with those measurements.
Cooker checks require Slang 2026.14.1 on `PATH` or through
`ARC_SLANGC_EXECUTABLE`.

```powershell
cmake --preset default
cmake --build --preset default --parallel
ctest --preset default --output-on-failure
python -m unittest discover -s tools/tests -p "test_*.py"

cmake --preset editor-vulkan
cmake --build --preset editor-vulkan --target arc-development-sdk arc_offline_editor_acceptance arc_editor_host_tests --parallel
python tools/offline_client_acceptance.py --sdk out/build/editor-vulkan/development-sdk/RelWithDebInfo --editor-host out/build/editor-vulkan/editor/native/tests/RelWithDebInfo/arc_offline_editor_acceptance.exe --generator "Visual Studio 17 2022" --render --timeout 300 --artifacts out/build/offline-gameplay-results
```

Keep the resulting `result.json`, SDK build manifest, native driver output,
relocated client output, spatial timings and rendered captures together. A
successful bootstrap without `--render` establishes CPU acceptance only;
it does not establish visible material changes or GPU restart behavior.
