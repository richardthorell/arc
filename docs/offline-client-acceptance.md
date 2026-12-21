# Offline client SDK acceptance

This covers the external-project and initial visual acceptance of the revised
offline engine milestone. See the [milestone status](offline-milestone-status.md)
for completed areas and remaining work. Multiplayer, dedicated-server and
dual-role work is deferred.

The same external project also exercises typed data assets, runtime prefab
instances, public runtime services and static navigation. Their API scope,
acceptance checks and measurements are documented in
[offline gameplay acceptance](offline-gameplay-acceptance.md).

## Installed SDK fixture (LOCAL-1)

`tools/offline_client_acceptance.py` creates a temporary Blank 3D project outside
the checkout. The project builds an Editor DLL and Windows Vulkan client using
only installed public SDK headers, libraries, templates and tools. Shared fixture
code is linked into both. The complete saved scene is cooked and packaged, then
launched from a relocated directory with sanitized runtime discovery paths.
The offline client uses the ordinary packaged entry, with Live Play disabled.

Each SDK configuration installs `share/arc/sdk/<configuration>/build-manifest.json`.
The acceptance result records its engine version, source commit, dirty-source
flag, compiler, architecture, generator and configuration. A local run with
uncommitted changes is explicitly marked dirty, not a reproducible release.

From a Developer PowerShell with Python 3, CMake and the Vulkan shader tools:

```powershell
cmake --preset editor-vulkan
cmake --build --preset editor-vulkan --target arc-development-sdk arc_offline_editor_acceptance --parallel
python tools/offline_client_acceptance.py --sdk out/build/editor-vulkan/development-sdk/RelWithDebInfo --editor-host out/build/editor-vulkan/editor/native/tests/RelWithDebInfo/arc_offline_editor_acceptance.exe --generator "Visual Studio 17 2022" --artifacts out/offline-client-results
```

Ninja CI uses the corresponding single-configuration output paths. The Shipping
lane uses `--configuration Shipping` and a separately built cooker via `--cooker`.
The driver requires `BUILD_TESTING=ON`; it is test tooling, not a game dependency.

## Project data and fixed-step parity (LOCAL-2)

The native Inspector/Play driver opens the external module and saved startup
scene, creates a project component, sets its numeric property to 73 through the
Inspector command path, saves and reopens it. Two separate editor Play sessions
each execute one fixed tick, report the actual stored value 63, and leave the
authoring value at 73. The same shared C++ fixture function is invoked by the
editor ABI adapter and packaged ECS adapter. After cooking, the relocated client
executes one fixed tick and must also report 63.

`arc::scene::runtime_scene_registry` supplies explicit project component
metadata, factories and migrations to `materialize_cooked_scene`. Generated
reflection headers provide `generated::register_scene_components(registry)`;
new Blank 3D projects register these types automatically. Existing projects can
call that helper and pass the registry to the new loader overload. The original
built-in-only overload remains available.

Project records preserved by the cooker are resolved using registered stable
type IDs. Known stable field IDs take precedence over names; fields authored
without schema metadata bind by canonical name. Renaming such authored fields
requires an explicit project migration. Registries cannot override engine
schemas. Unsupported versions, fields, absent factories and failed migrations
leave no newly created entities or renderer bindings. Tests cover additive
migration, stable IDs, unsupported schemas and rollback.

The cooker recognizes the Inspector's `_arcFieldIds` metadata without loading
the project DLL and retains those IDs across JSON and binary conversion. Its
document processor generation is bumped to invalidate older cached artifacts.
Reflected float/vector fields accept numeric integer tokens from JSON while
rejecting nonnumeric values and float overflow.

The Shipping lane lacks an editor host and authors the same numeric fixture
through an external tool linked to the SDK's public persistence API. The normal
document writer updates its integrity metadata before cooking; its result
explicitly records that Inspector/Play was not run.
The Development lane covers the native Inspector command path, not Electron
pointer interaction.

## Build and Play (LOCAL-3)

Standalone Play selects the existing compatible Development profile, runs the
incremental Build workflow, and then resolves its publication. It captures the
unsaved authoring baseline after the build. Preparation has a single owner;
Stop cancels only its build, prevents a late launch and waits for cleanup.
Failure never launches a retained older publication. Baseline activation failure
also stops an already launched process. Profile selection, Shipping exclusions
and local viewport Play are unchanged.

The optional GPU extension of `windowsDevelopmentBuild.smoke.test.ts` exercises
the real installed-SDK Build, native unsaved scene capture, private cook,
publication, authenticated launch/attach, baseline activation, and Stop. It
compares the first presented frame of the saved scene with two unsaved-transform
launches, verifies the actual rendered object's pixels and position, and keeps
the source scene unchanged. See [Windows Development builds](windows-development-builds.md)
for the environment settings. This uses native authoring commands and editor
services; it does not claim Electron mouse/toolbar automation.

## Scene lifetime (LOCAL-4)

`packaged_runtime_session::load_scene(world, asset)` replaces one managed scene
world, and `restart_scene(world)` reloads its original cooked asset. Both run at
a host frame boundary. They retain the process, window, mounted catalog and
process services. Multiple startup worlds remain supported; replacing one does
not remove the others. The returned world ID replaces the old ID.

Gameplay systems request the same operation through the runtime service:

```cpp
#include <arc/project/runtime_scene_control.h>

auto* scenes = static_cast<arc::project::runtime_scene_control*>(
    context.services()->find_service(arc::project::runtime_scene_control_id));
const auto request = scenes->restart({context.world_id()});
```

Only one request can be pending or executing; a zero ID means the request was
not accepted. The next host advance processes it, including while paused.
`last_result()` reports the request ID, replacement world ID or a recoverable
error. Scene reads, materialization, system schedule validation, activation and
presenter preparation finish before the old world is stopped. Failed preparation
destroys the candidate and retains the current scene. Replacement is currently
restricted to offline packaged sessions, without an active Live Play baseline.

Install project systems in `materialize_scene`. The optional `activate_scene`
registration runs after the world's systems start and before its first frame;
it receives the shared runtime for input and service access. Register jobs with
`world.track_job()` and cleanup for input contexts/subscriptions with
`world.on_stop()`. Stop requests cancellation and joins tracked jobs, then runs
cleanup once in reverse order while entities and services still exist. Cleanup
callbacks must not throw or register more work. Use a unique input context name
per world, and `input_player::remove_context()` to release it. Process services
remain alive; their scene subscriptions must participate in this explicit scope.

Retained entity references should use `framework::runtime_entity`, which pairs
the world ID with its world-local ECS handle. `worlds().alive(reference)` rejects
references to a replaced world even if the new ECS reuses the same entity index.
Old world snapshots are released on destruction.

The Windows presenter stages replacement resources and rebinds before the next
draw. Teardown releases meshes, textures, materials, GPU Scene instances and
temporal camera history. Material destruction uses deferred Vulkan retirement
for in-flight consumers. This is scene replacement, not the asynchronous bundle
mount/prefetch/unload system described by issue #992.

## Packaged GPU acceptance (GFX-1)

Add `--render --timeout 180` to the external SDK acceptance command to run the
opt-in `--ci-scene-smoke` client path. It captures color and object IDs, requires
visible imported geometry, moves that mesh and checks both color and geometry changes,
restarts the scene twelve times in the same runtime, and verifies a rendered
960×540 frame after minimizing, restoring and resizing the window. PPM frames
and a separate GPU result are retained under `rendered/captures/`. Ordinary
launches do not run the smoke driver. Automated scene smoke keeps running on
focus loss, so using another desktop application cannot stall the test; it still
checks suspension on minimize. Normal client launches retain focus-loss pause.
This check requires a Vulkan-capable
Windows desktop and is separate from the portable CPU tests.

The fixture generates a small binary glTF box, checker texture, lit material and
tinted material instance as source assets. The SDK's normal authoring, import,
cook and package paths include these alongside the Blank 3D camera and lit floor.
The capture identifies the imported entity by persistent GUID and requires its
own visible object-ID pixels and color variation, so the floor cannot satisfy
the imported-mesh check. `importedMaterialInstanceVerified` records that result.
No binary art is committed to the repository.

Fresh imports also exercise asset dependency publication. An import waiting for
I/O can execute another import cooperatively; blocking the nested import on its
outer dependency caused shutdown to hang. Publication now uses a child job with
explicit prerequisites, and pending dependency edges reject cold import cycles.
Ready resident dependencies are reused, so another dependent cannot restart them
between prerequisite completion and publication. Stale sources and explicit
reimport requests still produce new generations. Regression tests cover reuse,
source refresh, the single-worker interleaving and a dependency cycle.

The native swapchain keeps its frame fence signaled through command recording,
then resets it immediately before submission. Lazy graph resource initialization
can wait on frame fences; resetting earlier caused the packaged fixture's first
frame to deadlock. The GPU acceptance exercises this path on a fresh process as
well as after scene replacement and viewport resizing.

## Runtime camera acceptance (GFX-2)

The external client now selects a project-created camera, changes its pose and
projection, verifies zoom, and round-trips points and rays through both perspective
and orthographic projections. It checks landscape/portrait aspect, viewport
offsets, DPI and behind-camera points using installed public C++ SDK interfaces.
`runtimeCameraApiVerified` records the relocated CPU result.

The fixture leaves the moved orthographic camera selected for rendering. The GPU
smoke checks that the imported object's world origin projects into its actual
object-ID pixel coverage on every capture, including after twelve scene restarts
and resize. `cameraProjectionPixelsVerified` in the acceptance result and
`cameraProjectionVerified` in the capture report record this separate check.
The project camera policy lives in the fixture, not the engine host.

See [runtime cameras](runtime-camera.md) for the coordinate/depth conventions,
parent-transform requirements and scheduler access rules. Deterministic scene
tests also check renderer parity, clipping, invalid inputs and ray-to-entity
queries. The Editor module C ABI has not been extended with camera components.

## Pointer actions and ownership (INPUT-1)

The relocated client runs a deterministic public-SDK input driver against its
cooked scene. It projects the imported object's position, dispatches physical
pointer events through `framework::runtime`, constructs a world ray in a fixed
gameplay system and selects the object with a conservative bounds query. The
fixture supplies the generated box's known bounds during scene setup, before
graphics resource creation. A second click misses the selectable object and
returns the expected ground-plane position. The camera viewport has an offset
and DPI scale 2.

The driver checks zero-tick frames, multiple catch-up ticks, two complete clicks
between ticks, pending-action cancellation on focus loss, held-state reset,
UI-consumed clicks and UI routing while paused. Five world actions and two UI
actions must be observed, with no replay on catch-up or resume. The same driver
runs on every scene materialization in the GPU restart acceptance. The result
records `pointerActionsAndOwnershipVerified`.

This is deterministic event injection in the external packaged client, not OS
pointer automation or rendered UI. No private host IPC or renderer objects are
used. Framework tests additionally cover phase/world fan-out, presentation
delivery, repeat/release ownership, scoped callback rollback and shutdown.
See [runtime input](runtime-input.md) for the routing and coordinate contracts.

The Windows RelWithDebInfo acceptance passed against clean SDK commit
`2d750f3c`, including Inspector/save/reopen, two Play sessions, relocated CPU
input checks and twelve Vulkan scene restarts with stable resource counts and
resize/minimize/restore. Local evidence is under
`out/build/offline-input-2d750f3c/`; the final standard build passed all 981 CTests.

## Runtime drawing (UI-1)

The external project's runtime installs transient scene canvases through public
SDK APIs. It rasterizes an original embedded BDF fixture font with FreeType,
draws a colored panel, clipped bar, overlapping quads, a four-color icon,
1×/2× text, 64 repeated labels and a label anchored above the imported box.
The font and icon bytes travel inside the project binary, without OS fonts,
Electron or external files at runtime.

With `--render`, `offline_ui_acceptance.py` checks all fifteen color captures:
glyph coverage, scaled coverage, exact clip boundaries, painter order, icon
quadrants, repeated-label consistency and world-label movement/reset/resize.
The backend reports **five UI draws, 1284 vertices and three resident images**
on every capture, including twelve scene restarts. `ui-result.json` records
these checks; the main result records `runtimeUiPixelsAndBatchingVerified`.
The package also includes hashed FreeType attribution under `Notices/`.

Windows RelWithDebInfo acceptance passed against clean SDK commit `0b0cbb6c`,
including native Inspector/save/reopen, two editor Play sessions, relocated CPU
checks and the complete Vulkan capture sequence. Local evidence is under
`out/build/offline-ui-0b0cbb6c/`. See [runtime UI](runtime-ui.md) for the public
API, resource lifetime, scaling and text limitations. This earlier run
demonstrates drawing; the following acceptance adds interaction.

## Runtime interaction and world feedback (UI-2 / GFX-3)

Clean installed SDK `41088e2a` passed the complete external fixture on Windows
x64/Vulkan RelWithDebInfo, including native Inspector/save/reopen, two Play
sessions, relocated CPU bootstrap and **28 GPU captures**. Local artifacts are
under `out/build/offline-ui-feedback-41088e2a/`; the result records
`interactiveHudAndWorldFeedbackVerified`. No engine checkout or private headers
are used by the generated project.

The first fifteen captures retain the drawing/movement/twelve-restart/window
recovery checks. An optional `captures/input.txt` script then sends Win32
messages through the normal client window procedure. The host explicitly
advances one fixed-step interval at each scripted capture boundary, so a fast
frame cannot miss pending input; a paused runtime still completes no fixed
ticks. This is injected window-message acceptance, not physical mouse automation.
Ordinary client launches never read this script.

The thirteen additional captures verify:

- Object selection draws a yellow bounds highlight and changes the numeric HUD
  and bar from 63 to 64; a ground click places a cyan ring and changes it to 65.
  Selecting again shows both indicators and value 66.
- Pressing Pause and dragging beyond the client surface retains OS capture;
  releasing there does not activate it or send a world action.
- Clicking Pause opens a modal screen. Outside clicks cannot affect the world,
  and simulation tick IDs remain unchanged across three captured paused frames.
- Focus loss and explicit OS capture loss cancel a held Resume button. Keyboard
  focus/activation resumes simulation once, without replaying consumed clicks.
- Resizing to 1280x720 and back to 960x540 preserves the value, anchored HUD,
  world highlight and marker. An additional scene restart removes both feedback
  indicators and resets the value; the next click increments it exactly once.

`interaction-result.json` records the pixel checks, including distinct rendered
numeric text for 63/64/65/66. `input-result.json` records thirteen input frames
and three verified paused frames. UI profiles report **seven draws and three
resident images** throughout (1386 vertices normally, 1470 with the menu). The
HUD reuses UI-1's atlas. The base scene still has two material, texture and
geometry table entries. Feedback creates no persistent mesh/material/texture;
the existing fenced overlay buffers retain reusable capacity.

The fixture's selected bounds use 12 lines; its ground ring uses 64 triangles.
Four sampled HUD/feedback construction times were 13.1, 16.1, 19.4 and 31.4
microseconds. Full CPU extraction/submission/presentation for the thirteen input
frames had a median of 15.48 ms and maximum of 23.26 ms. Hardware: Intel Core
i7-6700K and NVIDIA GeForce RTX 5070 Ti, Windows driver 32.0.16.1088, MSVC
19.44.35222.0. These samples include capture/resize/presentation waits and were
taken while a separate build ran; they are **not isolated GPU overhead or a
performance budget**. Representative workload measurement remains QA-2.

The fixture intentionally uses an always-visible conservative bounds highlight
and flat-ground ring. Games choose depth testing, shape and selection policy.
The optional secondary-camera texture has no current fixture requirement and
is deferred. See [runtime UI](runtime-ui.md) for APIs, ownership and limitations.

## Moving-camera graphics references (GFX-4)

The acceptance fixture exposed defects in scene extraction and Vulkan execution.
Scene extraction now classifies final blended materials before sorting/batching
and keeps them out of virtual geometry. Vulkan excludes them from the opaque
depth prepass so the background and farther transparent layers remain visible.
Generated unlit forward shaders preserve color/emission, opacity and fog without
evaluating scene lights. The packaged host resolves camera AA against backend
capabilities when building its view graph, matching the editor's existing
behavior; Vulkan reports the AA path actually executed, including FXAA.
The material pass generator version is incremented so existing material and
specialized-instance cook caches rebuild the corrected shaders.

Run the same external SDK fixture with `--graphics` instead of `--render`:

```powershell
$env:ARC_SLANGC_EXECUTABLE = 'D:/Code/arc/out/toolchains/slang/2026.14.1/windows-amd64/bin/slangc.exe'
python tools/offline_client_acceptance.py `
  --sdk out/build/editor-vulkan/development-sdk/RelWithDebInfo `
  --editor-host out/build/editor-vulkan/editor/native/tests/RelWithDebInfo/arc_offline_editor_acceptance.exe `
  --generator 'Visual Studio 17 2022' --graphics --timeout 300 `
  --artifacts out/build/offline-graphics-reference
```

The project adds two generated, two-sided translucent emissive panes and a larger
floor. The opt-in native `--ci-scene-smoke` driver reads `graphics.txt` outside
the relocated distribution. It moves an elevated camera around the scene and
changes lighting, shadow enablement, manual/automatic exposure, visibility and
disabled/FXAA/TAA camera overrides. Simulation and render deltas are fixed at
1/60 second; dynamic resolution is disabled at scale 1 for pixel comparisons.
Ordinary launches retain normal wall-clock deltas and renderer policy.

Each of two fresh processes writes output-color PPM, scene-linear RGBA16F and
ObjectID R32U captures with camera/AA metadata. Checks reject missing or damaged
images and non-finite HDR, require visible imported geometry, compare shadowed
floor pixels and light intensity, check exposure compensation and settling, and
verify ordered alpha blending and authored unlit radiance from isolated and
overlapping panes. Comparisons sample a fixed four-pixel grid; HDR finiteness
checks cover every channel of every pixel. Disabled-AA references must repeat
within one average RGB code value across processes. FXAA must visibly change the
reference within a bounded difference, and TAA must recover its reference view
after the camera circuit.
These are reproducible local references, **not manually approved golden images**;
the broader material golden-image workflow in #1087 remains open.

`timings.csv` separately records real CPU wall/present duration and Vulkan pass
timestamps. Only stages without capture requests contribute pacing statistics;
the first 32 frames of each measured stage are excluded. The driver itself still
contributes CPU overhead. Timestamp pass sums are not a GPU critical-path
measurement, and no frame-rate budget or representative-workload claim is made.
`device.json` records adapter and driver identity. QA-2 remains responsible for
hardware tiers and performance budgets.

Recheck retained evidence without rebuilding or launching a client:

```powershell
python tools/offline_graphics_acceptance.py `
  out/build/offline-graphics-reference/graphics/captures `
  out/build/offline-graphics-reference/graphics-repeat/captures
```

Clean SDK `15c1e9ce` passed the full external acceptance on Windows x64/Vulkan
RelWithDebInfo, including Inspector/save/reopen, two Play sessions, relocated
bootstrap and **21 captures in each of two fresh processes**. Artifacts are in
`out/build/offline-graphics-15c1e9ce/`. The GPU references were also rechecked
against the stricter authored-emission/FXAA assertions. The subsequent change to
the generator version invalidates cook caches; it does not change shader source.

On the Intel Core i7-6700K / NVIDIA GeForce RTX 5070 Ti (Windows driver
32.0.16.1088, MSVC 19.44.35222.0), each run retained 444 capture-free samples.
Wall-frame median was 16.68 ms in both runs; p95 was 17.28/17.42 ms and maximum
20.36/19.31 ms. Recorded Vulkan pass sums had a median of 0.282 ms. No build ran
during those samples. The disabled-AA references matched on the comparison grid;
859 overlapping pane samples had a median relative blend-equation error of
0.039%. Automatic exposure settled within 0.55/1.82 average RGB code values, and
the TAA camera circuit returned within 0.001 code values of its reference.

This validates the fixture's controls, ordering and repeatability. Physical
sky/emissive calibration (#1002), broader lighting authoring and device recovery,
approved golden images (#1087), Shipping and representative workload budgets
remain separate work.

## Evidence limits and next work

`--ci-smoke-step` exercises the real packaged bootstrap and one simulation tick
without opening a window. CPU success is **not rendered-frame evidence**. The
result records `renderedFramesVerified: false` unless the separate `--render` or `--graphics`
acceptance also passes.

LOCAL-3, GFX-1 and GFX-2 now have separate Windows/Vulkan GPU evidence. The recorded
local runs use RelWithDebInfo; they do not close the complete Shipping distribution
acceptance in QA-3. UI drawing, interaction and basic world feedback have
Windows/Vulkan evidence. Content, animation/effects, sustained performance and
soak milestones remain open; the fixture does not demonstrate a complete match.
