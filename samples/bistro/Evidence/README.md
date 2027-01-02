# Bistro diagnostic evidence

These diagnostic captures were inspected on 2026-12-31 while developing PR #1277.
They are not approved reference images or release acceptance.

![Street material diagnostic after sky calibration](street-diagnostic.png)

![Interior material diagnostic after sky calibration](interior-diagnostic.png)

![Aligned, open Bistro entrance](entrance-diagnostic.png)

The images use the original ORCA Bistro exterior and wine interior, with ARC's
authored material instances and the measured assembly correction. The 3,824
visible material sections contain 4,122,981 triangles; original hidden doorway
and duplicate facade sections remain in the source assets. Vulkan validation was enabled and the capture reported zero
validation errors in each captured frame. See [street-diagnostic.json](street-diagnostic.json)
and [interior-diagnostic.json](interior-diagnostic.json) for camera, exposure,
executed material paths and configuration. Shadows were enabled. The sky and
its coarse diffuse fallback now share a radiance multiplier and day/night
attenuation. This fallback is unoccluded ambient lighting, not indirect GI.

All ten aligned bookmarks completed with nine diagnostic channels each; the
[matrix](capture-matrix.json) records their actual placements and results.
Readback publication now uses immutable snapshots after a reproduced data race
between capture queries and presentation. A concurrent-query Vulkan regression
passes, along with the full 44-test Vulkan suite and 272 renderer tests.

The images expose unresolved work: foliage and transparent/metallic surfaces
need material review. Revised establishing, entrance, bar and overview placements
have been captured; the entrance now shows the continuous aligned doorway.
An earlier matrix exhausted host memory; its dump identified hierarchy polling
growing the ECS change journal through mutable reads and quadratic sibling walks.
Const snapshot reads and linear sibling enumeration fix that defect, and all
196 native editor tests pass, including the new polling regression. The full
aligned matrix and an additional doorway capture completed without recurrence.
Closing the window then stalled while draining shared-texture deliveries and
required terminating the owned editor process. Shutdown waits are now bounded
without forcibly releasing textures still owned by Chromium; a live close retest
is pending. Process commit peaked near 10.3 GiB during
startup and settled near 9.4 GiB during captures; this remains substantial memory
use and is not a long-duration leak test. No walking, packaged run, sustained
performance or 30-minute stability result is accepted yet. Captures never update
golden references.

A subsequent full-scene foliage capture exposed a compiled masked-material
fallback: deferred execution accepted only opaque materials, and the generic
depth prepass could not evaluate graph opacity. Compiled cutouts now evaluate
and write depth in the G-buffer pass. A GPU regression verifies foreground color,
background visibility and depth through holes in both draw orders (90 assertions,
validation enabled). A new full-scene visual review is still required. Compiled
graph opacity in shadow passes remains separate unfinished work.

The standalone package exposed two additional cooked-material defects: texture
bindings did not enable runtime sampling, and graph uniform offsets were guessed
instead of taken from Slang reflection. Material cooker 16 / instance cooker 2
correct both parent and specialized-instance layouts. Clean/warm Materials
Baseline cook/package verification and seven cooker tests (58 assertions with
the pinned Slang compiler) pass. The complete integrated scene recooks 841 artifacts.

![Packaged Bistro foliage and textured scooter](packaged-foliage-2026-12-31.png)

This new 1920×1080 packaged capture was inspected after both fixes. Surface
detail, the blue scooter, signs and alpha-cutout shrubs are visible; earlier
packaged flat-texture images are rejected as references. The run completed and
exited with zero reported Vulkan validation errors. Its
[diagnostic report](packaged-foliage-report.json) records camera/path/exposure,
shader identity and machine-readable timings. This is not a golden or performance
acceptance: it uses RelWithDebInfo, validation and readbacks. First presentation
took 166.3 seconds after 24.2 seconds of startup/hydration. The short 15-frame
sample averaged 355.6 ms, mostly in backend presentation (323.5 ms); extraction
averaged 8.6 ms and submission 16.6 ms. GPU pass sums averaged 20.6 ms and are not
GPU critical-path duration. Shipping measurements must precede optimization
claims. Shadow opacity, transparency fidelity and the remaining views still
require review.

The next packaged dining-room capture failed visual acceptance: opaque surfaces
were absent and the object-ID channel contained only zero, while a few transparent
glasses remained visible. A Shipping diagnostic confirmed that frustum culling
rejected 3,789 of 3,823 instances, with no occlusion rejection. Packaged loading
had never restored mesh bounds, so off-pivot geometry was culled using small
boxes around entity pivots. Cooked mesh hydration now derives bounds from actual
vertices; the focused missing/stale-bounds regression failed before this fix.
The corrected [Shipping interior capture](packaged-interior-2026-12-31.png) was
inspected: walls, floor, furniture and textured surfaces are visible again.
Its [nine-channel report](packaged-interior-report.json) records 3,095 frustum
rejections and 18 occlusion rejections, with zero validation errors. The complete
scene suite passes 165 tests after the fix. The image is diagnostic evidence,
not a frozen golden or lighting/glass quality acceptance. Do not use the rejected
view as a reference or interpret a clean validation report as visual correctness.

A sloped-plane GPU regression also found that final camera depth retained the
shared prepass's shadow bias. G-buffer passes now publish unbiased surface depth
across conventional, bindless and compiled paths, while transparent draws remain
read-only. The regression failed in all three paths before the fix; all 47 Vulkan
tests pass afterward. The subsequent Shipping overview capture confirms that
the black patches on the red awnings disappear after the depth correction,
with zero reported Vulkan validation errors. This is reviewed diagnostic
evidence, not an automatically accepted golden.

![Shipping overview after correcting camera depth](packaged-overview-depth-2026-12-31.png)

The [nine-channel report](packaged-overview-depth-report.json) records the
executed shader bundle, camera and exposure state. Capture/readback timings
in this report must not be used as performance results.

The live close retest also failed to exit normally after the window-close request;
the owned editor process tree was terminated to allow rebuilding. Bounded
shared-texture waits alone have not established clean shutdown acceptance. The
run also logged Electron shared-texture release errors. At that stage, neither
shutdown nor the 30-minute stability gate was complete.
The close-dialog state was not recorded, so this does not isolate a shutdown
deadlock from an unanswered save/discard dialog.

Hardware: NVIDIA RTX 5070 Ti, driver 610.88, 16 GB VRAM; Intel i7-6700K,
4 cores/8 threads; 16 GB system RAM; Windows 10 Home build 19045. This was a
RelWithDebInfo editor diagnostic run with readbacks and validation, not a Shipping
benchmark. Concurrent builds exhausted system commit headroom and failed with
out-of-memory errors. Subsequent capture and timing work must run separately from
compilation. Both matrices ran without concurrent builds, distinguishing the
earlier editor allocation failure from build contention. Electron also reports
intermittent shared-texture release errors; these remain under investigation.

## Shipping source independence and scheduled walking

The updated package passed a 12-second rendered walking check after relocation
to a temporary directory, launched from an unrelated working directory. The
original sample `Content` directory was moved aside for the entire run and
restored in cleanup. The package exited successfully, reached its first walking
waypoint and reported zero Vulkan validation errors. It includes 21 distribution
files and uses cooked content plus embedded gameplay/font data.

![Relocated Shipping Bistro with its original content unavailable](shipping-source-independent-walk.png)

The [nine-channel report](shipping-source-independent-walk.json) preserves
the package hash, shader bundle, camera, exposure and executed paths. The image
was inspected: the street, scooter, entrance and readable HUD render correctly.
This short run is not a full-lap or performance acceptance result.

The [scheduled route fixture](scheduled-walking-route.json) also verifies three
laps at each of 30/60/120 Hz using the regular input, controller, camera and HUD
against the authored collision. A [75-second packaged run](packaged-walking-75s.json)
completed three laps.
The subsequent [30-minute physical walking soak](Performance/walking-soak-2026-12-31.json)
completed 73 laps and 879 waypoints, survived minimize/restore and exited cleanly.
It ran without validation or captures and is stability evidence; its timings
include window lifecycle interruptions and are not isolated performance results.
The earlier 75-second run's screen-recording attempt captured blank window frames, and desktop capture
could not obtain foreground access. Those recordings provide no visual-motion
evidence. Manual keyboard/mouse traversal and editor Play/Stop remain open.

## Editor inspection and remaining Play/Stop gate

![Editor inspection after preserving the initializing viewport surface](editor-inspection-2026-12-31.png)

The [editor diagnostic record](editor-inspection-2026-12-31.json) preserves scene,
camera, shader and path identity. The initial viewport stalled while polling
repeatedly replaced a successfully attached surface before its first frame.
Keeping that surface attached and preventing overlapping attach requests fixes
the reproduction. All 14 viewport component tests, focused lint and the full
TypeScript check pass. The live viewport then advanced; a six-channel capture
at frame 129 reports no anomalies and zero Vulkan validation errors. The image
was inspected and is diagnostic evidence, not a reviewed golden.

The subsequent Play attempt exposed a separate native scheduling deadlock.
Thread stacks show the viewport thread waiting for the main-thread-affinity
physics job while the host main thread waits for the viewport-held mutex.
The regression reproduces that dependency and passes after allowing any worker
to run physics while retaining exclusive world access. The native host required
termination; Play/Stop and clean editor shutdown have not passed. Shared-texture
release errors also remain unresolved. No authoring edits were saved.

## Editor lifecycle follow-up, 2027-01-01

The matching development SDK, native host and BistroEditor were rebuilt with
the physics scheduling fix. A fresh process completed Play, Pause, Resume,
Stop and normal window Close. Native and editor processes exited without forced
termination. The [six-channel diagnostic](editor-play-before-presentation-2027-01-01.json)
reports zero Vulkan validation errors and no capture anomalies. Physics PR #1278
also has a green full CI gate on `19ed6266` and is ready for review.

![Play before correcting presentation systems](editor-play-before-presentation-2027-01-01.png)

This image is rejected as gameplay camera/HUD acceptance: the camera stays at
its authored position and the HUD is absent. Code inspection found that both
the editor simulation and Play world disable presentation systems, which are
responsible for Bistro's interpolated camera and HUD. Play now enables those
systems while the authoring world stays opted out. A regression checks camera
presentation without a fixed tick and after Stop/restart: it fails before the
fix and passes afterward (28 assertions). All 198 native editor cases / 31,150
assertions pass with the pinned Slang compiler. The image above predates that
fix and still shows unfinished glass shading.

Cold project loading took 68.7 seconds. The first frame then spent several
minutes preparing a forward material pipeline; a native stack found the render
thread inside NVIDIA's pipeline compiler. Frame-zero capture deadlines during
that interval did not establish another deadlock. Startup and pipeline preparation
remain separate performance costs requiring improvement.

Further editor fixes now have focused regressions: stale asynchronous surface
attachments after StrictMode cleanup, producer texture ownership after failed
delivery, overlapping runtime inspection queries, and conflicting pointer lock
and pointer capture on right-click. The live session above preceded the last
three fixes. It reported shared-texture transfer timeouts/release errors and
the right-click InvalidStateError; the movement capture timed out. It does not
establish manual movement or motion acceptance.

Repeat live camera/HUD, input and lifecycle acceptance after the presentation
fix and the updated delivery/input/polling code. Shadow opacity, glass fidelity,
frozen golden tolerances, the dedicated full-asset workflow and the measured
Shipping performance target remain open. Profile CPU preparation and command
recording separately from capture and validation runs.

### Large-hierarchy reproduction

The first presentation-fix retest completed the normal Play/Pause/Resume/Stop
and Close controls, and the pointer-capture exception did not recur. Rendering
nevertheless stopped at frame 61. A generated three-entity project rendered
normally, while the same scene with 4,712 additional empty entities reproduced
the capture timeout and three shared-texture release errors. This isolates a
trigger independent of Bistro's geometry and materials.

The hierarchy now mounts only visible rows plus a small margin. The
[comparison record](editor-hierarchy-2027-01-01.json) preserves the fixture and
capture identity: mounted rows fell from 4,717 to 16; the six-channel retest
passed with zero validation errors and no shared-texture release errors.
Thirteen hierarchy tests cover bounded row count, distant scrolling/search,
collapse state, keyboard navigation, hierarchy shrink and keeping a focused
rename mounted. TypeScript and lint pass. These are diagnostic results, not
Shipping timing measurements or proof of recovery after arbitrary Chromium
stalls. Full Bistro acceptance is repeated separately.

![Large hierarchy with bounded mounted rows and a functioning viewport](editor-hierarchy-2027-01-01.png)

### Full-scene Play after presentation and hierarchy fixes

The [full-scene record](editor-windowed-play-2027-01-01.json) supersedes the
camera/HUD and texture-delivery failures above for the tested run. Bistro's
4,715 entities now render from the gameplay spawn with a readable HUD. Actual
right-click capture and keyboard movement change the camera. Pause/Resume,
Stop, a second Play and normal Close succeed without forced termination or
saved authoring edits. Six-channel captures report zero Vulkan validation
errors and no anomalies. No pointer-capture exception or shared-texture release
error occurs in this run; arbitrary Chromium stall recovery is not established.

![Bistro gameplay camera and HUD in the editor](editor-windowed-play-2027-01-01.png)

The [editor UI image](editor-windowed-play-ui-2027-01-01.png) also shows the
bounded hierarchy beside the active Play viewport. These are inspected
diagnostics, not frozen reference images or timing measurements.

Two quick reset taps failed: a press and release arriving before the next
simulation tick were both discarded by the input action edge calculation.
The new core regression fails before the fix and passes afterward. ARC now
retains complete action transitions until the next frame, including chords,
alternative bindings, analog thresholds and device disconnects. All thirteen
input test executables pass. The scheduled Bistro fixture now sends both reset
events within one fixed step; live retesting against the matching rebuilt SDK
is tracked separately.

Full manual exterior/interior/return traversal, motion review, compiled cutout
shadows, glass fidelity, frozen references, the dedicated workflow and the
Shipping performance target remain open. Cold load and pipeline preparation
also remain slow.

### Completed reset and lifecycle retest

The [final input record](editor-input-reset-2027-01-01.json) preserves both
reproductions and the passing integrated run. After the core input fix, a tap
immediately following focus regain still failed because Bistro cleared the new
commands while unpausing. Its scheduled regression fails before the sample fix
and passes afterward at 30/60/120 Hz. The integrated benchmark also still
completes three physical laps and 36 waypoints at each presentation rate.

In the final live run, real keyboard input moves the camera 1.92 m. Right-click
recapture followed immediately by a complete R tap returns it within 3 mm of
spawn. Pause/Resume, Stop, a second Play and normal Close succeed. All four
six-channel captures pass with zero Vulkan validation errors and no capture
anomalies. The [UI image](editor-input-hud-2027-01-01.png) shows the toolbar above
the rendered area and an unobscured HUD. Authoring remains clean.

![Reset restores the gameplay spawn](editor-input-reset-2027-01-01.png)

One late shared-texture release error nevertheless occurred during this final
lifecycle run. Rendering and captures continued, but the lifetime/recovery issue
remains open; Vulkan validation does not cover Electron's texture bookkeeping.
The preceding run also had one capture exceed its ten-second deadline before
subsequent captures recovered. The input fix does not establish the broader
graphics regression gate. These captures remain inspected diagnostics, not
frozen goldens, complete manual traversal/motion review or performance results.

### Shared-texture stall recovery and cutout shadows (2027-01-01)

The [controlled stall record](shared-texture-stall-2027-01-01.json) supersedes
the unresolved texture-release diagnosis above for the tested cases. Blocking
the Chromium UI thread for three seconds reproduced two late release errors
in the 4,715-entity, one-mesh fixture. The corrected transfer protocol retains
the producer slot until the renderer's GPU release callback or frame destruction,
without a timeout that revokes ownership. Two identical stalls, UI reload and
normal Close now complete with no texture-release errors. Six-channel captures
after both recovery paths report zero Vulkan validation errors and no anomalies.
Fifteen transfer/lifecycle tests also cover delayed and stale acknowledgements,
wrong-frame messages, destroyed frames and import/presentation failures.

![Viewport recovered after the controlled stall](shared-texture-stall-2027-01-01.png)

Compiled masked materials now evaluate graph opacity in conventional directional,
spot and point shadow passes. A rendered cutout fixture fails one lit-hole check
for each light type on the old implementation and passes all 225 assertions with
the fix, including pipeline-cache reuse. The full Vulkan suite passes 49 cases
and 16,924,516 assertions. This does not add compiled virtual-shadow-map shaders;
unsupported casters retain the conventional fallback.

Asset monitoring also reuses unchanged parsed source sidecars and schedules its
next poll after a scan completes. The full asset suite passes 158 cases and
1,668 assertions, including changed timestamps, changed sizes, GUID replacement,
corrupt metadata and repair. These are correctness and editor diagnostics, not
new Shipping performance measurements.

Integrated gameplay, packaging and soak evidence is maintained in the dependent
benchmark PR's [evidence directory](https://github.com/richardthorell/arc/tree/feat/bistro-benchmark/samples/bistro/Evidence).
Glass/refraction fidelity, reviewed frozen references, cold pipeline preparation
and the Shipping performance target remain follow-up work.

### Completed editor input traversal and recovery

The [final integration record](editor-traversal-recovery-2027-01-01.json)
supersedes the pending input-traversal and texture-recovery items above for the
tested scenarios. Normal editor mouse/keyboard input reaches all twelve authored
street/interior/return waypoints through the real controller, without moving the
camera or player through debug writes. The harness uses calibrated Windows
relative input restricted to the owned foreground editor. It pauses once inside
to lengthen key holds for the slow diagnostic cadence, then resumes without a
reset or teleport. The record retains 95 captured poses, with eye heights between
1.90 m and 2.28 m, and the 0.65 m waypoint tolerance.

Actual screen recordings were inspected across both segments and more closely
at the entrance. The [30-second entry clip](editor-walk-in-2027-01-01.mp4) and
[35-second exit clip](editor-walk-out-2027-01-01.mp4) preserve wall-clock cadence
without interpolating frames. Floors, doorway and interior remain visible; no
floor fall, doorway clipping or abrupt exposure flash was observed in the
inspected frames. The UI remains visibly slow during diagnostic recording and
readbacks, and glass/metal reflections remain approximate. This is not a smooth
60 Hz demonstration or a performance result.

![Interior reached through normal input](editor-traversal-interior-2027-01-01.png)

The full Bistro scene then survives a three-second UI-thread stall, Pause/Resume,
Stop, a second Play and normal Close. The native host exits normally, authoring
remains clean, and no texture-release errors occur. Three six-channel lifecycle
captures report zero Vulkan validation errors and no anomalies; all 95 traversal
captures also report zero validation errors. The second Play restores the spawn.

![Second Play restores the gameplay spawn](editor-traversal-restart-2027-01-01.png)

This run uses native/editor code at `e2350f09` and the compatible gameplay module
at `723a9844`. The later snapshot-wrapper change only adds the Android libc++
fallback; its native build and CI validation are reported in the PR. Final
reviewed references, glass fidelity, cold loading/pipeline preparation, the
dedicated full-asset workflow and the Shipping frame-time target remain open.

Environment artwork: Amazon Lumberyard Bistro, distributed by NVIDIA ORCA under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original attribution and
notices are preserved in `Content/Source/Bistro` and described in the sample's
source manifest. This image is a modified rendering produced by ARC with its own
material, lighting and camera setup; it is not an NVIDIA reference rendering.
