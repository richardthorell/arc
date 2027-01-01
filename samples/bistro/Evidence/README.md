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
run also logged Electron shared-texture release errors. Neither shutdown nor the
30-minute stability gate is complete.

Hardware: NVIDIA RTX 5070 Ti, driver 610.88, 16 GB VRAM; Intel i7-6700K,
4 cores/8 threads; 16 GB system RAM; Windows 10 Home build 19045. This was a
RelWithDebInfo editor diagnostic run with readbacks and validation, not a Shipping
benchmark. Concurrent builds exhausted system commit headroom and failed with
out-of-memory errors. Subsequent capture and timing work must run separately from
compilation. Both matrices ran without concurrent builds, distinguishing the
earlier editor allocation failure from build contention. Electron also reports
intermittent shared-texture release errors; these remain under investigation.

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

Environment artwork: Amazon Lumberyard Bistro, distributed by NVIDIA ORCA under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original attribution and
notices are preserved in `Content/Source/Bistro` and described in the sample's
source manifest. This image is a modified rendering produced by ARC with its own
material, lighting and camera setup; it is not an NVIDIA reference rendering.
