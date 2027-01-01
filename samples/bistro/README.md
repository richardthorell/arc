# ARC Bistro

ARC's permanent Windows x64 Vulkan sample uses the original Amazon Lumberyard
Bistro v5.2 exterior and detailed wine interior. Progress and outstanding
acceptance evidence are tracked in [#1275](https://github.com/richardthorell/arc/issues/1275).

## Source assets

Install Git LFS before checkout, then run from the repository root:

```powershell
git lfs pull --include="samples/bistro/Content/**"
py -3 samples/bistro/tools/assets.py
```

The manifest pins 641 original files totaling 1,677,299,229 bytes. Original FBX,
DDS, TGA and HDR files are kept once under `Content/Source/Bistro`. Imported
materials, assembly and collision are authored separately. The redundant
interior without wine is intentionally omitted. See [attribution](ThirdParty/ATTRIBUTION.md).

If LFS hosting is unavailable, the same exact source set can be restored from
NVIDIA's original archive; this verifies the archive and every extracted file:

```powershell
py -3 samples/bistro/tools/assets.py --acquire
# Or reuse a previously downloaded archive:
py -3 samples/bistro/tools/assets.py --acquire --archive path/to/Bistro_v5_2.zip
```

This fallback does not replace or modify the pinned assets. Archives, imported
caches, cooked artifacts and build output are not committed.

## Import contract

The sample is a normal `Bistro.arcproject` based on ARC's C++ project template.
It uses the standard FBX importer, asset GUIDs, scene components and packaged
runtime entrypoint. Reimport retains original source files and authored material
overrides. Source metadata requests `geometryArtifacts: "conventional"`, which
cooks full-detail indexed geometry without unused virtual-geometry or GI data.
Other projects retain their default `"all"` artifact policy.

`arc-scene-inspect <source.fbx> <project-root> <report.json>` produces a read-only
inventory of source identities, hierarchy, instance counts, bounds and material
references through the same importer used by the editor and cooker. It creates
no materials, textures or import caches beside the source.

Build the normal editor preset and the inspection/cook tools, then assemble or
reimport the sample from the repository root:

```powershell
cmake --preset editor-vulkan
cmake --build out/build/editor-vulkan --config RelWithDebInfo --target arc-scene-inspect arc-cook --parallel
py -3 samples/bistro/tools/prepare.py --inspector out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-scene-inspect.exe
$env:ARC_SLANGC_EXECUTABLE = (Resolve-Path out/toolchains/slang/2026.14.1/windows-amd64/bin/slangc.exe)
out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-cook.exe cook --project samples/bistro --output samples/bistro/Build/Cooked --json
```

`run_editor.py` provisions that pinned Slang compiler when necessary. Other
build generators may place executables directly in `tools/asset_cooker`.

The committed startup scene is editable normally. Reimport adds new source
nodes by deterministic identity and retains existing entities, material files,
material bindings and transforms. Source deletions require explicit review;
reimport does not delete an authored entity. Alignment and doorway adjustments
belong in [Assembly.json](Authoring/Assembly.json), never the FBX.

The interior export has a different root scale and offset. The authored assembly
corrects it by scale `1.0951403702647888` and translation
`[-0.07118412145619317, 0.03613963202291167, -0.022997947465502166]` meters.
[Alignment.json](Authoring/Alignment.json) records 54 corresponding facade
sections whose corrected world bounds agree within 0.001 mm. Those repeated
interior facade sections are hidden; the exterior owns the visible shell. The
two closed-door meshes and the remaining closed-door glass panel are hidden
to leave an open entrance. A headless capsule route isolated that glass panel
as a collision blocker. All original
source triangles remain in their FBX assets. The assembled visible scene has
3,823 material sections and 4,122,953 triangles; full traversal still requires review.

To explicitly accept changed assembly settings in an existing authored scene:

```powershell
py -3 samples/bistro/tools/apply_assembly.py --inspector out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-scene-inspect.exe
```

This changes only the source-root transforms and listed component fields. Normal
reimport continues to preserve existing authored overrides.
For existing entities, editor-authored values take precedence over regenerated
defaults. No doorway adjustments have been approved by visual traversal yet.

The source inventory reconciles to the original binary FBX polygon arrays:

| Source | Triangles | Material sections | Indexed vertices |
| --- | ---: | ---: | ---: |
| Exterior | 2,832,120 | 1,591 | 2,957,567 |
| Wine interior | 1,320,323 | 2,289 | 1,075,346 |
| Combined | 4,152,443 | 3,880 | 4,032,913 |

The supplied README's wine-interior count is 26,632 triangles lower than the
actual v5.2 file. ARC retains the entire file. Its changelog records replacement
of the wine interior in v5.2. These FBX exports already expand their repeated
geometry into separate geometry objects; importing adds no further triangle
copies. Explicit FBX instances in the small regression fixtures share meshes.

Cooker version 8 emits `ARC_MESH_3`, retaining stable source identities and legacy
instance-name aliases. Re-cook existing content; runtime decoding still accepts
`ARC_MESH_2`. The conventional-only pair occupies 308,629,992 bytes in the cache.

The source's `_Specular` maps contain AO in red, roughness in green and metallic
in blue; its normal maps use the DirectX convention. Falcor-specific exposure
and nested-glass settings in the original `.pyscene` files are reference data,
not ARC executable scene scripts.

## Validation

Use the committed source manifest to verify checkout integrity. Full rendering,
walking, packaging and performance evidence will be recorded with the completed
sample; successful source acquisition or compilation alone is not visual acceptance.

## Collision and walkthrough development

The installed-SDK package passed a relocated bootstrap and one scheduled gameplay
step; see [the evidence record](Evidence/package-bootstrap.json). This exposed and
fixed collider-reference serialization, sunlight-unit decoding and deferred ECS
initialization defects. A later Shipping package rendered and walked from a
temporary relocation while the original `Content` directory was unavailable,
with zero Vulkan validation errors; the source was restored afterward. See
[the source-independent capture and report](Evidence/shipping-source-independent-walk.json).
Actual editor mouse/keyboard traversal now reaches all twelve street/interior/
return waypoints through the normal controller. Pause/Resume, repeated Play/Stop,
three-second UI-stall recovery and normal Close also pass. See the
[live record and reviewed motion excerpts](Evidence/editor-traversal-recovery-2027-01-01.json).
These diagnostic runs do not establish final visual references or performance.

The sample's own headless `BistroWalkthroughCheck` target executes the real
gameplay systems against a small synthetic floor: scheduled initialization, HUD,
walking at 30/60/120 presentation Hz, focus clearing, pause, editor sprint, jump,
reset, safe free-flight return and world cleanup. `BistroCameraCheck` checks
20 yaw/pitch combinations against the renderer camera projection. Build these
optional targets in the sample's SDK build tree and run the resulting executables.
They do not replace actual keyboard/mouse traversal or editor Play/Stop review.

`BistroWalkingBenchmarkCheck` runs the same scheduled gameplay, input actions,
HUD and camera against the full authored exterior/interior collision. The
installed Shipping SDK build completed three laps at each of 30/60/120 Hz,
including presentation before the first fixed tick, then released its physics
worlds. [Scheduled gameplay evidence](Evidence/scheduled-walking-route.json).
Pass the two authored collision assets to
repeat it:

```powershell
path/to/BistroWalkingBenchmarkCheck.exe samples/bistro/Content/Collision/exterior.arccollision samples/bistro/Content/Collision/interior.arccollision
```

After source preparation and assembly, generate the normal collision assets and
the player entity with the inspector built from this branch:

```powershell
py -3 samples/bistro/tools/author_collision.py --inspector out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-scene-inspect.exe --initialize-selection
```

The first run writes stable node selections to `Authoring/CollisionSelection-*.json`.
Review those selections and the resulting doorway, stairs and prop collision.
Subsequent runs reuse the selections and replace only the tool's two collision
entities and player entity. Original FBX files remain unchanged. Selected mesh
positions are welded and simplified with locked boundaries and a 2 cm error
limit. Triangle bounds outside the authored traversal region are excluded;
crossing wall/floor faces remain intact. This is a collision proxy, not the
render mesh.

`Config/Player.json` controls capsule dimensions, speed, acceleration, braking, eye height, slope and
step limits, spawn and recovery. `Config/Input.json` contains the ARC action
bindings. Rebuild the project after editing either file; the gameplay module
embeds the settings and the OFL-licensed font so a relocated package does not
need the source project. Both editor Play and the packaged game use the same
movement and HUD implementation.

Use WASD, mouse look, Shift to sprint and Space to jump. Click in the standalone
window to capture the mouse; right-click in the editor Play viewport for
unbounded mouse look. Escape releases capture and pauses, F1 toggles help, F2
shows presentation frame statistics, F3 switches free flight, and R resets to
the validated spawn. Focus loss clears held input. Returning from free flight
requires a non-overlapping capsule position and otherwise returns to the last
walking position. These controls and collision still require the full traversal
acceptance run; HUD frame statistics are not benchmark results.

The authored proxies contain 157,541 exterior and 36,238 interior triangles
(about 4.7% of the visible render geometry). Repeated generation produces
byte-identical collision, metadata and scene files. The headless route completes
three street/interior/return loops at each of 30, 60 and 120 Hz with every
waypoint grounded. See [collision evidence](Evidence/collision-route.json).
This validates the collision geometry and Jolt character, not the project input,
camera, rendering or long-duration stability.

Build the optional `BistroCollisionCheck` project target and repeat the check:

```powershell
py -3 samples/bistro/tools/check_collision.py --executable path/to/BistroCollisionCheck.exe --output samples/bistro/Saved/Collision/review.json
```

`Authoring/Walkthrough.json` stores the route, including the approach around
the exterior scooter. The checker records source checksums and refuses to
overwrite an existing report. Rebuild games and editor modules against this
branch's SDK: decoded runtime meshes, shader arrays and textures now use shared
immutable ownership, and the application configuration adds relative-pointer
capture. Mixing old native objects or SDK libraries is unsupported.

## Standalone packaging

Build against an installed SDK of the same configuration. The recipe uses
normal CMake runtime inventories, `arc-cook` and `arc-project package`, includes
the source/font notices, and retains stage logs and elapsed build times. It
refuses an existing output directory:

```powershell
py -3 samples/bistro/tools/package.py --sdk path/to/installed/Shipping-sdk --cooker path/to/Development/arc-cook.exe --output out/build/bistro-release-01
# Development diagnostics use --configuration RelWithDebInfo and its matching SDK.
```

Launch `Distribution/bin/BistroGame.exe` from the resulting directory. Source
FBX, textures, scene files and intermediate caches are not required by the
distribution. Copy the entire `Distribution` directory when relocating it.
This recipe does not by itself establish traversal or performance acceptance.

## Packaged benchmark

The packaged host accepts typed `--benchmark-*` options through the standard
runtime launch descriptor. The sample embeds all ten bookmarks and
`Authoring/BenchmarkRoute.json`; source folders are not consulted at runtime.
The default `route` is a timed inspection camera. `walk-route` instead follows
the authored `Walkthrough.json` waypoints through the normal input actions,
acceleration, capsule collision and interpolated first-person camera. It fails
on a fall or a waypoint blocked for 30 simulation seconds, and reports laps,
waypoints and player position in `projectMetrics`. It never teleports around
obstacles. This automated driver does not validate desktop input ownership.

From the repository root, use a newly built **Shipping** distribution:

```powershell
py -3 tools/run_benchmark.py --distribution path/to/Distribution --output out/build/bistro-1080p-01 --duration 60
py -3 tools/run_benchmark.py --distribution path/to/Distribution --output out/build/bistro-1440p-01 --width 2560 --height 1440 --duration 60
py -3 tools/run_benchmark.py --distribution path/to/Distribution --output out/build/bistro-foliage-01 --bookmark 04-foliage-details --capture --duration 5
```

`--allow-development` explicitly permits RelWithDebInfo diagnostics. Every run
uses a new output directory, records the distribution checksum and machine
configuration, and exits automatically. Capture runs enable validation and
store raw output/HDR/object-ID, depth, normals, base color, material properties,
motion and temporal-confidence channels separately, with camera clipping planes
and GPU visibility counters; timing runs disable
validation and capture. Native resolution is fixed and verified against the
actual render extent. Reviewed image references are never changed automatically.
Eight-bit output captures also include `output.png` for direct review, preserving
the captured pixel values and the original raw buffer.

The host writes per-frame CSV and JSON with average FPS, the reciprocal mean
of the slowest 1% of frame times, median/p95/p99, CPU advance, extraction,
submission and backend-present timings, unique completed GPU pass sums,
process memory, submitted scene draws/triangles, uploads and pipeline creation counts.
Scene draws exclude additional shadow/depth commands, and streamed texture
bytes do not represent total GPU allocation. GPU pass sums are not GPU critical-path time.
CPU API timings separate the submission resource wait, swapchain acquisition,
frame fence wait, queue submission and queue presentation calls. These measure
time inside API calls, not display latency; resource preparation can contain
additional waits. Conventional triangle counts precede GPU visibility and
exclude repeated shadow/depth draws and virtual geometry. Compiled material
pipeline creation time excludes offline shader compilation and other pipelines.
A completed run alone does not establish the 60 Hz target. Shipping measurements
are published in [Evidence/Performance](Evidence/Performance/README.md); paced
delivery remains pending. The Shipping automated
walking soak completed 30 minutes, 73 laps and 879 waypoints with a clean exit,
including minimize/restore. Separate editor mouse/keyboard traversal and motion
review now cover the doorway in both directions, with repeated Play/Stop and
clean shutdown. The [evidence index](Evidence/README.md) distinguishes these
validation/capture runs from isolated Shipping timing.

The manual `Bistro Windows Vulkan acceptance` Actions workflow requires a
dedicated self-hosted Windows x64 runner labeled `arc-vulkan`, with an interactive
desktop, Vulkan-capable GPU, Python, Git LFS, CMake, Ninja and Visual Studio 2022.
It verifies LFS sources, builds a clean Shipping SDK, reimports and packages the
sample, renders a relocated walking run while original content is unavailable,
captures each bookmark, measures both target
resolutions and runs the collision walking route for thirty minutes. All builds finish
before GPU runs begin. Artifacts preserve diagnostics and measurements; a human
must still review images and separately validate editor Play/Stop and walking.
The workflow has not yet been executed and does not assert release acceptance.

## Materials, lighting and capture

The sample uses six shared material families and 206 editable instances. The
source mapping is data in [MaterialRecipe.json](Authoring/MaterialRecipe.json):
AO/roughness/metallic map to R/G/B, base color and emissive use sRGB, and packed
maps and normals use linear sampling. Original compressed DDS mip chains are
preserved. BC5 normal maps reconstruct positive Z from their two stored channels.
Foliage uses the authored `masked` blend mode. Unknown blend modes now fail
material validation instead of silently becoming opaque. Material cooker 16
and instance cooker 2 require recooking: graph parameters now use compiled
shader offsets, and texture bindings occupy no uniform-buffer bytes. Earlier
cooks could read the wrong UV scale and collapse texture samples to one texel.
Normal maps keep their DirectX green channel with the FBX importer's
V-down tangent basis. UV scale/offset and normal convention remain instance
parameters. No Bistro filename rules exist in the engine.

Rebuild sample materials and initial lighting after preparing the FBX inventory:

```powershell
py -3 samples/bistro/tools/materials.py --inspector out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-scene-inspect.exe
py -3 samples/bistro/tools/lighting.py --inspector out/build/editor-vulkan/tools/asset_cooker/RelWithDebInfo/arc-scene-inspect.exe
```

These commands retain existing authored material files, texture settings and
lighting on subsequent runs. The materials command migrates only the initial
`Materials/Imported` bindings. Those initial files are retained for comparison.

[Lighting.json](Authoring/Lighting.json) starts with 50,000 lux sunlight,
bounded automatic exposure (EV100 6–14) and six warm interior fill lights in
lumens. Glass, bottles and liquids use transparent forward materials. Their
tints approximate color; wavelength-dependent absorption, nested liquid
priorities and physical refraction are not implemented by this sample.

Ten [bookmarks](Authoring/Bookmarks.json) cover the exterior, entrance,
interior and window transitions. With this project open in the editor:

```powershell
py -3 samples/bistro/tools/capture.py --output samples/bistro/Saved/Captures/review-01
```

Set `ARC_VULKAN_VALIDATION=1` before starting the editor to enable validation.
The capture tool discovers the authenticated gateway, reads scene state, places
the editor camera, settles 60 frames, and downloads color, HDR scene color,
depth, normals, object IDs, material properties, motion and temporal confidence
with renderer/path metadata. It refuses to overwrite an existing capture folder
and never updates goldens. These diagnostic runs are not performance runs.
The authored exposure bounds apply to the scene camera; the editor inspection
camera has separate settings recorded in each capture. Aligned doorway and
revised bookmark captures are available; material fidelity and traversal still
require acceptance.

Reviewed street/interior images and the completed diagnostic channel matrix are
in [Evidence/README.md](Evidence/README.md), including the reproduced editor
memory failure, its fix and the successful aligned-scene retest. These are
diagnostic evidence, not approved golden references.
For opt-in native crash diagnostics, set `ARC_NATIVE_CRASH_DUMP` to a new local
`.dmp` path before launching the editor. Existing dumps are never overwritten;
keep dumps outside Git because they may contain process data.

Current source/geometry evidence: all 641 files verified after an independent
GitHub LFS checkout; complete FBX imports have no diagnostics; the conventional
pair cooks as exactly two mesh artifacts. The small `arc-conventional-mesh-cook`
test verifies deterministic cooking, unchanged source files, and preservation
of the default virtual-geometry/GI artifact policy for other projects.
