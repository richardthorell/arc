# Graphics correctness gate

The graphics target is native 2560×1440 at 60 Hz on an RTX 5070 Ti, with lower
quality tiers. The performance budgets are p95 GPU time ≤13.5 ms and p95 CPU
frame work ≤12 ms. Correctness captures are not performance measurements.

This work contributes to [Materials Baseline C (#1087)](https://github.com/richardthorell/arc/issues/1087),
[material compiler parity (#359)](https://github.com/richardthorell/arc/issues/359),
and [presentation recovery (#398)](https://github.com/richardthorell/arc/issues/398).
Those issues remain open until their full acceptance criteria are met.

## Native diagnostic specimens

`engine/render-vulkan/tests/vulkan_render_capture_tests.cpp` uses a hidden native
Windows surface, the production renderer, compiled shaders and asynchronous GPU
readback. It requires Vulkan and the Khronos validation layer. An unavailable
adapter or pinned Slang compiler is an explicit skip, not a passing GPU result.
The tests do not modify the Materials Baseline scene or reference images.

The specimens exercise:

- First frame, resize, camera cut, world epoch and view switches, with finite HDR
  data and zero confidence on reset.
- Nonuniform, mirrored and singular model scales through conventional and GPU
  Scene paths, including tangent-space normal maps and mirrored handedness.
- CPU/GPU current/previous skin palettes with stationary camera and entity transform.
- Compiled Material ABI motion direction and camera-dependent evaluation.
- Exposure adaptation over equal elapsed presentation time at 30, 60 and 120 FPS.
- Acquire/present out-of-date recovery and rejected queue submissions, including
  simulated device loss. The test timeout also covers resource retirement.

Run on a Windows Vulkan development machine:

```powershell
cmake --build --preset editor-vulkan --target arc_render_vulkan_tests --parallel 1
ctest --test-dir out/build/editor-vulkan -C RelWithDebInfo -R "Vulkan .*" --output-on-failure
```

For a targeted run, pass `[capture]` to `arc_render_vulkan_tests.exe`. Validation
errors fail the capture tests. Validation warnings about unused shader varyings
are reported separately. Enable synchronization validation for the acceptance run:

```powershell
$env:VK_LAYER_ENABLES = 'VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT'
ctest --test-dir out/build/editor-vulkan -C RelWithDebInfo -R '^Vulkan ' --output-on-failure
```
Set `ARC_SLANGC_EXECUTABLE` to the pinned Slang toolchain for the compiled-material
specimen; an unrelated Vulkan SDK compiler version does not satisfy this check.

## Contracts

- `render_frame` accepts an optional presentation delta. If omitted, the renderer
  measures elapsed steady-clock time between calls; the first frame uses zero.
  Fixed-step simulation time is not used for exposure adaptation.
- Native captures retain the submitted frame's resolved profile, built-in shader
  bundle hash, presentation delta and GPU exposure state. Motion is `rg16f` in
  texture UV space, current minus previous; confidence is `r8` in [0, 1]. The
  editor gateway accepts `motionVectors` and `temporalConfidence` capture options.
- Temporal histories are explicitly initialized. Reset frames never sample
  previous color, depth, confidence or moments. Rejected reprojections bypass
  previous color, confidence and moments. A single Vulkan history
  pair is invalidated when its world/view/epoch owner changes.
- Static meshes bind current positions for both vertex streams. Skinned meshes
  bind current and previous deformed streams. CPU skinning retains stable instance
  identities and retirement even when GPU-driven submission is disabled. The public `mesh_vertex` layout is
  unchanged. The G-buffer vertex layout adds previous position at location 5,
  binding 1, with the same vertex stride.
- Normal transformation uses inverse transpose; tangents use the forward matrix
  and determinant-adjusted handedness. Degenerate transforms retain a finite local
  normal and construct a stable orthogonal tangent.
- Material pass contract **6**, code generation **12**, requires texture-space
  motion with inverted clip Y. Rebuild cooked programs; older contracts are
  rejected. The internal deferred push-constant encoding preserves camera position
  while storing two previous-MVP values in the unused affine model row.
  The current version also binds the shared LTC lookup in generated forward
  materials; see [area-light acceptance](area-lighting.md).
- Failed submission after fence reset retires the unowned fence and requires
  backend recreation. It does not attempt to reuse CPU-tracked layouts from a
  command buffer that never executed.
- Render-complete semaphores follow acquired swapchain images. Rendering fence
  completion alone does not establish that a presentation wait has consumed them.
- Shared lighting/scene buffers currently require completion of prior GPU readers
  before CPU updates. This conservative lifetime boundary prevents mapped-write,
  descriptor and buffer-retirement races. Per-frame resource generations are
  required before restoring CPU/GPU overlap; this change makes no performance claim.

## Remaining milestone acceptance

These analytic specimens supplement the canonical [Materials Baseline](materials-baseline.md).
They do not replace its authored-material capture matrix, reviewed goldens or
per-material shader/resource/fallback diagnostics. Normal test runs must never
create or update approved reference images.

Before enabling new GI capabilities, finish the baseline matrix, missing-resource
and lower-tier checks, shared-texture presentation failure coverage and separate
frame-pacing measurements. Keep the previously recorded 960×540 frame-time tail
as an unresolved observation until presentation waits, CPU work and GPU work have
been measured separately in a reproducible performance run.

Then continue the accepted sequence: lighting parity and calibration; probes and
screen-space tracing; geometry/shadow integration; world-space caches and tracing;
the unified terrain/water/vegetation environment showcase. Existing contracts or
capability scaffolding do not establish that those rendering paths are executable.

## Validation record — 2026-12-29

On Windows with an RTX 5070 Ti, Vulkan SDK 1.4.350.0 and pinned Slang 2026.14.1:

- 22 Vulkan tests passed, including all seven native capture/recovery specimens,
  with synchronization validation enabled and no skipped specimens.
- 258 renderer tests passed (217,602 assertions).
- 82 render-tool tests passed (1,008 assertions).
- All 58 built-in shader variants compiled and passed SPIR-V validation.
- The Materials Baseline structural check passed all 13 assignments.
- The native editor host built; editor typechecking and 17 agent-harness tests passed.
- Changed native files passed Clang Format 18; changed editor files passed Prettier.

The capture specimens use a 64×64 native surface (with a resize case). These
results establish the analytic checks above; they do not establish 1440p image
quality, approved reference images, the full tier/path matrix or 60 Hz performance.
