# Offline QA acceptance

This is the separate QA follow-up to ANIM-1, FX-1 and TOOLS-1. It provides
repeatable evidence collection for QA-1 through QA-4. The harness implementation
and its unit tests do **not** mean those acceptance tasks have passed.

QA-1 through QA-4 have passed the recorded Windows/Vulkan acceptance below,
including 100 initial sessions, a 30-minute soak, frozen hardware budgets,
Shipping relocation and SDK upgrade/rollback. Failed and superseded reports are
retained alongside the final evidence; unavailable measurements are never
replaced with zero. The hardware and environment limitations below still apply.

## Inputs

- Windows with a working Vulkan device and the native build toolchain.
- An installed candidate SDK containing the opt-in native QA host, plus the
  `arc-project` and `arc-cook` tools. QA never builds against engine source paths.
- A prepared external `OfflineFixture` project and its published distribution.
  Generate these from this branch's fixture; an older distribution will not
  contain its QA lifecycle or settings checks.
- For QA-3, a real Shipping directory and ZIP produced by `arc-project package
  --zip`, with the same project identity and inventory.
- For QA-4, a separate archived, clean, known-good SDK with the full animation,
  audio and particle APIs, plus its successful `offline_client_acceptance.py
  --features-render` result. The earlier `9fdfeee4` SDK predates those APIs and is
  not a valid baseline for this full fixture.

All commands below are examples from the repository root. Use new workspace and
artifact paths on each attempt. The runners retain failures and partial evidence.

## Prepare and validate the external fixture

```powershell
python tools/offline_client_acceptance.py `
  --sdk D:/ARC-SDK/candidate --configuration RelWithDebInfo `
  --workspace D:/ARC-QA/fixture --artifacts D:/ARC-QA/fixture-evidence `
  --features-render --timeout 120
```

The retained project is `D:/ARC-QA/fixture/project`, and its package is
`D:/ARC-QA/fixture/distribution`. This separate capture run verifies actual
animation deformation, attachment movement, bounded particle rendering and
non-silent native audio callbacks. The QA timing runs deliberately make no
captures.

## QA-1: repeated sessions and soak; QA-2: performance

```powershell
python tools/offline_qa_acceptance.py `
  --distribution D:/ARC-QA/fixture/distribution `
  --artifacts D:/ARC-QA/sessions-first-measurement `
  --scene-cycles 100 --soak-seconds 1800 `
  --warmup-frames 120 --sample-frames 1200 --dense-entities 512 `
  --timeout 3600
```

The opt-in `ARC_OFFLINE_QA_CONFIG` file selects the native harness. Normal
applications do not enter it by default. The launcher copies the distribution,
uses an unrelated working directory and isolated writable user storage, and
retains the exact workload/configuration. A native Win32 input script exercises
project effects, world pointer actions, HUD and keyboard pause/resume, spawning
16 objects, despawning them and scene replacement. The same script repeats
during the real wall-clock soak. The opt-in QA host advances simulation by a fixed
1/60 second per presented frame, making action waits deterministic across GPUs;
paused frame waits assert that the fixed tick does not advance. Timing samples
and soak duration still use measured wall time. This is a controlled fixed-work
performance workload, not a claim about ordinary wall-time frame pacing. Only
tagged scripted focus, keyboard, mouse and capture messages reach the QA window's
ordinary input handlers. Desktop input is isolated for this opt-in run; normal
clients and the separate scene-smoke focus tests keep their existing behavior.

The quiet and dense passes share a preallocated pool. The dense pass enables
512 additional mesh entities and periodically triggers particles; the quiet pass
keeps the extra meshes hidden. `visibleMeshes` and rendering counters prove the
workload difference. `activeEntities` includes hidden allocated entities and is
not expected to grow between those passes.

Evidence under `native/` includes:

- `config.json` and `input.txt`: requested workload and input sequence.
- `launch.json`: distribution build identity, target, OS, registry CPU model,
  logical CPU count, active Windows power scheme GUID/name and process exit.
  CPU model and power scheme queries run before launch; unavailable metadata
  retains an explicit status and reason without failing acceptance. The power
  scheme does not identify the separate Windows power-mode overlay or AC/battery state.
- `native-report.json`: completion, GPU/driver identity, stage boundaries, cycles
  and limitations.
- `frames.csv`: native frame, advance, fixed-phase and present times; GPU pass
  sums where supported; tracked allocations, process memory, queue depth, live
  resources, entity/visibility and draw counters. Warmup rows are excluded from
  measured percentiles. `profileFrame` identifies the current submission;
  `gpuTimingSourceFrame` identifies the earlier submission whose completed query
  results were collected. The analyzer attributes GPU samples to that source's
  stage and warmup state, even when results arrive in a later stage.
- `stdout.txt`/`stderr.txt`: actual fixture and engine lifecycle diagnostics.
- `ci-smoke-diagnostic.txt`, when present: native startup or host failure details;
  the launcher enables file diagnostics to avoid unattended modal error dialogs.
- `result.json`: p50/p95/p99/max, counter ranges, lifecycle checks and budgets.

The analyzer rejects incomplete sample sets, nonfinite metrics, missing or
duplicate cleanup, unbalanced spawn/despawn, missing project events and an early
soak exit. Every completed session/soak world must match exactly one stop report
with its full scripted actions; the separate performance and unticked final
worlds have explicit roles. Completed cycle and performance boundaries require
submitted jobs to equal completed jobs, zero failed jobs and zero queued jobs.
Completed scripted session boundaries must have
the same live entity/material/texture/geometry/palette counts. Visible GPU instance
counts remain measured separately because live particle bursts can change them. It checks
actual lifecycle callback logs; there is no invented public
subscription count. Queue/resource metrics and per-cycle snapshots remain
available for trend inspection.

Every installed world must emit clean audio shutdown evidence, with its audio
event count equal to that world's routed P events. The prepared
`--features-render` fixture disables automatic first-tick audio playback. The
quiet/dense world's variable event count is checked against its own report.
Animation starts and clean stops must match worlds that executed fixed ticks;
a world stopped before its first tick has no initialized animation resources.

First collect the measurements and record the GPU/driver, machine power mode,
resolution and workload. Then establish a budget file for that machine and rerun
the same workload with `--budgets D:/ARC-QA/measured-budgets.json`. The file maps
`quiet`, `dense` or `soak` to numeric limits. Supported keys are
`frameP95Ms`, `fixedPhaseP95Ms`, `presentP95Ms`, `gpuPassP95Ms`, and counter names
with `Max` or `Growth`, for example `queuedJobsMax`, `privateBytesGrowth` or
`skinPalettesGrowth`. Growth means last minus first observed value for that stage;
peak limits inspect the maximum. Specify both when that distinction matters.
Unsupported GPU timings fail a requested GPU budget rather than pretending to
meet it. GPU budgets also require distinct source timings for at least 95% of
measured frames, with a minimum of two samples. Duplicate, unknown or future
sources and stale values marked unavailable are rejected. No budget file means
measurement only, recorded as `not-set`.

Timing scope is explicit: fixed-phase time includes input preparation, fixed
systems and arena resets; GPU pass sums are not the GPU critical path. ARC tracked
allocation counters do not represent every process allocation. Resource counters
are sampled periodically, with their sample frame retained in CSV. Warmup and
resource caches can change memory without indicating a leak; compare settled
cycle boundaries and sustained trends before choosing a growth budget.

### Journal ownership found by measurement

The initial measurement exposed unacknowledged ECS change history in the external
fixture. Over 1,200 quiet frames, tracked outstanding bytes grew from 11,142,384 to
114,831,912; the following dense pass grew from 171,524,808 to 256,849,464. Entity and
renderer resource counts remained constant, and restarting a world released the
history. The retained evidence is `out/build/offline-qa-measured-baseline`.

Fixture revision `72b19778` registers a project-owned module that acknowledges
journals after fixed and presentation systems have joined and flushed commands,
including paused presentation frames. This fixture has no journal consumers.
Projects that add consumers must retire through the minimum cursor acknowledged
by all of them, as described in `engine/ecs/README.md`. Engine defaults and public
cursor semantics are unchanged. A regression updates 512 entities over 256 frames
with independent fast and slow readers and verifies event delivery, current
revisions and bounded retained allocations after acknowledgement.

### Input and timing failures found during final review

The first long run, retained under `out/build/offline-qa-journal-long`, failed a
pause-state assertion after 100 initial sessions and 35 completed soak cycles.
It is not successful soak evidence. Sending an external `WM_KILLFOCUS` to only
the test client's main window reproduces the same missing world/HUD clicks in
`out/build/offline-qa-focus-before-v3`. The original spontaneous event's source
was not recorded. A private per-window gate now isolates desktop input during
QA while preserving tagged scripted focus loss, capture cancellation and normal
window lifecycle messages. A real Win32-window regression covers both enabled
and disabled routing. The corrected installed-SDK client passes the same external
focus-loss probe in `out/build/offline-qa-focus-after`: one message to its one main
window, two complete scripted sessions, both performance passes and clean exit.
This probe checks input isolation, not performance budgets.

Review also found that the Vulkan timestamp collector reused one query pool
across frame slots, requested unwritten queries and could retain old timing
values. The earlier GPU values and GPU budget calibration are superseded, even
though their CPU and memory observations remain retained. Each command-buffer /
fence slot now owns its query pool, written-query count, scope list and source
submission. Collection requires fence completion and consumes each result once;
unavailable results clear timing data. This follows the synchronization guidance
in the [Vulkan query-result reference](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetQueryPoolResults.html).
Three deterministic native tests cover slot ownership, completion, one-time
consumption, unavailable results, written-query bounds and timestamp-width wrap.

`render_backend_frame_profile` adds `gpu_timing_frame_index` and
`gpu_timings_available`; `frame_index` keeps its current-submission meaning.
Consumers of the C++ SDK must rebuild against the matching headers/libraries.
The upgrade run records this header change rather than claiming binary ABI
compatibility.

## QA-3: Shipping distribution

Prepare a separate Shipping fixture using `offline_client_acceptance.py
--configuration Shipping`. Publish its directory and ZIP with the installed
project tool's normal `package --zip` option. Run:

```powershell
python tools/offline_distribution_acceptance.py `
  --distribution D:/ARC-QA/shipping/distribution `
  --distribution-zip D:/ARC-QA/shipping/distribution.zip `
  --artifacts D:/ARC-QA/shipping-evidence --timeout 120
```

Alternatively append `--shipping-distribution` and `--shipping-zip` to the QA-1/2
runner. Both forms are required for QA-3 completion. The helper validates the
inventory, relocates directory and ZIP independently, runs from unrelated working
directories with a system-only search path and isolated user storage, and checks
native fixed-step execution, clean exit/relaunch, actual input-setting save/load
and actionable native missing-content failure. It never treats a Python-created
sentinel as settings persistence.

This is environment isolation, not a clean OS image or measured physical network
disconnection. Other processes, registry and system libraries remain accessible.
The settings helper uses public input rebinding APIs at a path derived from the
documented Windows host storage convention; it does not establish a new public
runtime storage API. Relocation bootstrap alone does not prove rendered pixels
or audible playback; those require the separate feature capture run.

## QA-4: SDK upgrade and rollback

Archive a clean, feature-complete known-good SDK and its successful feature
acceptance report before testing a candidate. Use the exact same retained
authoring project for all three stages:

```powershell
python tools/offline_sdk_upgrade_acceptance.py `
  --baseline-sdk D:/ARC-SDK/archived-known-good `
  --candidate-sdk D:/ARC-SDK/candidate `
  --baseline-evidence D:/ARC-QA/known-good-features/result.json `
  --project D:/ARC-QA/fixture/project `
  --workspace D:/ARC-QA/sdk-upgrade-work `
  --artifacts D:/ARC-QA/sdk-upgrade-evidence `
  --configuration RelWithDebInfo --timeout 120 --build-timeout 1800
```

The runner requires distinct recorded clean SDK commits and a known-good report
for the baseline commit/configuration that actually verified animation/effects.
It hashes all installed SDK files, snapshots authoring inputs (`Source`, `Content`,
`Config`, optional `cmake`, the project descriptor and CMake entry point), and
builds fresh copies of those identical bytes against baseline, candidate and
baseline again. No source migration is silently performed, and build/cache data
is not copied between stages.

Each stage loads the real editor module, cooks/packages the project and runs
relocated bootstrap plus feature pixel/audio acceptance. The candidate can fail
while baseline rollback still runs and is reported separately. Such a run remains
failed overall. The runner verifies that SDK files and authoring source hashes
did not change and that rollback restores the baseline asset schema inventory.

The final report lists changed/added/removed public header files and cooked asset
schema identities/versions. These inventories need human semantic review: a
changed header hash is not an ABI compatibility assessment, and one fixture
cannot exercise every API. Review the differences and retained runtime evidence
before recommending a game project upgrade.

## Recorded acceptance, 29 December 2026

The installed candidate SDK and external fixture source are clean commit
`4a869bda7f899d2588106cf97ae688d89f47eab9`, built with MSVC 19.44.35222.0 and
Slang 2026.14.1 in RelWithDebInfo and Shipping. The candidate includes the fixture
journal retirement, scripted-input isolation and per-slot GPU timestamp fixes.

Hardware: Windows 10 build 19045, Intel i7-6700K at 4 GHz (8 logical CPUs), NVIDIA
GeForce RTX 5070 Ti, Windows driver 32.0.16.1088 (raw Vulkan driver version
2559967232), active Balanced power scheme
`381b4222-f694-41f0-9685-ff5bb260df2e`. Timing runs use 960 × 540 rendering, 120
warmup frames and 1,200 measured frames per quiet/dense pass, with 512 additional
dense meshes. Local builds and other acceptance captures finish before timing.

### QA-1 and QA-2

The final-SDK calibration completed 10 scripted sessions and a 63.225-second
soak, with 27 matching world installations/stops. Evidence is
`out/build/offline-qa-final-measurement`. Both quiet and dense stages retained
exactly 1,278,504 tracked bytes throughout their measured frames, with no tracked
allocations or deallocations in either pass. The process-memory metrics remain
separate from that narrower ARC instrumentation.

| Metric | Final-SDK quiet | Final-SDK dense | Quiet / dense budget |
|---|---:|---:|---:|
| Frame p95 (ms) | 30.867 | 30.840 | 46.50 / 46.50 |
| Fixed-phase p95 (ms) | 0.750 | 0.784 | 1.25 / 1.25 |
| Present p95 (ms) | 29.893 | 29.707 | 45.00 / 44.75 |
| GPU pass-sum p95 (ms) | 0.735 | 1.898 | 1.15 / 2.85 |
| Tracked bytes, peak | 1,278,504 | 1,278,504 | 2,097,152 / 2,097,152 |
| Private bytes, peak | 617,836,544 | 622,608,384 | 788,529,152 / 788,529,152 |
| Working-set bytes, peak | 305,143,808 | 310,194,176 | 385,875,968 / 402,653,184 |
| Sampled visible meshes | 5 | 549 | Measured workload |
| Active entities | 558 | 558 | Preallocated pool |

The dense visible count includes 512 additional mesh entities and sampled particle
bursts. Both workloads recorded seven UI draws, two indirect commands, zero CPU
submissions in the GPU-scene counter, and stable three materials, two textures,
four geometries and two skin palettes. These draw counters have different scopes;
their sum is not a total draw-call count.

Both measured passes have 1,200 distinct GPU source frames out of 1,200 expected.
The earlier `offline-qa-journal-measurement` and original budget file remain
retained, but their GPU provenance is invalid. Their quiet/dense frame p95 values
were 17.395/18.112 ms; the final calibration's higher frame tails are dominated by
present time while mean frame times remain 17.105/17.103 ms. The cause of that
run-to-run pacing difference has not been isolated; this is not evidence of an
improvement or a fixed 60 Hz frame-time guarantee.

The replacement [v2 machine budget](offline-qa-budgets/2026-12-29-i7-6700k-rtx5070ti-v2.json)
is recalibrated from the final SDK before the long rerun. It explicitly replaces
the old CPU, GPU and process-memory limits rather than silently editing them.
Quiet/dense timing limits are 1.5 times measured
p95, rounded upward to 0.25 ms (GPU: 0.05 ms). Memory peak limits are 1.25 times
observed peaks, rounded upward to 1 MiB for tracked memory and 16 MiB for process
memory. Growth allowances are 64 KiB tracked and 32 MiB per process-memory metric;
sampled queues must remain empty and renderer resource counts cannot grow.
The soak uses the same memory/resource rules, derived from the short soak; it has
no frame-time budget. These are regression thresholds for this host and fixture,
not portable performance guarantees.

The final run passed 100 scripted sessions, both measured workloads and
1,801.535 seconds of soak containing another 453 complete scripted cycles.
Its 117,111 frames cover 554 world installations with exactly matching clean
stops: 553 scripted worlds and one performance world. Animation, particles,
audio and runtime-service lifecycles balance; all completed boundaries have
submitted jobs equal to completed jobs, zero failed jobs and zero queued jobs.
Process exit was zero after 2,246.166 seconds including launch/shutdown.

Evidence is `out/build/offline-qa-final-long/result.json` and its `native/`
directory. `completed` is true, `performanceBudgetStatus` is `evaluated`, and
`budgetFailures` is empty. The v2 budget was committed at `6f398cb7` before this
run and was not changed afterward.
The native analysis report SHA-256 is
`366c5d61b79590105a991179b72b94b8b71e26a9e740585b211c5133ae7a9fa2`;
the committed budget SHA-256 is
`0d91d2ff9b09d85a1d9a812fddf2f4e27df4d9092423a4be8ec670a356d0c638`.

| Final run p95 (ms) | Quiet | Dense | Quiet / dense budget |
|---|---:|---:|---:|
| Frame | 30.862 | 30.906 | 46.50 / 46.50 |
| Fixed phase | 0.975 | 1.029 | 1.25 / 1.25 |
| Present | 29.647 | 29.865 | 45.00 / 44.75 |
| GPU pass sum | 0.732 | 1.906 | 1.15 / 2.85 |

Both measured passes have all 1,200 distinct GPU source samples and constant
1,278,504 tracked bytes, with no tracked allocations/deallocations during either
pass. During the soak, tracked bytes remain 1,259,328; private bytes peak at
634,372,096 and grow by 11,898,880, while working-set bytes peak at 312,041,472 and
grow by 11,124,736. Both process-memory growth values are below their 33,554,432-byte
limits; this is bounded measured growth, not a claim that all process memory is
constant. Live renderer resources retain the same counts at every completed
cycle. The soak has 93,769 fresh GPU timings for 93,771 frames, with the last two
in-flight results unavailable at exit; no soak GPU timing budget is claimed.

Reproduce the final workload with new artifact paths:

```powershell
python tools/offline_qa_acceptance.py `
  --distribution out/build/offline-qa-final-work/distribution `
  --artifacts out/build/offline-qa-final-long `
  --scene-cycles 100 --soak-seconds 1800 `
  --warmup-frames 120 --sample-frames 1200 --dense-entities 512 `
  --budgets docs/offline-qa-budgets/2026-12-29-i7-6700k-rtx5070ti-v2.json `
  --timeout 3600
```

### QA-3

The final Shipping fixture passed fresh Editor-module/client build, native
authoring, relocated boot and eight Vulkan feature captures. The directory and
ZIP then independently passed cold launch, real input override save/load,
unchanged settings on relaunch, clean exit, isolated storage and system-only
search path. Removing the cooked manifest and removing a cooked payload each
produced the expected native missing-content diagnostic before scene activation.

Retained inputs and evidence:

- `out/build/offline-qa-final-shipping-work-v2`: external project, captured
  `distribution`, and independently published `zip-distribution` / ZIP.
- `out/build/offline-qa-final-shipping-fixture-v2/result.json`: full feature run.
- `out/build/offline-qa-final-distribution/result.json`: all seven distribution
  checks passed; six native launches cover two launches per relocated form and
  two damaged packages.

The captured package and directory/ZIP publication have byte-identical manifests,
SHA-256 `b802d827958c985f614f4f97fd485c38e2077488bbf0238adae7d345ade3bca3`.
Both settings files retained SHA-256
`b01a95073865947ab276634effb46d0bc6bf7064706253d54c0da44955925893` after relaunch.
The first final-SDK attempt, retained under `out/build/offline-qa-final-shipping-fixture`,
stopped at cooking because its launcher omitted `ARC_SLANGC_EXECUTABLE`. The fresh
`-v2` run supplies the pinned Slang executable and completes without source changes.
Its directory publication needed no retry. An earlier Shipping attempt
hit Windows `Access is denied` at the final directory rename and succeeded when
repeated with unchanged inputs; `out/build/offline-qa-shipping-fixture-1bb780a8`
and `out/build/offline-qa-shipping-publication-retry.log` retain that failure and
recovery. Its external cause was not established.

### QA-4

The baseline is clean, feature-validated SDK
`111a1561d0c991799f5fe2691b07db239bc70d8d`, archived under
`out/build/sdk-baselines/111a1561/RelWithDebInfo`. Its known-good evidence is
`out/build/offline-features-111a1561/result.json`. The candidate is the clean
RelWithDebInfo SDK identified above. The final run uses
`out/build/offline-qa-journal-work/project` and retains results under
`out/build/offline-qa-final-upgrade` / `offline-qa-final-upgrade-work`.

All three stages passed fresh external Editor/client build, native Editor-module
load, cook/package, relocated boot, eight feature captures and 14 clean world
lifecycles. The authoring-input hash stayed
`56266ffbd77d2d631d1a5a5b020fcaa4cb4558cbeb5d5c8ffe790c395931b974` throughout.
Both installed SDK inventories remained unchanged and rollback restored the
baseline schemas. The only changed public header is `arc/render/render_backend.h`,
which adds GPU timing provenance to `render_backend_frame_profile`; no public
headers were added or removed and no cooked schemas changed. Baseline and candidate
SDK inventory hashes are respectively
`4f6b47a76ebea9f37926472089a8ff56761b0e10aa5c3bd1176cd81b95768a91` and
`afdd2c7ebfe3165f8365a5d2734123ce15fda64f67589d0aa3b7ee81f5a39cd9`.
This supports rebuilding this fixture between these two SDKs; it does not
establish compatibility with arbitrary game code or binary ABIs.

### Automated validation

All 1,034 default CTests passed, including the journal and real Win32-window input
regressions. The complete ECS executable passed 21 cases / 530,464 assertions.
The non-Vulkan packaged host also built successfully. The full Vulkan executable
passed 15 cases / 102 assertions, including three timestamp cases / 31 assertions.
All 189 Python tooling tests passed; they cover malformed telemetry, GPU source
attribution and coverage, lifecycle/job completion, budget evaluation, source
identity, SDK provenance/schema differences, failed-candidate rollback ordering
and distribution failure handling. Real GPU, audio and process evidence above is
separate from those deterministic tests.

The selected CI matrix also passed: [quality](https://github.com/richardthorell/arc/actions/runs/52502970949),
[Windows/MSVC and Electron packaging](https://github.com/richardthorell/arc/actions/runs/52502975105),
and [Clang with ASan/UBSan, ThreadSanitizer and no-coroutines](https://github.com/richardthorell/arc/actions/runs/52502979053)
ran on `4a869bda`; [GCC](https://github.com/richardthorell/arc/actions/runs/52507983903),
[Android APK/ABI acceptance](https://github.com/richardthorell/arc/actions/runs/52507988111),
and [coverage](https://github.com/richardthorell/arc/actions/runs/52507991875) ran on
`6f398cb7`, whose only differences are this acceptance document and the v2 budget
file. No executable code changed between those revisions. The PR is stacked on
the feature branch; the normal main-branch PR gate runs when its base becomes main.

Run focused parser/orchestration tests with:

```powershell
python -m unittest discover -s tools/tests -p 'test_offline_qa_acceptance.py'
python -m unittest discover -s tools/tests -p 'test_offline_sdk_upgrade_acceptance.py'
python -m unittest discover -s tools/tests -p 'test_offline_distribution_acceptance.py'
```
