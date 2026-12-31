# Shipping baseline — 2026-12-31

Measured on the RTX 5070 Ti (16 GB, driver 610.88), Intel i7-6700K
(4 cores / 8 threads), 16 GB RAM, Windows 10 Home build 19045. The installed-SDK
Shipping package ran the authored 48-second camera route for 60 measured seconds
after 10 seconds of warmup. Validation and capture readbacks were disabled;
no native builds ran concurrently. The driver pipeline cache was already warm
from diagnostic captures, so startup numbers are not cold-cache results.

| Native resolution | Average FPS | 1% low FPS | Median ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1920 × 1080 | 23.53 | 8.92 | 40.15 | 54.11 | 92.16 |
| 2560 × 1440 | 22.44 | 9.56 | 42.41 | 55.65 | 89.56 |

The 60 Hz target is **not met**. Mean extraction/submission costs were
10.09/7.73 ms at 1080p and 9.89/10.41 ms at 1440p. Backend presentation,
including command recording and waits, averaged 24.23/23.81 ms. Completed GPU
pass sums averaged 5.15/6.29 ms; they are not GPU critical-path duration.
Separate presentation waits and triangle counts remain unavailable.

Startup/hydration took 6.88/8.13 seconds, followed by 2.12/2.54 seconds for first
presentation. Sampled peak private memory was 8.03/8.37 GB. The longest observed
frames were 192.39/131.87 ms. The native runtime reported simulation catch-up
limits on some slow frames. These results do not establish paced delivery,
30-minute stability, physical walking or editor Play/Stop acceptance.

[Full reports and machine identity](baseline-2026-12-31.json),
[1080p frames](baseline-1080p-frames.csv),
[1440p frames](baseline-1440p-frames.csv).

## Repeat after depth and hierarchy corrections

The hierarchy change avoids emitting changes for static components while keeping
derived bounds current. Its focused regression failed before the fix; all 169
integrated scene tests pass afterward. The second package also includes the
unbiased camera-depth correction confirmed by the reviewed awning capture.
The repeat uses the same hardware, route, warmup and measurement duration.

| Native resolution | Average FPS | 1% low FPS | Median ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1920 × 1080 | 23.10 | 9.45 | 40.63 | 56.96 | 93.42 |
| 2560 × 1440 | 22.55 | 11.84 | 42.75 | 56.10 | 69.29 |

Mean extraction falls to 9.12/8.79 ms and sampled peak private memory to
7.34/7.64 GB. Total frame time is essentially unchanged; these single repeats
do not establish a frame-rate improvement. GPU pass sums average 3.23/4.10 ms.
No 60 Hz or paced-delivery acceptance is claimed.

[Repeat reports and machine identity](corrected-2026-12-31.json),
[1080p frames](corrected-1080p-frames.csv),
[1440p frames](corrected-1440p-frames.csv).

These reports precede the new CPU API timings and submitted-triangle counters;
their missing fields are retained honestly rather than reconstructed later.

## Thirty-minute camera stability run

The corrected Shipping package completed 1,800 measured seconds and 40,387
frames, then exited successfully. Sampled private memory peaked at 7.32 GB and
ended at 6.70 GB. The retained memory samples show the initial allocation peak
falling and then holding near 6.7 GB; this is not a proof of leak freedom.

This exercised the inspection camera route. Character walking remains a
separate acceptance gate. Validation and captures were disabled. Small editor
JavaScript tests and Python checks ran alongside this soak, so its frame times
are diagnostic; use the isolated runs above for performance comparisons.
Simulation catch-up warnings occurred, and no paced 60 Hz result is claimed.

[Soak report and machine identity](camera-soak-2026-12-31.json),
[Sampled memory trend](camera-soak-memory.csv).

## CPU API timing breakdown

A fresh Shipping package with the API counters measured the same 60-second
inspection route after ten seconds of warmup. No build, screen recording,
capture readback or validation ran concurrently.

| Native resolution | Average FPS | 1% low FPS | Median ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1920 × 1080 | 24.49 | 11.16 | 39.17 | 49.65 | 69.90 |
| 2560 × 1440 | 21.02 | 8.68 | 45.06 | 62.07 | 103.69 |

Mean CPU extraction/submission/backend work was 8.71/7.82/23.87 ms at 1080p
and 9.32/11.41/26.30 ms at 1440p. Mean swapchain acquisition was about 0.010 ms,
frame-fence waits 0.005 ms, submission resource waits 0.010 ms, queue submission
0.33/0.37 ms, and queue presentation 0.068/0.072 ms. The measured API calls do
not explain most of the frame cost. CPU extraction and backend preparation/
command recording are the next profiling targets; preparation may contain
additional waits not isolated by these counters.

The scene submits 4,122,953 conventional triangles before GPU visibility,
matching the aligned authored assembly. This excludes repeated shadow/depth
commands and does not report GPU-visible triangles. Four shared compiled
material pipelines were created on first presentation, taking 25.20/20.21 ms;
these counters exclude other pipelines and offline shader compilation.
Sampled peak private memory was 7.34/7.67 GB, and mean completed GPU pass sums
were 5.18/6.31 ms. These repeats do not establish a frame-rate improvement or
the 60 Hz target.

[Profiled reports and machine identity](profiled-2026-12-31.json),
[1080p frames](profiled-1080p-frames.csv),
[1440p frames](profiled-1440p-frames.csv).

## Thirty-minute physical walking stability run

The Shipping `walk-route` run completed 1,800 measured seconds, 43,503 frames,
73 complete street/interior/return laps and 879 waypoints, then exited with code
zero. The character was grounded at completion. The route feeds the normal
semantic input, acceleration, Jolt capsule collision and interpolated camera;
it never teleports past obstacles. A stalled waypoint or fall below the recovery
height fails the run.

The owned window was minimized for three seconds and restored during the run;
both window states were observed and traversal continued. Sampled private memory
peaked at 7.30 GB and ended at 6.72 GB. This finite run does not prove leak freedom.

Validation and captures were disabled. Light scripting and GitHub work ran
concurrently, and minimize/restore contributes a three-second frame interval.
There were simulation catch-up warnings. These timings are diagnostic; use the
isolated runs above for performance comparisons. No native build or second
renderer ran concurrently. Manual input/motion review and repeated editor
Play/Stop remain separate acceptance checks.

[Walking report, machine identity and window lifecycle](walking-soak-2026-12-31.json),
[Sampled memory trend](walking-soak-memory.csv).
