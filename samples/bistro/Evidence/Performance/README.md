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
