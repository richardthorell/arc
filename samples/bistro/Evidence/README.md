# Bistro diagnostic evidence

These diagnostic captures were inspected on 2026-12-31 while developing PR #1277.
They are not approved reference images or release acceptance.

![Street material diagnostic after sky calibration](street-diagnostic.png)

![Interior material diagnostic after sky calibration](interior-diagnostic.png)

The image uses the original ORCA Bistro exterior and wine interior, with ARC's
authored material instances. All 3,880 material sections (4,152,443 triangles)
were submitted. Vulkan validation was enabled and the capture reported zero
validation errors in each captured frame. See [street-diagnostic.json](street-diagnostic.json)
and [interior-diagnostic.json](interior-diagnostic.json) for camera, exposure,
executed material paths and configuration. Shadows were enabled. The sky and
its coarse diffuse fallback now share a radiance multiplier and day/night
attenuation. This fallback is unoccluded ambient lighting, not indirect GI.

All ten initial bookmarks completed with nine diagnostic channels each; the
[matrix](capture-matrix.json) records their actual placements and results.
Readback publication now uses immutable snapshots after a reproduced data race
between capture queries and presentation. A concurrent-query Vulkan regression
passes, along with the full 44-test Vulkan suite and 272 renderer tests.

The images expose unresolved work: foliage and transparent/metallic surfaces
need material review, and establishing/bar/overview placements needed adjustment.
The revised bookmarks still need new captures. The editor exhausted memory after
the completed matrix; its dump identified hierarchy polling growing the ECS
change journal through mutable reads and quadratic sibling walks. Const snapshot
reads and linear sibling enumeration address that finding, with a regression
under validation. No traversal, packaged run, sustained performance or stability
result is accepted yet. Captures never update golden references.

Hardware: NVIDIA RTX 5070 Ti, driver 610.88, 16 GB VRAM; Intel i7-6700K,
4 cores/8 threads; 16 GB system RAM; Windows 10 Home build 19045. This was a
RelWithDebInfo editor diagnostic run with readbacks and validation, not a Shipping
benchmark. Concurrent builds exhausted system commit headroom and failed with
out-of-memory errors. Subsequent capture and timing work must run separately from
compilation. The matrix was run without concurrent builds, so its later memory
failure is a separate reproduced editor defect rather than build contention.

Environment artwork: Amazon Lumberyard Bistro, distributed by NVIDIA ORCA under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original attribution and
notices are preserved in `Content/Source/Bistro` and described in the sample's
source manifest. This image is a modified rendering produced by ARC with its own
material, lighting and camera setup; it is not an NVIDIA reference rendering.
