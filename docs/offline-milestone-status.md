# Offline milestone acceptance status

This tracks the revised **ARC engine development for offline 3D play** brief
(19 December 2026), which supersedes the earlier multiplayer-oriented brief.
Selectors below are acceptance areas, not new GitHub issues or estimates of
remaining effort. Existing systems can satisfy parts of an open area without
having passed its complete external-project acceptance.

Baseline: main `2e7e35ee` includes the earlier offline batches through #1266.
The ANIM-1, FX-1 and TOOLS-1 batch brings the total to
**18 of 22 acceptance areas validated, 4 open**.
This count is not a percentage of engineering effort. Detailed commands and evidence limits are in
[offline client acceptance](offline-client-acceptance.md),
[offline gameplay acceptance](offline-gameplay-acceptance.md),
[animation/effects/material acceptance](offline-animation-effects-iteration.md) and
[Windows Development builds](windows-development-builds.md).

| Area | Acceptance status / remaining work |
|---|---|
| LOCAL-1 | Validated: fresh external project, installed SDK, shared Editor/client code, saved scene cook, SDK provenance. |
| LOCAL-2 | Validated: native Inspector 73, save/reopen, two editor Play sessions and relocated client report 63; stable-ID/migration/rollback tests. Electron pointer automation is not covered. |
| LOCAL-3 | Validated: fresh automatic Build/Play, real frame-1 captures of saved and unsaved transforms, unchanged source bytes, Stop/repeat, profile reorder and existing stale/failure/Shipping restrictions. |
| LOCAL-4 | Validated: transactional A/B replacement and failed-load rollback tests; twelve packaged GPU restarts, resource stability and world-qualified stale handles. This does not close the broader asynchronous bundle-streaming issue #992. |
| GFX-1 | Validated: generated binary glTF mesh, checker texture and tinted material instance render above the lit floor in a relocated package; object-specific captures prove movement, twelve restarts and resize/minimize/restore. Windows Vulkan RelWithDebInfo evidence; Shipping distribution remains QA-3. |
| GFX-2 | Validated: public C++ SDK camera selection, pose/projection/zoom, project/unproject and rays; perspective/orthographic, aspect/DPI, viewport offsets, parent transforms and behind-camera cases. Relocated GPU captures match public projection after selection, scene restarts and resize. Stable Editor C ABI camera access remains outside this acceptance. |
| INPUT-1 | Validated: relocated public-SDK fixture resolves pointer rays to the cooked imported entity or a ground position; one action per press across zero/multiple ticks, focus-loss cancellation, UI consumption and paused routing. Framework tests cover presentation delivery, scope rollback and teardown. Uses project-supplied conservative bounds and deterministic event injection; rendered widgets remain UI-1/UI-2. |
| UI-1 | Validated: FreeType atlases, native packaged text/icons/quads, nested clipping, painter order, 1×/2× scale and world anchors. Fifteen Vulkan captures verify 64 repeated labels in five UI draws, three resident images, object movement, twelve restarts and resize. Uses an original embedded bitmap fixture font; shaping, font asset authoring and widgets remain separate work. |
| UI-2 | Validated: public anchored layout, clipped hit regions, focus, button activation, pointer capture/cancellation, live numeric HUD updates and a usable paused menu. Thirteen additional packaged Win32/Vulkan captures cover drag-out, focus/capture loss, keyboard resume, resize and restart. |
| GFX-3 | Validated: project-owned conservative selection bounds and ground ring use existing world-overlay rendering. Captures verify visibility, resize and removal on restart with stable resource counts; CPU construction/presentation samples and primitive counts are recorded. Optional secondary-camera UI view remains deferred until needed. |
| GFX-4 | Validated: 42 packaged Vulkan captures across two fresh processes cover moving elevated cameras, lighting, shadows, manual/automatic exposure, ordered translucency and disabled/FXAA/TAA. Fixes blended depth writes, unlit forward lighting, scene classification and packaged AA overrides/reporting; records 444 capture-free pacing samples per run. Windows Development evidence, not approved golden images or hardware budgets. |
| DATA-1 | Validated: native Inspector value 37 exported as a typed definition, renamed, cooked and loaded by GUID from the relocated client. Tests cover dependency inclusion, missing/type-invalid references and stable-field migration. Standalone Electron data editing remains separate work. |
| PLAY-1 | Validated: independent runtime C++ template instances, remapped child references, shared immutable assets and 256 tracked spawn/despawn cycles with stale-handle rejection and stable resident allocation. Importing authored `.arcprefab` archives into runtime templates remains separate work. |
| PLAY-2 | Validated: public material overrides, visibility and deferred operations; 14 packaged sessions pair installation/stop callbacks and retire material instances. Native tests cover stopped/active Play reload and fix repeated DLL staging collisions. Parameter edits are checked through API/render extraction; no new changed-material pixel baseline is claimed. |
| PLAY-3 | Validated: radius/directional queries match independent references at 256/2,048/8,192 moving entities. Sixty-four agents route around static blockers with clearance and unreachable checks. Timings are recorded; navigation is a flat-surface solver for small layouts, not a navmesh/terrain pipeline. |
| ANIM-1 | Validated: opt-in GLB rig/clip cooking, two independent GPU-skinned instances, transitions/events, moving attachment and 14 clean world lifecycles. Bounded LINEAR/TRS import; broader animation graph/retargeting remains outside this slice. |
| FX-1 | Validated: cooked spatial WAV playback and bounded CPU mesh particles from project events, real non-silent device callbacks, burst admission/expiry, reset cleanup and injected device failures with offline recovery. Physical speakers/hot-plug and GPU particle graphs are not claimed. |
| TOOLS-1 | Validated: saved numeric material updates visibly apply in one paired Development process; bad cooks and unsupported texture changes retain exact sampled colors, interrupted transfer recovers, and an independent offline package boots without C9. |
| QA-1 | Open: complete neutral offline interaction fixture, repeated sessions and longer soak. |
| QA-2 | Open: representative workloads, hardware-recorded CPU/GPU/memory budgets and comparisons. |
| QA-3 | Open: complete relocated Shipping distribution acceptance without SDK/editor/service/cache, including settings, errors and relaunch. |
| QA-4 | Open: same fixture against pinned and candidate SDKs, API/schema changes and demonstrated rollback. |

The separate next batch is **QA-1 through QA-4**: longer integrated sessions,
measured hardware budgets, Shipping distribution and SDK upgrade/rollback.
These results establish individual offline capabilities,
not a complete offline game or match. The broader linked GitHub roadmap tickets
remain open where their scope extends beyond these acceptance areas.
