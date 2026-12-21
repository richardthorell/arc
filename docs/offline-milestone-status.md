# Offline milestone acceptance status

This tracks the revised **ARC engine development for offline 3D play** brief
(19 December 2026), which supersedes the earlier multiplayer-oriented brief.
Selectors below are acceptance areas, not new GitHub issues or estimates of
remaining effort. Existing systems can satisfy parts of an open area without
having passed its complete external-project acceptance.

Baseline: main `ebb2c0a0` includes #1258 through #1264. This batch validates
GFX-4, bringing the total to **11 of 22 acceptance areas validated, 11 open**.
This count is not a percentage of engineering effort. Detailed commands and evidence limits are in
[offline client acceptance](offline-client-acceptance.md) and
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
| DATA-1 | Open: project-defined data asset authoring/reference/cook/load, rename, missing-reference and migration acceptance. |
| PLAY-1 | Open: independent runtime prefab instances, child-reference remapping, shared assets and stable spawn/despawn cycles. |
| PLAY-2 | Open: fixture-driven public visibility/material/lifecycle service access and restart/reload cleanup. |
| PLAY-3 | Open: filtered queries and static navigation around blockers, clearance/unreachable cases and measured scaling. |
| ANIM-1 | Open: imported/cooked rig and clips rendered on independent instances, transitions, events and attachments. |
| FX-1 | Open: spatial audio and bounded particles from project events, device failure, timing and reset cleanup. |
| TOOLS-1 | Open: optional Development material update with last-good rollback and offline package independence. |
| QA-1 | Open: complete neutral offline interaction fixture, repeated sessions and longer soak. |
| QA-2 | Open: representative workloads, hardware-recorded CPU/GPU/memory budgets and comparisons. |
| QA-3 | Open: complete relocated Shipping distribution acceptance without SDK/editor/service/cache, including settings, errors and relaunch. |
| QA-4 | Open: same fixture against pinned and candidate SDKs, API/schema changes and demonstrated rollback. |

The next feature acceptance is **DATA-1**: project-defined data asset
authoring/reference/cook/load, rename, missing-reference and migration checks.
UI-2 and GFX-3 demonstrate the visible selection/value-update/pause loop;
GFX-4 adds repeatable moving-camera references in a relocated Windows Vulkan
Development client. Complete Shipping acceptance
remains QA-3; this is not a complete offline game or match.
Navigation, animation, audio, VFX, scene queries and prefab
primitives already exist in the engine; their presence alone does not close the
end-to-end acceptance areas above.
