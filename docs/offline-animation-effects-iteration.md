# Offline animation, effects and material iteration

This batch implements the ANIM-1, FX-1 and TOOLS-1 feature slices from the revised
offline-engine plan. QA-1 through QA-4 remain a separate milestone and PR. The
short lifecycle and functional checks here do not claim the full interaction
soak, performance budget, Shipping relocation or SDK upgrade/rollback acceptance.

## ANIM-1: imported animation in a packaged client

The existing GLB mesh cooker additionally produces an `animation` artifact for
supported animated meshes when the asset's `.arcmeta` sets
`"settings": {"cookAnimation": true}`. Existing static mesh imports keep their
behavior even if the source contains clips outside this bounded subset. Opted-in
animation imports fail explicitly on unsupported rigs or missing clips.
The version-one artifact contains a weighted mesh,
parent-before-child skeleton, inverse-bind matrices, clips and event metadata.
Source joint indices and tracks are remapped together. The decoder needs no
source files, and the runtime consumes the existing engine animation evaluator.

`runtime_animation_service` owns one shared mesh/material/rig resource and
independent evaluation and skin palettes for its bound entities. It uploads
current and previous matrices through the renderer, crossfades between clips,
reports crossed events, and exposes model-space joint matrices for attachments.
World/renderer attachment and detachment are explicit; retired entities release
their palettes, and world teardown releases the shared resources.

The external fixture generates a two-joint GLB with reversed source joint order,
`idle`, `move` and `action` clips, two independent purple instances and a hand
attachment. A fixed-tick sequence changes their clips at different times. CPU
reference skinning verifies the weighted geometry, while packaged Vulkan captures
must establish that the visible rig silhouettes change.

The supported import path is one embedded GLB mesh and skin with TRS joints and
LINEAR channels. It uses the existing normalized quaternion interpolation
contract. Unsupported interpolation, morph channels, non-joint ancestors,
transformed mesh nodes and non-uniformly scaled parent joints fail explicitly.
The artifact is uncompressed and bounded; this is not a general animation graph,
FBX clip import, retargeting, IK or root-motion implementation. See
[the animation runtime contract](animation-runtime-foundation.md).

## FX-1: audio and a bounded particle fallback

Audio cooking validates mono/stereo PCM WAV input and packages it by GUID. The
existing miniaudio integration decodes owned PCM once and mixes independent
voices with gain, pitch, looping, position and listener-relative attenuation.
Limits bound clips, voices and decoded storage; finished voices, explicit stops
and world shutdown release ownership. The offline device mode uses the same
decoder/mixer with caller-owned sample output, enabling deterministic left/right,
duration, repeated-playback and cleanup checks without audio hardware.

The fixture loads an original generated tone through the public packaged-content
service. The P-key project event triggers both positional playback and a particle
burst. Device callback counters establish non-silent samples delivered to a
device callback when an output device is available. They do not establish sound
from physical speakers. An unavailable device is reported and the fixture uses
the explicit offline fallback. Streaming, compressed audio cooking, DSP graphs,
occlusion and device hot-plug recovery remain outside this slice. See
[the audio module contract](../engine/audio/README.md).

Particles use a deterministic CPU emitter with bounded capacity, seeded burst
velocity, lifetime expiry, world/local space and constant acceleration. A scene
adapter reuses ordinary mesh entities and shared mesh/material handles; it does
not add backend-specific concepts to the emitter. Visible particles shrink with
age and return to the bounded pool when they expire. This is an opaque mesh
fallback, not billboard transparency, GPU simulation, authored effect graphs or
large-workload performance acceptance. See
[the VFX module contract](../engine/vfx/README.md).

## TOOLS-1: saved material parameters during Development Play

The trusted editor C9 publication path reuses the sealed Play scene when a
registered material or material-instance asset is saved. Saves are debounced and
published as complete new verified content generations. The running Development
client discovers and acquires the candidate asynchronously, keeping the active
world and current materials while acquisition is pending.

This implementation deliberately accepts a narrow saved-parameter subset.
Candidate package identity, target, roots, dependency graph, artifact identities
and non-material bytes must remain compatible. Shader, texture, scene, dependency
or material-layout/routing changes require a Play restart. Saved numeric
material-instance overrides are the primary acceptance case; unsaved graph edits
and live shader recompilation are not part of this feature.

The presenter validates every replacement before enqueueing uploads and keeps
material handles stable. A rejected candidate restores the prior catalog provider
and material resources. Interrupted network acquisition retains the active
generation and retries the same saved generation after connectivity returns.
This reuses the existing trusted Development pairing and C9 content path; it does
not enable remote updates for ordinary Shipping packages.

The acceptance runner builds the normal offline package with
`ARC_ENABLE_LIVE_PLAY_DEV=OFF` and a separate paired Development package with it
enabled. The offline package boots without C9; the paired entrypoint retains its
required protected launch handoff from the editor.

## Validation record

Validated on Windows 10 x64, Intel Core i7-6700K and NVIDIA GeForce RTX 5070 Ti
(driver 32.0.16.1088), using MSVC 19.44 and Slang 2026.14.1. The clean installed
RelWithDebInfo SDK records commit `111a1561d0c991799f5fe2691b07db239bc70d8d`.
The external project uses installed public headers/libraries and generated assets.

- The standard native build and all 1,031 CTests passed. The subsequently added
  particle-bounds regression and both existing particle adapter tests also passed.
  The full native editor suite passed 189 cases / 29,700 assertions. The missing
  Slang case now skips explicitly instead of dereferencing an absent program.
- Editor publication/schema regression tests passed 22 cases; TypeScript and
  targeted ESLint/format checks passed. The existing tooling and capture-verifier
  tests cover malformed inputs and frozen-animation false positives.
- A fresh external Editor module and client built, Inspector save/reopen and two
  Play sessions passed, and cooked rig/clips/audio booted from a relocated package.
- Eight feature captures prove two independent skinned actors and the attachment
  move: 184 / 734 actor pixels and 23 attachment pixels change outside other moving
  features, with at least an eight-level RGB channel difference. Particle coverage
  is nonzero after bursts and zero after each expiry. All 14 worlds report clean
  particle, animation and audio teardown; both active worlds complete transition
  checks. Actual device callbacks report 38,280 non-silent samples.
- Six material captures in one process verify saved red/blue/recovered colors,
  malformed-source retention, unsupported texture-change rejection and interrupted
  transfer recovery. All 441 sampled pixels change for each accepted color update;
  rejected updates change zero sampled pixels. This comparison uses manual
  exposure, disabled AA and fixed render scale; temporal rendering remains covered
  by the separate GFX-4 acceptance.

Evidence: `out/build/offline-features-111a1561/result.json`, its `features/captures`
and `materials` directories, `out/build/offline-features-85a28a21-ctest.log`,
`out/build/offline-particle-bounds-tests.log`, and
`out/build/offline-editor-guard-suite.log`. The installed baseline is archived at
`out/build/sdk-baselines/111a1561/RelWithDebInfo` for the separate QA upgrade run.
One paired-package publication encountered a Windows access-denied directory
rename. Repeating publication with unchanged build/cook inputs succeeded; the
retained report records that resumed orchestration and its original failure log.

The runs found and fixed typed WAV cooking, GLB hierarchy parsing, pre-start
audio registration, particle prototype bounds, and a Vulkan bindless eligibility
mismatch that skipped skinned color draws after their depth draws. Missing-device
tests inject context/open/start failures and exercise real offline decode/mixing;
physical speaker output and device unplug/replug are not claimed.

The generated fixture lives in `tests/fixtures/offline-client`; the orchestration
uses `tools/offline_client_acceptance.py`. No external binary art is vendored.
