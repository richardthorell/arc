# Windows Development builds

Blank 3D and Rendering Sample projects have two independent Windows client
profiles: `windows-x64-vulkan` uses Shipping, and
`windows-x64-vulkan-development` uses RelWithDebInfo. Select the Development
profile in the editor's Build workflow for an explicit build, or press Windows
Standalone Play to build it automatically. Play runs incremental compilation,
cooking and publication before capturing the unsaved authoring scene through
the private baseline and cooked-content service. It never falls back to an old
executable when the current build fails.

The Windows adapter supports Debug, RelWithDebInfo, and Shipping Vulkan client
profiles. It resolves the SDK for the selected configuration and uses a separate
project CMake directory for each build identity. Development enables
`ARC_ENABLE_LIVE_PLAY_DEV=ON`; Shipping explicitly disables it. A failed build
leaves the previous published generation intact.

The native package command and Windows directory finalizer accept the same
three configurations. Cooked content must match the selected profile and its
Shipping or Development cook configuration; the published distribution retains
the exact Debug, RelWithDebInfo, or Shipping build identity.

## SDK requirements

Source editor builds prepared by `run_editor.py` or the `editor-vulkan` preset
enable `ARC_BUILD_LIVE_PLAY_DEV=ON`. Configure older engine build trees with that
option before rebuilding `arc-development-sdk`. The generated
`arc-development-sdk.json` reports whether the Windows Development entry was
configured, and the editor prepares the requested configuration from that exact
engine build tree.

An installed SDK must contain `ARCTargets-<configuration>.cmake` for the requested
configuration. Development also needs both `ARC::LivePlayDev` and
`ARC::PlatformWindowsLivePlayEntry`. Missing configurations are rejected instead
of allowing CMake to substitute a Shipping archive. SDK imports preserve an
explicit Development-only configuration list.

## Existing projects

Existing descriptors are left unchanged. In Project Settings, add a cook profile
with a unique ID, platform `windows`, architecture `x86_64`, renderer `vulkan`,
configuration `RelWithDebInfo`, and the same texture settings as the existing
Windows client profile. Keep the existing Shipping profile and startup scenes.
Ensure the Windows Vulkan target, runtime module, and RelWithDebInfo build
configuration are enabled, then build the new profile.

Projects with older custom CMake entry code must link
`ARC::PlatformWindowsLivePlayEntry` when `ARC_ENABLE_LIVE_PLAY_DEV` is enabled,
as the current templates do. Runtime output registration checks that dependency
before publication, including through wrapper targets. Ignoring the option
cannot publish a package falsely labelled as Development-capable.

Standalone Play selects a matching client profile for the host architecture and
project renderer, preferring RelWithDebInfo over Debug. Shipping, headless,
disabled-target, and other-architecture profiles are excluded regardless of
descriptor order. Multiple profiles at the preferred configuration are reported
as ambiguous; keep one matching profile for the automatic Play selection.

Older published packages without Development metadata must be rebuilt. Launch
checks compare project, engine version, role, target, architecture, renderer,
profile, and configuration before starting the process. Ordinary Shipping
packaging and in-editor Play retain their existing workflows.

## Verification

The Windows CI build enables the Development bridge. The installed SDK smoke
builds a fresh Blank 3D client in a separate RelWithDebInfo-only CMake directory,
links its Development entry, and checks its registered runtime output. Editor
tests cover profile order, headless profiles, missing SDK configurations,
Shipping isolation, stale publications, and failure retention.

The Windows editor publication smoke creates a fresh project from the installed
SDK and runs the actual Build workflow through compilation, cooking, packaging,
publication, and standalone executable resolution. It verifies that authored
project and CMake files remain unchanged. Run it with `npm test --prefix editor
-- src/main/windowsDevelopmentBuild.smoke.test.ts`, setting
`ARC_WINDOWS_BUILD_TEST_SDK`, `ARC_WINDOWS_BUILD_TEST_CMAKE`, and
`ARC_WINDOWS_BUILD_TEST_VS` to the installed Development SDK, CMake executable,
and Visual Studio installation respectively.

Build preparation reports `starting` before a child exists. Stop, project
switch/close and editor shutdown cancel that attempt's build and wait for
cleanup. A baseline activation failure stops the child and releases the private
content server. Shipping and local viewport Play retain their existing paths.

For the Windows/Vulkan GPU acceptance, also set `ARC_WINDOWS_PLAY_TEST_HOST` to
the built `arc_offline_editor_acceptance` executable and
`ARC_WINDOWS_PLAY_TEST_ARTIFACTS` to an evidence directory. This runs the native
authoring commands and actual editor Build/Play services without Electron. It
captures frame 1 of a fresh launch, then two launches with an unsaved +2 X floor
transform, checks the changed geometry centroid, stops each client, and verifies
that the saved scene bytes never change. It also repeats after profile reordering.
The opt-in client capture remains alive until the normal Live Play Stop command.
This requires a real Vulkan desktop; ordinary CI retains the CPU build check.

The native cooker emits a single manifest for single-family targets and a
variants array for multi-family targets. The editor accepts both and validates
the texture family against each cooked and packaged manifest before publication.
Unit tests cover preparation ordering, failure cleanup and cancellation. See
[offline client acceptance](offline-client-acceptance.md) for the separate
relocated offline package test.

Refs #379, #411, #1140.
