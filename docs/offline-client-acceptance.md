# Offline client SDK acceptance

This is the first implementation slice of the revised offline engine milestone,
based on main `99abcae7`. Existing Development packaging and Slang process fixes
are already included. Multiplayer, dedicated-server and dual-role work is deferred.

## Installed SDK fixture (LOCAL-1)

`tools/offline_client_acceptance.py` creates a temporary Blank 3D project outside
the checkout. The project builds an Editor DLL and Windows Vulkan client using
only installed public SDK headers, libraries, templates and tools. Shared fixture
code is linked into both. The complete saved scene is cooked and packaged, then
launched from a relocated directory with sanitized runtime discovery paths.
The offline client uses the ordinary packaged entry, with Live Play disabled.

Each SDK configuration installs `share/arc/sdk/<configuration>/build-manifest.json`.
The acceptance result records its engine version, source commit, dirty-source
flag, compiler, architecture, generator and configuration. A local run with
uncommitted changes is explicitly marked dirty, not a reproducible release.

From a Developer PowerShell with Python 3, CMake and the Vulkan shader tools:

```powershell
cmake --preset editor-vulkan
cmake --build --preset editor-vulkan --target arc-development-sdk arc_offline_editor_acceptance --parallel
python tools/offline_client_acceptance.py --sdk out/build/editor-vulkan/development-sdk/RelWithDebInfo --editor-host out/build/editor-vulkan/editor/native/tests/RelWithDebInfo/arc_offline_editor_acceptance.exe --generator "Visual Studio 17 2022" --artifacts out/offline-client-results
```

Ninja CI uses the corresponding single-configuration output paths. The Shipping
lane uses `--configuration Shipping` and a separately built cooker via `--cooker`.
The driver requires `BUILD_TESTING=ON`; it is test tooling, not a game dependency.

## Project data and fixed-step parity (LOCAL-2)

The native Inspector/Play driver opens the external module and saved startup
scene, creates a project component, sets its numeric property to 73 through the
Inspector command path, saves and reopens it. Two separate editor Play sessions
each execute one fixed tick, report the actual stored value 63, and leave the
authoring value at 73. The same shared C++ fixture function is invoked by the
editor ABI adapter and packaged ECS adapter. After cooking, the relocated client
executes one fixed tick and must also report 63.

`arc::scene::runtime_scene_registry` supplies explicit project component
metadata, factories and migrations to `materialize_cooked_scene`. Generated
reflection headers provide `generated::register_scene_components(registry)`;
new Blank 3D projects register these types automatically. Existing projects can
call that helper and pass the registry to the new loader overload. The original
built-in-only overload remains available.

Project records preserved by the cooker are resolved using registered stable
type IDs. Known stable field IDs take precedence over names; fields authored
without schema metadata bind by canonical name. Renaming such authored fields
requires an explicit project migration. Registries cannot override engine
schemas. Unsupported versions, fields, absent factories and failed migrations
leave no newly created entities or renderer bindings. Tests cover additive
migration, stable IDs, unsupported schemas and rollback.

The cooker recognizes the Inspector's `_arcFieldIds` metadata without loading
the project DLL and retains those IDs across JSON and binary conversion. Its
document processor generation is bumped to invalidate older cached artifacts.
Reflected float/vector fields accept numeric integer tokens from JSON while
rejecting nonnumeric values and float overflow.

The Shipping lane lacks an editor host and authors the same numeric fixture
through an external tool linked to the SDK's public persistence API. The normal
document writer updates its integrity metadata before cooking; its result
explicitly records that Inspector/Play was not run.
The Development lane covers the native Inspector command path, not Electron
pointer interaction.

## Build and Play (LOCAL-3)

Standalone Play selects the existing compatible Development profile, runs the
incremental Build workflow, and then resolves its publication. It captures the
unsaved authoring baseline after the build. Preparation has a single owner;
Stop cancels only its build, prevents a late launch and waits for cleanup.
Failure never launches a retained older publication. Baseline activation failure
also stops an already launched process. Profile selection, Shipping exclusions
and local viewport Play are unchanged.

## Evidence limits and next work

`--ci-smoke-step` exercises the real packaged bootstrap and one simulation tick
without opening a window. CPU success is **not rendered-frame evidence**. The
result deliberately records `renderedFramesVerified: false`.

Remaining acceptance includes Windows/Vulkan first-frame unsaved transforms,
textured output and window recovery; in-process scene switch/restart with
presenter ownership (LOCAL-4); and the later graphics, interaction, runtime UI,
content and soak milestones. The native parity fixture is a starting point for
those checks, not proof of a complete offline match.
