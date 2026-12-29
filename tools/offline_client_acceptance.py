#!/usr/bin/env python3
"""LOCAL-1/LOCAL-2: an external offline client built only against an installed ARC SDK.

The fixture builds a real Editor module and Windows game from shared project
code, cooks the complete saved Blank 3D scene, and boots a relocated package.
Bootstrap checks do not claim that the GPU rendered a frame.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import importlib.util
from contextlib import nullcontext

from d3_shipping_acceptance import command
from verify_relocated_package import SmokeFailure, smoke, verify_distribution
from offline_visual_fixture import prepare_visual_fixture
from offline_ui_acceptance import verify_ui_captures
from offline_interaction_acceptance import INPUT_SCRIPT, verify_interaction_captures
from offline_graphics_fixture import prepare_graphics_fixture
from offline_graphics_acceptance import GRAPHICS_SCRIPT, verify_graphics_captures
from offline_features_acceptance import FEATURE_SCRIPT, verify_feature_captures


def sdk_identity(sdk: Path, configuration: str) -> dict:
    source = sdk / "share" / "arc" / "sdk" / configuration / "build-manifest.json"
    identity = json.loads(source.read_text(encoding="utf-8"))
    if (identity.get("format") != "arc-build-manifest" or identity.get("version") != 1 or
            identity.get("configuration") != configuration or identity.get("system") != "Windows"):
        raise SmokeFailure("SDK provenance does not match the requested Windows configuration")
    for field in ("engineVersion", "commit", "compiler", "architecture", "generator"):
        if not isinstance(identity.get(field), str) or not identity[field]:
            raise SmokeFailure(f"SDK provenance is missing {field}")
    if identity["commit"] in {"local", "unknown"}:
        raise SmokeFailure("SDK has no recorded source commit")
    return identity


def prepare_fixture(project: Path, fixture: Path, graphics: bool = False, features: bool = False) -> None:
    shared = project / "Source" / "OfflineFixtureShared"
    shutil.copytree(fixture, shared)
    cmake = project / "CMakeLists.txt"
    with cmake.open("a", encoding="utf-8") as output:
        output.write('''
target_sources(OfflineFixtureRuntime PRIVATE Source/OfflineFixtureShared/Shared.cpp)
target_include_directories(OfflineFixtureRuntime PUBLIC Source/OfflineFixtureShared)
target_link_libraries(OfflineFixtureRuntime PUBLIC ARC::UI ARC::navigation ARC::animation ARC::audio ARC::vfx)
add_executable(OfflineFixtureAuthor Source/OfflineFixtureShared/AuthorScene.cpp)
target_link_libraries(OfflineFixtureAuthor PRIVATE OfflineFixtureRuntime)
set_target_properties(OfflineFixtureAuthor PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/offline-author/$<CONFIG>")
''')
    editor = project / "Source" / "OfflineFixtureEditor" / "Editor.cpp"
    with editor.open("a", encoding="utf-8") as output:
        output.write('''
#include "Shared.h"
extern "C" ARC_PROJECT_MODULE_EXPORT unsigned arc_offline_fixture_data_version()
{
    return offline_fixture::data_version();
}
''')
    source = editor.read_text(encoding="utf-8")
    source = '#include "EditorSystem.h"\n' + source.replace(
        "    .start = start,", "    .registrations = offline_fixture::registrations,\n"
        "    .registration_count = 1,\n    .start = start,")
    editor.write_text(source, encoding="utf-8")
    runtime = project / "Source" / "OfflineFixtureRuntime" / "Runtime.cpp"
    source = runtime.read_text(encoding="utf-8")
    source = '#include "RuntimeSystem.h"\n' + source.replace(
        "        return arc::project::project_status::success();",
        f"        if (!offline_fixture::install(world, {'true' if graphics else 'false'}, {'true' if features else 'false'}))\n"
        '            throw std::runtime_error("Cannot install offline fixture system");\n'
        "        return arc::project::project_status::success();")
    runtime.write_text(source, encoding="utf-8")
    source = source.replace("    registrations.materialize_scene =", "    registrations.modules = [](arc::framework::module_registry& modules) {\n"
                            "        modules.emplace<offline_fixture::journal_retirement>();\n    };\n"
                            "    registrations.activate_scene = [](arc::framework::runtime& host, arc::framework::runtime_world& world) {\n"
                            "        offline_fixture::verify_data_acceptance(host, world);\n"
                            "        offline_fixture::activate_interaction(host, world);\n"
                            "        offline_fixture::verify_distribution_settings(host);\n"
                            "        return arc::project::project_status::success();\n    };\n    registrations.materialize_scene =")
    runtime.write_text(source, encoding="utf-8")
    if graphics:
        source = source.replace("offline_fixture::activate_interaction(host, world);", "(void)host; (void)world;")
        runtime.write_text(source, encoding="utf-8")
    game = project / "Source" / "OfflineFixtureRuntime" / "Game.cpp"
    source = game.read_text(encoding="utf-8")
    marker = "OfflineFixture::register_runtime(client.registrations);"
    if source.count(marker) != 1:
        raise SmokeFailure("Blank 3D runtime registration contract changed")
    source = '#include "Shared.h"\n#include <iostream>\n' + source.replace(
        marker, marker + '\n    std::cout << "ARC offline fixture version " << offline_fixture::data_version() << "\\n";')
    game.write_text(source, encoding="utf-8")


def verify_editor_module(manifest: Path, configuration: str) -> int:
    modules = json.loads(manifest.read_text(encoding="utf-8"))
    if modules.get("configuration") != configuration or len(modules.get("modules", [])) != 1:
        raise SmokeFailure("External project did not produce exactly one matching Editor module")
    module = ctypes.CDLL(str(Path(modules["modules"][0]["path"]).resolve()))
    query = module.arc_offline_fixture_data_version
    query.restype = ctypes.c_uint
    query.argtypes = []
    try:
        version = query()
        if version != 1:
            raise SmokeFailure("Editor module did not execute the shared project code")
        return version
    finally:
        # Release the module before TemporaryDirectory removes its DLL on Windows.
        import _ctypes
        _ctypes.FreeLibrary(module._handle)


def run(args: argparse.Namespace) -> None:
    if os.name != "nt":
        raise SmokeFailure("Offline client acceptance requires Windows")
    sdk = args.sdk.resolve()
    artifacts = args.artifacts.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "failure.txt").unlink(missing_ok=True)
    (artifacts / "result.json").unlink(missing_ok=True)
    identity = sdk_identity(sdk, args.configuration)
    tool = sdk / "bin" / "arc-project.exe"
    cooker = args.cooker.resolve() if args.cooker else sdk / "bin" / "arc-cook.exe"
    templates = sdk / "share" / "arc" / "templates"
    for required in (tool, cooker, templates):
        if not required.exists():
            raise SmokeFailure(f"Installed SDK input is missing: {required}")
    profile = "windows-x64-vulkan" + ("-development" if args.configuration != "Shipping" else "")
    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "offline-client"
    if args.workspace:
        args.workspace.mkdir(parents=True, exist_ok=False)
    with (nullcontext(str(args.workspace.resolve())) if args.workspace else
          tempfile.TemporaryDirectory(prefix="ARC offline client ")) as temporary:
        root = Path(temporary)
        project = root / "project"
        build = project / "Build" / "offline"
        cooked = project / "Build" / "Cooked"
        release = root / "distribution"
        command("offline-create", [str(tool), "create", "--name", "OfflineFixture", "--destination", str(project),
                                  "--template", "blank-3d", "--templates", str(templates),
                                  "--engine", identity["engineVersion"]], root, artifacts)
        prepare_fixture(project, fixture, args.graphics, args.features_render)
        descriptor = project / "OfflineFixture.arcproject"
        project_guid = json.loads(descriptor.read_text(encoding="utf-8"))["guid"]
        configure = [args.cmake, "-S", str(project), "-B", str(build), "-G", args.generator,
                     f"-DCMAKE_BUILD_TYPE={args.configuration}", f"-DCMAKE_CONFIGURATION_TYPES={args.configuration}",
                     f"-DARC_DIR={sdk / 'lib' / 'cmake' / 'ARC'}", f"-DCMAKE_PREFIX_PATH={sdk}",
                     f"-DARC_WORKFLOW_PROFILE={profile}", f"-DARC_WORKFLOW_PROJECT_GUID={project_guid}",
                     f"-DARC_WORKFLOW_ENGINE_VERSION={identity['engineVersion']}",
                     "-DARC_WORKFLOW_RENDERER=vulkan", "-DARC_WORKFLOW_ROLE=client",
                     "-DARC_ENABLE_LIVE_PLAY_DEV=OFF"]
        if args.generator.startswith("Visual Studio"):
            configure += ["-A", "x64"]
        command("offline-configure", configure, root, artifacts)
        command("offline-build", [args.cmake, "--build", str(build), "--config", args.configuration,
                                  "--target", "OfflineFixtureEditor", "OfflineFixtureAuthor", "arc-runtime-output",
                                  "--parallel", "2"],
                root, artifacts)
        version = verify_editor_module(build / f"arc-modules-{args.configuration}.json", args.configuration)
        scene = project / "Content" / "Scenes" / "Startup.arcscene"
        visual = prepare_visual_fixture(project)
        spec = importlib.util.spec_from_file_location("animation_fixture", fixture / "make_animation_fixture.py")
        animation_fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(animation_fixture)
        animation_fixture.prepare_animation_fixture(project, visual)
        if args.graphics:
            prepare_graphics_fixture(project, visual)
        author = build / "offline-author" / args.configuration / "OfflineFixtureAuthor.exe"
        command("offline-author", [str(author), str(scene), str(visual)] +
                (["--visual-only"] if args.editor_host else []), root, artifacts)
        if args.editor_host:
            modules = json.loads((build / f"arc-modules-{args.configuration}.json").read_text(encoding="utf-8"))
            output = command("offline-editor-play", [str(args.editor_host.resolve()), str(project), project_guid,
                              identity["engineVersion"], modules["modules"][0]["path"]], root, artifacts, args.timeout)
            if output.count("ARC offline editor value 63") != 2:
                raise SmokeFailure("Editor Play did not report the actual value 63 on both sessions")
            if output.count("ARC offline Inspector data definition value 37") != 1:
                raise SmokeFailure("Editor did not author the typed data definition")
        definition = project / "Content" / "Data" / "Definition.arcdata"
        renamed_definition = definition.with_name("Renamed.arcdata")
        if not definition.is_file():
            raise SmokeFailure("Typed project definition was not authored")
        definition.rename(renamed_definition)
        metadata = definition.with_suffix(definition.suffix + ".arcmeta")
        if metadata.exists():
            metadata.rename(renamed_definition.with_suffix(renamed_definition.suffix + ".arcmeta"))
        command("offline-cook", [str(cooker), "cook", "--project", str(project), "--profile", profile,
                                 "--output", str(cooked)], root, artifacts)
        manifest = cooked / f"{profile}.arccookmanifest"
        packaged = json.loads(command("offline-content", [str(cooker), "package", "--json", "--project", str(project),
                                      "--profile", profile, "--manifest", str(manifest),
                                      "--output", str(cooked / "packaged")], root, artifacts))
        command("offline-package", [str(tool), "package", "--project", str(descriptor), "--profile", profile,
                                    "--build-manifest", str(build / f"arc-runtime-{args.configuration}.json"),
                                    "--runtime-config", str(project / "Config" / "Renderer.json"),
                                    "--cook-manifest", packaged["manifest"], "--output", str(release)], root, artifacts)
        distribution = verify_distribution(release, args.configuration)
        if not (release / "Notices" / "FreeType.txt").is_file():
            raise SmokeFailure("Published package is missing FreeType attribution")
        if distribution["role"] != "client" or distribution["target"]["configuration"] != args.configuration:
            raise SmokeFailure("Published package has the wrong client identity")
        smoke(release, None, args.timeout, ["--ci-smoke-step"], artifacts / "relocated",
              expected_output="ARC packaged client bootstrap smoke passed", expected_configuration=args.configuration)
        stdout = (artifacts / "relocated" / "stdout.txt").read_text(encoding="utf-8")
        if f"ARC offline fixture version {version}" not in stdout:
            raise SmokeFailure("Relocated client did not execute the shared project code")
        if stdout.count("ARC offline client value 63") != 1:
            raise SmokeFailure("Relocated client did not execute the project fixed-step system exactly once")
        if stdout.count("ARC offline runtime camera verified") != 1:
            raise SmokeFailure("Relocated client did not validate the public runtime camera API")
        if stdout.count("ARC offline pointer input verified:") != 1:
            raise SmokeFailure("Relocated client did not validate pointer actions and input ownership")
        for marker in ("ARC offline data definition value 37", "ARC offline prefabs verified:",
                       "ARC offline spatial acceptance verified", "ARC offline deferred services verified"):
            if stdout.count(marker) != 1:
                raise SmokeFailure(f"Relocated client did not validate {marker}")
        if (stdout.count("ARC offline services installed ") != 1 or
                stdout.count("ARC offline services stopped ") != 1):
            raise SmokeFailure("Relocated runtime did not release its lifecycle callback exactly once")
        if not args.graphics and stdout.count("ARC offline UI verified:") != 1:
            raise SmokeFailure("Relocated client did not create the runtime UI fixture")
        if args.features_render:
            smoke(release, None, args.timeout, ["--ci-scene-smoke"], artifacts / "features",
                  expected_output="ARC packaged client scene smoke passed", expected_configuration=args.configuration,
                  input_script=FEATURE_SCRIPT, features=True)
            feature_stdout = (artifacts / "features" / "stdout.txt").read_text(encoding="utf-8")
            verify_feature_captures(artifacts / "features" / "captures", feature_stdout)
        if args.live_materials:
            # The paired Development entrypoint intentionally requires its
            # protected launch handoff. Build it separately so the ordinary
            # package above proves it boots without any editor/C9 dependency.
            live_build = project / "Build" / "live-materials"
            live_release = root / "live-material-distribution"
            live_configure = [str(live_build) if item == str(build) else
                              "-DARC_ENABLE_LIVE_PLAY_DEV=ON" if item == "-DARC_ENABLE_LIVE_PLAY_DEV=OFF" else item
                              for item in configure]
            command("offline-live-configure", live_configure, root, artifacts)
            command("offline-live-build", [args.cmake, "--build", str(live_build), "--config", args.configuration,
                                           "--target", "arc-runtime-output", "--parallel", "2"], root, artifacts)
            command("offline-live-package", [str(tool), "package", "--project", str(descriptor), "--profile", profile,
                                              "--build-manifest", str(live_build / f"arc-runtime-{args.configuration}.json"),
                                              "--runtime-config", str(project / "Config" / "Renderer.json"),
                                              "--cook-manifest", packaged["manifest"], "--output", str(live_release)],
                    root, artifacts)
            verify_distribution(live_release, args.configuration)
            environment = {
                "ARC_OFFLINE_MATERIAL_PROJECT": str(project), "ARC_OFFLINE_MATERIAL_COOKER": str(cooker),
                "ARC_OFFLINE_MATERIAL_DISTRIBUTION": str(live_release),
                "ARC_OFFLINE_MATERIAL_ARTIFACTS": str(artifacts / "materials"),
            }
            previous = {key: os.environ.get(key) for key in environment}
            os.environ.update(environment)
            try:
                editor = Path(__file__).resolve().parents[1] / "editor"
                command("offline-material-iteration", [shutil.which("node") or "node",
                    str(editor / "node_modules" / "vitest" / "vitest.mjs"), "run",
                    "src/main/offlineMaterialIteration.smoke.test.ts"], editor, artifacts, timeout=1200)
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        if args.graphics:
            for run in ("graphics", "graphics-repeat"):
                smoke(release, None, args.timeout, ["--ci-scene-smoke"], artifacts / run,
                      expected_output="ARC packaged client scene smoke passed", expected_configuration=args.configuration,
                      graphics_script=GRAPHICS_SCRIPT)
            verify_graphics_captures(artifacts / "graphics" / "captures", artifacts / "graphics-repeat" / "captures")
        elif args.render:
            smoke(release, None, args.timeout, ["--ci-scene-smoke"], artifacts / "rendered",
                  expected_output="ARC packaged client scene smoke passed", expected_configuration=args.configuration,
                  input_script=INPUT_SCRIPT)
            report = json.loads((artifacts / "rendered" / "captures" / "result.json").read_text(encoding="utf-8"))
            if not report.get("importedMaterialInstanceVerified"):
                raise SmokeFailure("GPU smoke did not verify the imported textured material instance")
            if not report.get("cameraProjectionVerified"):
                raise SmokeFailure("GPU smoke did not match public projection to rendered object pixels")
            verify_ui_captures(artifacts / "rendered" / "captures")
            verify_interaction_captures(artifacts / "rendered" / "captures")
            rendered_stdout = (artifacts / "rendered" / "stdout.txt").read_text(encoding="utf-8")
            starts = rendered_stdout.count("ARC offline services installed ")
            if (starts != 14 or rendered_stdout.count("ARC offline services stopped ") != starts or
                    rendered_stdout.count("ARC offline material and visibility verified") != starts):
                raise SmokeFailure("Rendered restarts leaked callbacks or did not validate public material/visibility edits")
        shutil.copyfile(release / "arc-distribution.json", artifacts / "arc-distribution.json")
        (artifacts / "result.json").write_text(json.dumps({
            "status": "passed", "tasks": ["LOCAL-1", "LOCAL-2", "INPUT-1", "DATA-1", "PLAY-1", "PLAY-3"] + (["ANIM-1", "FX-1"] if args.features_render else []) + (["TOOLS-1"] if args.live_materials else []) + (["GFX-4"] if args.graphics else
                       (["GFX-1", "GFX-2", "UI-1", "UI-2", "GFX-3", "PLAY-2"] if args.render else [])), "sdk": identity,
            "projectGuid": project_guid, "fixtureDataVersion": version,
            "editorModule": "loaded", "client": "relocated-fixed-step", "renderedFramesVerified": args.render or args.graphics or args.features_render,
            "importedMaterialInstanceVerified": args.render and not args.graphics,
            "runtimeCameraApiVerified": True, "cameraProjectionPixelsVerified": args.render and not args.graphics,
            "pointerActionsAndOwnershipVerified": True,
            "runtimeUiPixelsAndBatchingVerified": args.render and not args.graphics,
            "interactiveHudAndWorldFeedbackVerified": args.render and not args.graphics,
            "graphicsReadabilityAndStabilityVerified": args.graphics,
            "animationAndEffectsRenderedVerified": args.features_render,
            "savedMaterialIterationVerified": args.live_materials,
            "typedDataAssetRenamedCookedAndLoaded": True,
            "typedDataNativeInspectorAuthoringVerified": bool(args.editor_host),
            "prefabIndependenceRemappingAndLifetimeVerified": True,
            "spatialQueriesAndStaticNavigationVerified": True,
            "runtimeMaterialApiAndLifecycleRestartsVerified": args.render and not args.graphics,
            "inspectorSaveReopenAndPlayVerified": bool(args.editor_host), "authoredValue": 73, "runtimeValue": 63,
        }, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--cooker", type=Path)
    parser.add_argument("--editor-host", type=Path, help="CPU Inspector/Play acceptance driver built with editor tests")
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--workspace", type=Path, help="Keep the generated external project in a new directory")
    parser.add_argument("--live-materials", action="store_true", help="Verify optional paired Development material iteration")
    parser.add_argument("--configuration", choices=("Shipping", "RelWithDebInfo"), default="RelWithDebInfo")
    parser.add_argument("--generator", default="Ninja")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--timeout", type=float, default=30)
    rendering = parser.add_mutually_exclusive_group()
    rendering.add_argument("--render", action="store_true", help="Run packaged Vulkan captures, scene restarts and window recovery")
    rendering.add_argument("--graphics", action="store_true", help="Run GFX-4 moving-camera references and capture-free timing")
    rendering.add_argument("--features-render", action="store_true", help="Verify animation, bounded effects and actual audio callbacks")
    args = parser.parse_args()
    if args.live_materials and args.configuration == "Shipping":
        parser.error("--live-materials requires RelWithDebInfo Development Play")
    try:
        run(args)
    except (OSError, ValueError, KeyError, SmokeFailure, subprocess.SubprocessError) as error:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        (args.artifacts / "failure.txt").write_text(str(error) + "\n", encoding="utf-8")
        print(f"Offline client acceptance failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
