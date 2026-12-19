"""Build new external projects through the source editor's SDK handoff.

Uses only SDK components, so missing libraries/headers in component installs
cannot be hidden by a previous full installation. Does not launch any runtime.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

tool, templates, version, sdk, configuration, cmake, *kinds = sys.argv[1:]
environment = os.environ.copy()
environment["ARC_DEVELOPMENT_SDK"] = sdk


def run(*args):
    result = subprocess.run([tool, *args, "--json"], env=environment,
                            capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    payload = json.loads(result.stdout)
    assert payload["succeeded"], payload


with tempfile.TemporaryDirectory(prefix="ARC custom SDK project ") as directory:
    for index, template in enumerate(kinds):
        name = "CustomGame" + str(index)
        root = Path(directory) / name
        run("create", "--name", name, "--destination", str(root), "--template", template,
            "--templates", templates, "--engine", version)
        run("build", "--project", str(root / (name + ".arcproject")),
            "--config", configuration, "--cmake", cmake)
        cache = (root / "Build" / "default" / "CMakeCache.txt").read_text(encoding="utf-8")
        expected = (Path(sdk) / configuration / "lib" / "cmake" / "ARC").as_posix()
        selected = [line.partition("=")[2] for line in cache.replace("\\", "/").splitlines()
                    if line.startswith("ARC_DIR:")]
        assert selected == [expected], selected
        print("Built", template, "through the development SDK")

        metadata = json.loads((Path(sdk) / configuration / "arc-development-sdk.json").read_text(encoding="utf-8"))
        if (sys.platform == "win32" and template == "blank-3d" and
                configuration == "RelWithDebInfo" and metadata.get("architecture") == "x86_64" and
                metadata.get("livePlayDevelopment")):
            runtime = root / "Build" / "DevelopmentRuntime"
            profile = "windows-x64-vulkan-development"
            descriptor = json.loads((root / (name + ".arcproject")).read_text(encoding="utf-8"))
            commands = [
                [cmake, "-S", str(root), "-B", str(runtime), "-A", "x64",
                 "-DARC_DIR=" + expected,
                 "-DCMAKE_CONFIGURATION_TYPES=" + configuration,
                 "-DARC_ENABLE_LIVE_PLAY_DEV=ON",
                 "-DARC_WORKFLOW_PROFILE=" + profile,
                 "-DARC_WORKFLOW_PROJECT_GUID=" + descriptor["guid"],
                 "-DARC_WORKFLOW_ENGINE_VERSION=" + version,
                 "-DARC_WORKFLOW_RENDERER=vulkan", "-DARC_WORKFLOW_ROLE=client"],
                [cmake, "--build", str(runtime), "--config", configuration,
                 "--target", "arc-runtime-output", "--parallel", "2"],
            ]
            for command in commands:
                result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
                assert result.returncode == 0, result.stdout + "\n" + result.stderr
            runtime_cache = (runtime / "CMakeCache.txt").read_text(encoding="utf-8")
            configurations = [line.partition("=")[2] for line in runtime_cache.splitlines()
                              if line.startswith("CMAKE_CONFIGURATION_TYPES:")]
            assert configurations == [configuration], configurations
            output = json.loads((runtime / ("arc-runtime-" + configuration + ".json")).read_text(encoding="utf-8"))
            assert output["configuration"] == configuration, output
            assert output["role"] == "client", output
            assert output["profile"] == profile, output
            print("Built installed-SDK Development client without Shipping configuration injection")
