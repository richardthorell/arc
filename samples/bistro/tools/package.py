"""Build and package Bistro through an installed ARC SDK and the normal tools.

Outputs and per-stage logs are retained in a new directory. Existing evidence
is never overwritten. This is a package recipe, not performance acceptance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--configuration", choices=["RelWithDebInfo", "Shipping"], default="Shipping")
    parser.add_argument("--parallel", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.parallel <= 64:
        parser.error("--parallel must be between 1 and 64")
    sdk, output = args.sdk.resolve(), args.output.resolve()
    for name in ["arc-project.exe", "arc-cook.exe"]:
        if not (sdk / "bin" / name).is_file():
            parser.error(f"Installed SDK tool is missing: {name}")
    descriptor = json.loads((PROJECT / "Bistro.arcproject").read_text(encoding="utf-8"))
    profile = next(p["id"] for p in descriptor["cookProfiles"] if p["configuration"] == args.configuration)
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "Logs"
    logs.mkdir()
    steps = []

    def run(name: str, command: list[str]) -> None:
        began = time.perf_counter()
        with (logs / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=False)
        steps.append({"stage": name, "elapsedSeconds": time.perf_counter() - began, "exitCode": result.returncode})
        (output / "build-report.json").write_text(json.dumps({
            "formatVersion": 1, "configuration": args.configuration, "profile": profile,
            "sdk": str(sdk), "project": str(PROJECT), "steps": steps,
        }, indent=2) + "\n", encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect {logs / (name + '.log')}")
        print(f"{name}: passed", flush=True)

    build, cooked, content = output / "Build", output / "Cooked", output / "Content"
    run("configure", ["cmake", "-S", str(PROJECT), "-B", str(build), "-G", "Visual Studio 17 2022", "-A", "x64",
        f"-DARC_DIR={sdk / 'lib/cmake/ARC'}", f"-DCMAKE_PREFIX_PATH={sdk}",
        f"-DARC_WORKFLOW_PROFILE={profile}", f"-DARC_WORKFLOW_PROJECT_GUID={descriptor['guid']}",
        f"-DARC_WORKFLOW_ENGINE_VERSION={descriptor['engineVersion']}", "-DARC_WORKFLOW_RENDERER=vulkan",
        "-DARC_WORKFLOW_ROLE=client", "-DARC_ENABLE_LIVE_PLAY_DEV=OFF"])
    run("build", ["cmake", "--build", str(build), "--config", args.configuration,
                  "--target", "arc-runtime-output", "--parallel", str(args.parallel)])
    common = ["--project", str(PROJECT), "--profile", profile]
    run("cook", [str(sdk / "bin/arc-cook.exe"), "cook", *common, "--output", str(cooked), "--json"])
    run("content", [str(sdk / "bin/arc-cook.exe"), "package", *common,
                    "--manifest", str(cooked / f"{profile}.arccookmanifest"), "--output", str(content), "--json"])
    run("package", [str(sdk / "bin/arc-project.exe"), "package", "--project", str(PROJECT / "Bistro.arcproject"),
        "--profile", profile, "--build-manifest", str(build / f"arc-runtime-{args.configuration}.json"),
        "--runtime-config", str(PROJECT / "Config/Renderer.json"),
        "--cook-manifest", str(content / f"{profile}.arccookmanifest"),
        "--output", str(output / "Distribution"), "--json"])
    print(output / "Distribution/bin/BistroGame.exe")


if __name__ == "__main__":
    main()
