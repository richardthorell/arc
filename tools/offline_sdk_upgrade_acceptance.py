#!/usr/bin/env python3
"""QA-4: rebuild identical external fixture sources with baseline, candidate, rollback SDKs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from d3_shipping_acceptance import command
from offline_client_acceptance import sdk_identity, verify_editor_module
from offline_features_acceptance import FEATURE_SCRIPT, verify_feature_captures
from verify_relocated_package import SmokeFailure, smoke, verify_distribution


def digest_file(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_inventory(root: Path) -> dict[str, str]:
    """Fingerprint immutable installed files; never follow symlinks out of an archive."""
    result = {}
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise SmokeFailure(f"Inventory contains a symbolic link: {file}")
        if file.is_file():
            result[file.relative_to(root).as_posix()] = digest_file(file)
    if not result:
        raise SmokeFailure(f"Inventory is empty: {root}")
    return result


def inventory_digest(inventory: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inventory_delta(before: dict, after: dict) -> dict:
    return {
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "changed": sorted(key for key in before.keys() & after.keys() if before[key] != after[key]),
    }


def source_inventory(project: Path) -> dict[str, str]:
    """The fixture's authored inputs, excluding build outputs and local asset databases."""
    result = {}
    for name in ("Source", "Content", "Config", "cmake"):
        directory = project / name
        if directory.exists():
            result.update({f"{name}/{key}": value for key, value in file_inventory(directory).items()})
    for file in [project / "CMakeLists.txt", *sorted(project.glob("*.arcproject"))]:
        if file.is_symlink() or not file.is_file():
            raise SmokeFailure(f"Invalid fixture source: {file}")
        result[file.name] = digest_file(file)
    if not (project / "Source/OfflineFixtureShared/RuntimeSystem.h").is_file():
        raise SmokeFailure("QA-4 requires the prepared OfflineFixture external project")
    return result


def copy_sources(project: Path, destination: Path, inventory: dict[str, str]) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    for name in inventory:
        source, target = project / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    if source_inventory(destination) != inventory:
        raise SmokeFailure("Fixture source changed while making the immutable QA snapshot")


def clean_sdk_identity(sdk: Path, configuration: str) -> dict:
    identity = sdk_identity(sdk, configuration)
    if identity.get("sourceDirty") is not False:
        raise SmokeFailure("QA-4 requires SDKs built from recorded clean commits")
    for relative in ("bin/arc-project.exe", "bin/arc-cook.exe", "lib/cmake/ARC/ARCConfig.cmake",
                     "include/arc/project/runtime_animation_service.h", "include/arc/scene/mesh_particles.h",
                     "include/arc/audio/audio.h"):
        if not (sdk / relative).is_file():
            raise SmokeFailure(f"SDK lacks the full feature baseline input: {relative}")
    return identity


def verify_known_good(evidence: dict, identity: dict) -> None:
    if (evidence.get("status") != "passed" or
            evidence.get("sdk", {}).get("commit") != identity["commit"] or
            evidence.get("sdk", {}).get("configuration") != identity["configuration"] or
            evidence.get("animationAndEffectsRenderedVerified") is not True):
        raise SmokeFailure("Baseline evidence must verify rendered animation/effects for this exact SDK commit/configuration")


def asset_schemas(manifest: dict) -> dict:
    if manifest.get("format") != "arc.cook-manifest" or manifest.get("version") != 1:
        raise SmokeFailure("Unsupported cooked manifest while recording asset schemas")
    result: dict[str, set[str]] = {}
    for artifact in manifest["artifacts"]:
        key = f"{artifact['type']}/{artifact['name']}"
        value = json.dumps({"schema": artifact["schema"], "version": artifact["schemaVersion"]}, sort_keys=True)
        result.setdefault(key, set()).add(value)
    return {key: sorted(values) for key, values in sorted(result.items())}


def run_stage(label: str, sdk: Path, identity: dict, source: Path, inputs: dict[str, str],
              workspace: Path, artifacts: Path, configuration: str, generator: str, cmake: str,
              timeout: float, build_timeout: float) -> dict:
    stage = workspace / label
    project = stage / "project"
    copy_sources(source, project, inputs)
    evidence = artifacts / label
    evidence.mkdir(parents=True, exist_ok=False)
    build, cooked, release = stage / "build", stage / "cooked", stage / "distribution"
    descriptor = project / "OfflineFixture.arcproject"
    descriptor_data = json.loads(descriptor.read_text(encoding="utf-8"))
    profile = "windows-x64-vulkan" + ("-development" if configuration != "Shipping" else "")
    configure = [cmake, "-S", str(project), "-B", str(build), "-G", generator,
                 f"-DCMAKE_BUILD_TYPE={configuration}", f"-DCMAKE_CONFIGURATION_TYPES={configuration}",
                 f"-DARC_DIR={sdk / 'lib/cmake/ARC'}", f"-DCMAKE_PREFIX_PATH={sdk}",
                 f"-DARC_WORKFLOW_PROFILE={profile}", f"-DARC_WORKFLOW_PROJECT_GUID={descriptor_data['guid']}",
                 f"-DARC_WORKFLOW_ENGINE_VERSION={identity['engineVersion']}",
                 "-DARC_WORKFLOW_RENDERER=vulkan", "-DARC_WORKFLOW_ROLE=client", "-DARC_ENABLE_LIVE_PLAY_DEV=OFF"]
    if generator.startswith("Visual Studio"):
        configure += ["-A", "x64"]
    command("configure", configure, stage, evidence, build_timeout)
    command("build", [cmake, "--build", str(build), "--config", configuration, "--target",
                       "OfflineFixtureEditor", "arc-runtime-output", "--parallel", "2"],
            stage, evidence, build_timeout)
    version = verify_editor_module(build / f"arc-modules-{configuration}.json", configuration)
    cooker, tool = sdk / "bin/arc-cook.exe", sdk / "bin/arc-project.exe"
    command("cook", [str(cooker), "cook", "--project", str(project), "--profile", profile,
                     "--output", str(cooked)], stage, evidence, build_timeout)
    manifest = cooked / f"{profile}.arccookmanifest"
    packed = json.loads(command("content", [str(cooker), "package", "--json", "--project", str(project),
                                            "--profile", profile, "--manifest", str(manifest),
                                            "--output", str(cooked / "packaged")], stage, evidence, build_timeout))
    command("package", [str(tool), "package", "--project", str(descriptor), "--profile", profile,
                        "--build-manifest", str(build / f"arc-runtime-{configuration}.json"),
                        "--runtime-config", str(project / "Config/Renderer.json"),
                        "--cook-manifest", packed["manifest"], "--output", str(release)],
            stage, evidence, build_timeout)
    verify_distribution(release, configuration)
    distribution_build_id = digest_file(release / "arc-distribution.json")
    smoke(release, None, timeout, ["--ci-smoke-step"], evidence / "bootstrap",
          expected_output="ARC packaged client bootstrap smoke passed", expected_configuration=configuration)
    smoke(release, None, timeout, ["--ci-scene-smoke"], evidence / "features",
          expected_output="ARC packaged client scene smoke passed", expected_configuration=configuration,
          input_script=FEATURE_SCRIPT, features=True)
    features = verify_feature_captures(evidence / "features/captures",
                                      (evidence / "features/stdout.txt").read_text(encoding="utf-8"))
    if source_inventory(project) != inputs:
        raise SmokeFailure(f"{label} changed authored fixture files; upgrade/rollback sources are not identical")
    schemas = asset_schemas(json.loads(Path(packed["manifest"]).read_text(encoding="utf-8")))
    result = {"label": label, "completed": True, "sdk": identity, "sourceSha256": inventory_digest(inputs),
              "fixtureDataVersion": version, "assetSchemas": schemas, "features": features,
              "distributionBuildId": distribution_build_id, "evidence": str(evidence)}
    (evidence / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_upgrade_acceptance(args: argparse.Namespace) -> dict:
    if os.name != "nt":
        raise SmokeFailure("SDK upgrade acceptance requires the Windows/Vulkan packaged fixture")
    artifacts, workspace = args.artifacts.resolve(), args.workspace.resolve()
    baseline, candidate = args.baseline_sdk.resolve(), args.candidate_sdk.resolve()
    for output in (artifacts, workspace):
        for source in (baseline, candidate, args.project.resolve()):
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise SmokeFailure("QA-4 output trees must be separate from installed SDKs and the source project")
    if artifacts.is_relative_to(workspace) or workspace.is_relative_to(artifacts):
        raise SmokeFailure("QA-4 workspace and evidence directories must be separate trees")
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "result.json").unlink(missing_ok=True)
    (artifacts / "failure.txt").unlink(missing_ok=True)
    workspace.mkdir(parents=True, exist_ok=False)
    identities = [clean_sdk_identity(sdk, args.configuration) for sdk in (baseline, candidate)]
    if baseline == candidate or identities[0]["commit"] == identities[1]["commit"]:
        raise SmokeFailure("Baseline and candidate must be distinct recorded SDK commits")
    baseline_evidence = json.loads(args.baseline_evidence.read_text(encoding="utf-8"))
    verify_known_good(baseline_evidence, identities[0])
    installed = [file_inventory(sdk) for sdk in (baseline, candidate)]
    inputs = source_inventory(args.project.resolve())
    frozen = workspace / "source"
    copy_sources(args.project.resolve(), frozen, inputs)
    source_hash = inventory_digest(inputs)
    for name, inventory in (("sources", inputs), ("baseline-sdk", installed[0]), ("candidate-sdk", installed[1])):
        (artifacts / f"{name}-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    results = []
    report = {"format": "arc.offline-sdk-upgrade", "version": 1, "completed": False,
              "sourceSha256": source_hash, "stages": results,
              "sdkSha256": [inventory_digest(value) for value in installed],
              "limitations": ["Header/schema inventory changes require human semantic compatibility review.",
                              "Successful fixture compilation does not prove every public API is source or ABI compatible.",
                              "No project source migration is performed; an incompatible upgrade fails explicitly."]}
    result_path = artifacts / "result.json"
    try:
        candidate_failure = None
        for label, sdk, identity in (("baseline", baseline, identities[0]), ("candidate", candidate, identities[1]),
                                     ("rollback", baseline, identities[0])):
            if source_inventory(frozen) != inputs:
                raise SmokeFailure("Immutable fixture snapshot changed between SDK stages")
            try:
                results.append(run_stage(label, sdk, identity, frozen, inputs, workspace, artifacts,
                                         args.configuration, args.generator, args.cmake, args.timeout, args.build_timeout))
            except (OSError, ValueError, KeyError, SmokeFailure, subprocess.SubprocessError) as error:
                if label != "candidate":
                    raise
                candidate_failure = str(error)
                results.append({"label": label, "completed": False, "failure": candidate_failure})
            result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for sdk, expected in zip((baseline, candidate), installed):
            if file_inventory(sdk) != expected:
                raise SmokeFailure("An installed SDK changed during upgrade/rollback acceptance")
        headers = [{key: value for key, value in inventory.items() if key.startswith("include/arc/")}
                   for inventory in installed]
        report["publicHeaderChanges"] = inventory_delta(*headers)
        if results[0]["assetSchemas"] != results[2]["assetSchemas"]:
            raise SmokeFailure("Rollback did not restore the baseline asset schema inventory")
        report["rollbackVerified"] = True
        if candidate_failure:
            raise SmokeFailure("Candidate failed; baseline rollback succeeded: " + candidate_failure)
        report["assetSchemaChanges"] = inventory_delta(results[0]["assetSchemas"], results[1]["assetSchemas"])
        report.update(completed=True, rollbackVerified=True, sourceUnchanged=True,
                      recommendation="Review API/schema changes and retained evidence before upgrading a game project.")
    except (OSError, ValueError, KeyError, SmokeFailure, subprocess.SubprocessError) as error:
        report["failure"] = str(error)
        raise
    finally:
        result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("baseline-sdk", "candidate-sdk", "baseline-evidence", "project", "workspace", "artifacts"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--configuration", choices=("Shipping", "RelWithDebInfo"), default="RelWithDebInfo")
    parser.add_argument("--generator", default="Ninja")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--build-timeout", type=float, default=1800)
    args = parser.parse_args()
    try:
        if not all(math.isfinite(value) and value > 0 for value in (args.timeout, args.build_timeout)):
            raise SmokeFailure("Timeouts must be finite and positive")
        run_upgrade_acceptance(args)
    except (OSError, ValueError, KeyError, SmokeFailure, subprocess.SubprocessError) as error:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        (args.artifacts / "failure.txt").write_text(str(error) + "\n", encoding="utf-8")
        result = args.artifacts / "result.json"
        if not result.exists():
            result.write_text(json.dumps({"format": "arc.offline-sdk-upgrade", "version": 1,
                                          "completed": False, "failure": str(error)}, indent=2) + "\n", encoding="utf-8")
        print(f"SDK upgrade acceptance failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
