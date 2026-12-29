#!/usr/bin/env python3
"""QA-3: exercise a real Windows Shipping offline fixture after relocation.

Requires a package built with the opt-in DistributionAcceptance fixture hook.
The SDK/cooker are build inputs elsewhere, never invoked by this runner. Native
launches, isolated user profiles and negative-case packages remain in artifacts.
Environment isolation is not a disconnected network or a clean Windows image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

from d3_shipping_negative import inventory_path, remove_cooked_content
from verify_relocated_package import SmokeFailure, extract_archive, verify_distribution


WINDOWS = os.name == "nt"
BOOT_MARKER = "ARC packaged client bootstrap smoke passed"
SETTINGS_MARKER = "ARC QA distribution settings {phase} key=Enter default=Space semantic=verified"
FIXTURE_MARKERS = (
    "ARC offline fixture version 1",
    "ARC offline client value 63",
    "ARC offline data definition value 37",
    "ARC offline runtime camera verified",
    "ARC offline pointer input verified:",
    "ARC offline prefabs verified:",
    "ARC offline spatial acceptance verified",
    "ARC offline deferred services verified",
    "ARC offline audio decoded spatial output verified",
)
MISSING_CONTENT_DIAGNOSTIC = "failure: files.path: Required staged file is unavailable:"
# WinMain's boot_failure returns -5. subprocess reports either the signed value
# or the unsigned Windows DWORD; other nonzero codes can indicate a crash.
BOOT_FAILURE_EXIT_CODES = {-5, 0xFFFFFFFB}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _child(root: Path, relative: str) -> Path:
    # The distribution verifier validates every entry before this helper runs.
    return root.joinpath(*PurePosixPath(relative).parts)


def _environment(profile: Path, project_guid: str) -> dict[str, str]:
    """Keep OS loader essentials; never inherit SDK, editor or ARC overrides."""
    allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT",
               "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "NUMBER_OF_PROCESSORS"}
    environment = {key.upper(): value for key, value in os.environ.items() if key.upper() in allowed}
    windows = Path(environment.get("SYSTEMROOT", environment.get("WINDIR", "C:/Windows")))
    environment["PATH"] = os.pathsep.join(str(path) for path in (windows / "System32", windows))
    paths = {
        "USERPROFILE": profile / "user",
        "HOME": profile / "user",
        "LOCALAPPDATA": profile / "user" / "AppData" / "Local",
        "APPDATA": profile / "user" / "AppData" / "Roaming",
        "TEMP": profile / "temporary",
        "TMP": profile / "temporary",
        "XDG_CACHE_HOME": profile / "cache",
        "XDG_CONFIG_HOME": profile / "config",
        "XDG_DATA_HOME": profile / "data",
    }
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        environment[key] = str(path)
    environment["HOMEDRIVE"], environment["HOMEPATH"] = os.path.splitdrive(environment["USERPROFILE"])
    environment["ARC_QA_USER_SETTINGS_ROOT"] = str(paths["LOCALAPPDATA"] / "ARC" / project_guid)
    return environment


def _launch(stage: Path, manifest: dict, environment: dict[str, str], artifacts: Path,
            timeout: float, phase: str | None = None) -> dict:
    artifacts.mkdir(parents=True, exist_ok=False)
    cwd = artifacts / "unrelated-working-directory"
    cwd.mkdir()
    diagnostic = artifacts / "ci-smoke-diagnostic.txt"
    environment = dict(environment)
    environment["ARC_CI_SMOKE_LOG"] = str(diagnostic)
    if phase:
        environment["ARC_QA_DISTRIBUTION_PHASE"] = phase
    else:
        environment.pop("ARC_QA_DISTRIBUTION_PHASE", None)
    argv = [str(_child(stage, manifest["entrypoint"]["value"])), "--ci-smoke-step"]
    start = time.perf_counter()
    launched = True
    timed_out = False
    launch_error = None
    try:
        completed = subprocess.run(argv, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
        exit_code, stdout, stderr = completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        timed_out = True
        exit_code = 124
        stdout, stderr = error.stdout or "", error.stderr or ""
    except OSError as error:
        launched = False
        exit_code, stdout, stderr = 127, "", str(error)
        launch_error = str(error)
    stdout = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else stdout
    stderr = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else stderr
    (artifacts / "stdout.txt").write_text(stdout, encoding="utf-8")
    (artifacts / "stderr.txt").write_text(stderr, encoding="utf-8")
    report = {
        "launched": launched, "timedOut": timed_out, "exitCode": exit_code,
        "durationSeconds": time.perf_counter() - start, "timeoutSeconds": timeout,
        "entrypoint": argv[0], "arguments": argv[1:], "workingDirectory": str(cwd),
        "settingsPhase": phase, "launchError": launch_error,
        "stdout": str(artifacts / "stdout.txt"), "stderr": str(artifacts / "stderr.txt"),
        "diagnostic": str(diagnostic),
        "environment": environment,
    }
    _write_json(artifacts / "launch.json", report)
    return report


def _text(launch: dict, stream: str) -> str:
    path = Path(launch[stream])
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _verify_success(launch: dict, phase: str) -> None:
    if not launch["launched"] or launch["timedOut"] or launch["exitCode"] != 0:
        raise SmokeFailure(f"Shipping {phase} launch failed: exit={launch['exitCode']}; "
                           f"{_text(launch, 'diagnostic')[-2000:]} {_text(launch, 'stderr')[-1000:]}")
    if BOOT_MARKER not in _text(launch, "diagnostic"):
        raise SmokeFailure("Shipping process exited without the native bootstrap/shutdown success diagnostic")
    stdout = _text(launch, "stdout")
    for marker in FIXTURE_MARKERS:
        if stdout.count(marker) != 1:
            raise SmokeFailure(f"Full offline fixture did not execute exactly once: {marker}")
    for marker in ("ARC offline services installed ", "ARC offline services stopped "):
        if stdout.count(marker) != 1:
            raise SmokeFailure(f"Shipping runtime lifecycle is incomplete: {marker}")
    marker = SETTINGS_MARKER.format(phase="saved" if phase == "save" else "loaded")
    if stdout.count(marker) != 1:
        raise SmokeFailure(f"Running client did not verify settings persistence: {marker}")


def _validate_identity(manifest: dict) -> None:
    target = manifest["target"]
    if manifest["role"] != "client" or target.get("platform") != "windows" or target.get("renderer") != "vulkan":
        raise SmokeFailure("QA-3 requires the real Windows Vulkan Shipping offline client fixture")
    guid = manifest.get("projectGuid")
    try:
        if not isinstance(guid, str) or str(uuid.UUID(guid)) != guid.lower():
            raise ValueError("noncanonical project GUID")
    except (ValueError, AttributeError) as error:
        raise SmokeFailure("Distribution has no safe canonical projectGuid for user storage") from error


def _run_relocation(kind: str, source: Path, baseline: dict, workspace: Path, timeout: float,
                    evidence: list[dict]) -> None:
    root = workspace / kind
    root.mkdir()
    stage = root / "relocated Shipping package"
    if kind == "directory":
        shutil.copytree(source, stage)
    else:
        extract_archive(source, stage)
    manifest = verify_distribution(stage)
    if manifest != baseline:
        raise SmokeFailure("ZIP and directory do not contain the same distribution manifest")
    environment = _environment(root / "isolated-profile", manifest["projectGuid"])
    settings = Path(environment["ARC_QA_USER_SETTINGS_ROOT"]) / "Input" / "Player0.json"
    if settings.exists():
        raise SmokeFailure("Cold launch unexpectedly has preexisting user settings")
    record = {"case": kind, "inventoryVerified": True, "stage": str(stage),
              "userProfile": environment["USERPROFILE"], "settingsFile": str(settings), "launches": []}
    evidence.append(record)
    saved_hash = None
    for phase in ("save", "load"):
        launch = _launch(stage, manifest, environment, root / phase, timeout, phase)
        record["launches"].append(launch)
        _verify_success(launch, phase)
        if not settings.is_file() or settings.is_symlink():
            raise SmokeFailure("Native settings save/load reported success without a regular override file")
        # Check the payload is JSON as well as relying on the native semantic
        # input assertion. The second process must load, not replace, the file.
        if not isinstance(json.loads(settings.read_text(encoding="utf-8")), dict):
            raise SmokeFailure("Native user settings are not a JSON object")
        current_hash = _sha256(settings)
        if saved_hash is not None and current_hash != saved_hash:
            raise SmokeFailure("Relaunch rewrote persisted input overrides instead of loading them")
        saved_hash = current_hash
        shutil.copyfile(settings, root / phase / "persisted-input.json")
        if verify_distribution(stage) != baseline:
            raise SmokeFailure("Native launch changed the distribution manifest")
    record.update({"completed": True, "settingsSha256": saved_hash,
                   "settingsNativeSemanticVerification": True, "cleanExitAndRelaunch": True,
                   "distributionUnmodified": True})


def _run_missing_content(source: Path, baseline: dict, workspace: Path, timeout: float,
                         evidence: list[dict]) -> None:
    for name in ("missing-cooked-manifest", "missing-cooked-payload"):
        root = workspace / name
        root.mkdir()
        stage = root / "Shipping"
        shutil.copytree(source, stage)
        if verify_distribution(stage) != baseline:
            raise SmokeFailure("Negative-case source changed after baseline verification")
        if name == "missing-cooked-manifest":
            removed = _child(stage, baseline["content"]["cookManifests"][0])
            remove_cooked_content(stage, baseline)
        else:
            removed = inventory_path(stage, baseline, kind="content", suffix=".arcpak")
            removed.unlink()
        record = {"case": name, "removed": removed.relative_to(stage).as_posix(), "launches": []}
        evidence.append(record)
        try:
            verify_distribution(stage)
        except SmokeFailure as error:
            if "missing or unsafe inventory file" not in str(error):
                raise SmokeFailure(f"Missing content failed inventory validation for another reason: {error}") from error
            record["inventoryRejection"] = str(error)
        else:
            raise SmokeFailure("Missing content was accepted by inventory validation")
        environment = _environment(root / "isolated-profile", baseline["projectGuid"])
        # Deliberately bypass smoke(), whose preflight would stop here: this case
        # must execute the real native bootstrap against the damaged package.
        launch = _launch(stage, baseline, environment, root / "native-rejection", timeout)
        record["launches"].append(launch)
        diagnostic = _text(launch, "diagnostic")
        if (not launch["launched"] or launch["timedOut"] or launch["exitCode"] not in BOOT_FAILURE_EXIT_CODES or
                MISSING_CONTENT_DIAGNOSTIC not in diagnostic or BOOT_MARKER in diagnostic):
            raise SmokeFailure(f"{name} did not produce the native missing-file diagnostic: "
                               f"exit={launch['exitCode']}; {diagnostic[-2000:]}")
        if "ARC offline services installed " in _text(launch, "stdout"):
            raise SmokeFailure("Missing content reached scene activation before rejection")
        record.update({"completed": True, "nativeMissingContentDiagnosticVerified": True})


def run_distribution_acceptance(directory: Path, zip_path: Path | None, artifacts: Path,
                                timeout: float = 30.0) -> dict:
    """Return measured evidence; incomplete/missing checks never produce completed=true."""
    artifacts = artifacts.resolve()
    directory = directory.resolve()
    zip_path = zip_path.resolve() if zip_path else None
    if artifacts == directory or artifacts.is_relative_to(directory):
        raise SmokeFailure("Artifacts must be outside the input distribution")
    artifacts.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "arc.offline.distribution.acceptance", "version": 1, "completed": False,
        "checks": {"directoryRelocation": False, "zipRelocation": False, "settingsPersistence": False,
                   "cleanExitAndRelaunch": False, "nativeMissingContentDiagnostics": False,
                   "isolatedUserStorage": False, "systemOnlySearchPath": False},
        "evidence": [],
        "limitations": [
            "Environment and working-directory isolation only; physical network disconnection was not measured.",
            "This is not a clean OS image; system libraries, registry, drivers and other running processes remain accessible.",
            "SDK/editor/developer-cache environment and PATH entries are absent; OS file-access denial was not measured.",
            "No editor or content service is started by this harness; absence of unrelated services was not measured.",
            "Native fixed-step launch exercises the complete fixture, but does not claim rendered frames or acoustic output.",
            "The harness derives the settings path from the documented LOCALAPPDATA/ARC/<projectGuid> host contract; "
            "the fixture uses public input rebinding APIs, not a public runtime storage service.",
        ],
    }
    _write_json(artifacts / "result.json", report)
    try:
        if not WINDOWS:
            raise SmokeFailure("QA-3 native distribution acceptance requires Windows")
        if not math.isfinite(timeout) or timeout <= 0:
            raise SmokeFailure("Native launch timeout must be positive and finite")
        baseline = verify_distribution(directory)
        _validate_identity(baseline)
        workspace = Path(tempfile.mkdtemp(prefix="distribution-run-", dir=artifacts))
        report["workspace"] = str(workspace)
        report["target"] = baseline["target"]
        report["projectGuid"] = baseline["projectGuid"]
        _run_relocation("directory", directory, baseline, workspace, timeout, report["evidence"])
        report["checks"].update({"directoryRelocation": True, "isolatedUserStorage": True,
                                "systemOnlySearchPath": True})
        if zip_path:
            _run_relocation("zip", zip_path, baseline, workspace, timeout, report["evidence"])
            report["checks"]["zipRelocation"] = True
        else:
            report["limitations"].append("ZIP relocation was not requested; QA-3 remains incomplete.")
        report["checks"]["settingsPersistence"] = True
        report["checks"]["cleanExitAndRelaunch"] = True
        _run_missing_content(directory, baseline, workspace, timeout, report["evidence"])
        report["checks"]["nativeMissingContentDiagnostics"] = True
        report["completed"] = all(report["checks"].values())
    except (SmokeFailure, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        report["failure"] = str(error)
    _write_json(artifacts / "result.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", type=Path, required=True)
    parser.add_argument("--distribution-zip", type=Path)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    try:
        report = run_distribution_acceptance(args.distribution, args.distribution_zip, args.artifacts, args.timeout)
    except (OSError, SmokeFailure) as error:
        print(f"QA-3 distribution failure: {error}", file=sys.stderr)
        return 1
    if not report["completed"]:
        print(f"QA-3 distribution incomplete: {report.get('failure', 'required checks are missing')}", file=sys.stderr)
        return 1
    print(f"QA-3 isolated Shipping relocation checks passed; evidence: {args.artifacts / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
