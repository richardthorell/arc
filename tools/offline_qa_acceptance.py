#!/usr/bin/env python3
"""QA-1/QA-2 native session/soak and capture-free timing; optionally include QA-3 distribution evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import statistics
import subprocess
import time

from verify_relocated_package import SmokeFailure, verify_distribution


QA_SCRIPT = """resize 960 540
focus 1
key_down 80
key_up 80
wait 180
click 100 100
wait 2
click 260 460
wait 8
check_pause 1
click 480 286
wait 2
check_pause 0
key_down 27
key_up 27
wait 8
check_pause 1
key_down 27
key_up 27
wait 2
check_pause 0
key_down 78
key_up 78
wait 2
key_down 78
key_up 78
wait 2
finish
"""

TIMINGS = ("frameMs", "advanceMs", "fixedPhaseMs", "presentMs")
COUNTERS = ("activeEntities", "visibleMeshes", "trackedBytes", "allocations", "deallocations", "workingSetBytes",
            "privateBytes", "queuedJobs", "uiDrawCalls", "cpuDrawSubmissions", "indirectCommands",
            "gpuInstances", "materials", "textures", "geometry", "skinPalettes")


def windows_cpu_model() -> dict:
    source = r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString"
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("ProcessorNameString is empty or not text")
        return {"status": "available", "value": value.strip(), "source": source}
    except (ImportError, OSError, ValueError) as error:
        return {"status": "unavailable", "value": None, "source": source, "reason": str(error)}


def windows_power_scheme() -> dict:
    source = "powercfg.exe /getactivescheme"
    try:
        executable = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "powercfg.exe"
        output = subprocess.run([str(executable), "/getactivescheme"], capture_output=True,
                                text=True, errors="replace", check=True, timeout=5,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        # The label before the GUID is localized; custom scheme names may contain parentheses.
        match = re.search(r"\b([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})\b(?:[ \t]+\((.*)\))?",
                          output, re.IGNORECASE)
        if not match:
            raise ValueError("Active power scheme GUID missing from powercfg output")
        return {"status": "available", "guid": match[1].lower(),
                "name": match[2].strip() if match[2] else None, "source": source}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"status": "unavailable", "guid": None, "name": None, "source": source, "reason": str(error)}


def host_metadata() -> dict:
    return {"platform": platform.platform(), "processor": platform.processor(), "logicalCpus": os.cpu_count(),
            "cpuModel": windows_cpu_model(), "activePowerScheme": windows_power_scheme()}


def finite_number(value: object, field: str, minimum: float = 0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise SmokeFailure(f"Invalid numeric metric {field}") from error
    if isinstance(value, bool) or not math.isfinite(result) or result < minimum:
        raise SmokeFailure(f"Invalid numeric metric {field}: {value}")
    return result


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise SmokeFailure("No measured samples")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(values: list[float]) -> dict:
    return {"samples": len(values), "mean": statistics.fmean(values), "p50": percentile(values, .5),
            "p95": percentile(values, .95), "p99": percentile(values, .99), "max": max(values)}


def summarize_frames(file: Path, sample_frames: int) -> dict:
    """Compute only from actual native rows; missing GPU support remains unavailable."""
    timings: dict[str, dict[str, list[float]]] = {}
    counters: dict[str, dict[str, dict]] = {}
    resolutions: dict[str, set[tuple[int, int]]] = {}
    source_frames: dict[int, tuple[str, bool]] = {}
    consumed_gpu_frames: set[int] = set()

    def frame_identity(value: str, field: str, minimum: int = 1) -> int:
        try:
            identity = int(value)
        except (TypeError, ValueError) as error:
            raise SmokeFailure(f"Invalid frame identity {field}: {value}") from error
        if identity < minimum:
            raise SmokeFailure(f"Invalid frame identity {field}: {value}")
        return identity

    rows = 0
    with file.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"stage", "cycle", "frame", "warmup", "elapsedSeconds", "gpuTimingsAvailable", "gpuPassMs",
                    "profileFrame", "gpuTimingSourceFrame",
                    "renderWidth", "renderHeight", *TIMINGS, *COUNTERS}
        if not required.issubset(reader.fieldnames or []):
            raise SmokeFailure("Native QA frame CSV is missing required metrics")
        previous_frame = -1
        for row in reader:
            rows += 1
            if rows > 2_000_000:
                raise SmokeFailure("Native QA frame CSV exceeds the bounded analysis limit")
            stage = row["stage"]
            if stage not in {"quiet", "dense", "session", "soak", "warmup"}:
                raise SmokeFailure(f"Unknown QA stage: {stage}")
            frame = finite_number(row["frame"], "frame")
            if frame <= previous_frame:
                raise SmokeFailure("Native QA frame indices are not strictly increasing")
            previous_frame = frame
            finite_number(row["elapsedSeconds"], "elapsedSeconds")
            if row["warmup"] not in {"0", "1"}:
                raise SmokeFailure("Invalid warmup flag")
            profile_frame = frame_identity(row["profileFrame"], "profileFrame")
            if profile_frame in source_frames:
                raise SmokeFailure("Native QA submitted profile frame identities are not unique")
            source_frames[profile_frame] = (stage, row["warmup"] == "1")
            gpu = row["gpuTimingsAvailable"]
            if gpu not in {"0", "1", "false", "true"}:
                raise SmokeFailure("Invalid GPU timing availability flag")
            source = frame_identity(row["gpuTimingSourceFrame"], "gpuTimingSourceFrame", 0)
            gpu_ms = finite_number(row["gpuPassMs"], "gpuPassMs")
            if gpu in {"1", "true"}:
                if source >= profile_frame or source not in source_frames:
                    raise SmokeFailure("GPU timing source is future, current, or unknown")
                if source in consumed_gpu_frames:
                    raise SmokeFailure("Duplicate GPU timing source would reuse a stale sample")
                consumed_gpu_frames.add(source)
                source_stage, source_warmup = source_frames[source]
                if not source_warmup:
                    timings[source_stage]["gpuPassMs"].append(gpu_ms)
            elif source != 0 or gpu_ms != 0:
                raise SmokeFailure("Unavailable GPU timing retains stale sample data")
            # Delayed results may belong to a preceding measured stage, including when
            # this receiving row is warmup. Attribute them before skipping this row.
            if row["warmup"] == "1":
                continue
            metrics = timings.setdefault(stage, {name: [] for name in (*TIMINGS, "gpuPassMs")})
            for name in TIMINGS:
                metrics[name].append(finite_number(row[name], name))
            stage_counters = counters.setdefault(stage, {})
            for name in COUNTERS:
                value = finite_number(row[name], name)
                current = stage_counters.setdefault(name, {"first": value, "last": value, "min": value, "max": value})
                current.update(last=value, min=min(current["min"], value), max=max(current["max"], value))
            width = finite_number(row["renderWidth"], "renderWidth", 1)
            height = finite_number(row["renderHeight"], "renderHeight", 1)
            resolutions.setdefault(stage, set()).add((int(width), int(height)))
    for name in ("quiet", "dense"):
        if len(timings.get(name, {}).get("frameMs", [])) != sample_frames:
            raise SmokeFailure(f"Native QA must contain exactly {sample_frames} measured {name} frames")
    return {stage: {"timingsMs": {name: summarize(values) if values else None for name, values in metrics.items()},
                    "gpuTimingCoverage": {"expectedFrames": len(metrics["frameMs"]),
                                          "distinctSourceFrames": len(metrics["gpuPassMs"]),
                                          "missingSourceFrames": len(metrics["frameMs"]) - len(metrics["gpuPassMs"])},
                    "counters": counters[stage], "resolutions": sorted(resolutions[stage])}
            for stage, metrics in timings.items()}


def evaluate_budgets(summary: dict, budgets: dict) -> list[str]:
    """Budgets are supplied after measuring hardware/workload, never invented by this runner."""
    if not isinstance(budgets, dict):
        raise SmokeFailure("Budgets must be an object mapping stages to metric limits")
    failures = []
    for stage, fields in budgets.items():
        if stage not in {"quiet", "dense", "soak"} or not isinstance(fields, dict):
            raise SmokeFailure("Budget stages must be quiet, dense or soak objects")
        for name, threshold in fields.items():
            limit = finite_number(threshold, f"{stage}.{name}")
            if name in {"frameP95Ms", "fixedPhaseP95Ms", "presentP95Ms", "gpuPassP95Ms"}:
                metric = {"frameP95Ms": "frameMs", "fixedPhaseP95Ms": "fixedPhaseMs",
                          "presentP95Ms": "presentMs", "gpuPassP95Ms": "gpuPassMs"}[name]
                values = summary.get(stage, {}).get("timingsMs", {}).get(metric)
                actual = values["p95"] if values else None
                if metric == "gpuPassMs":
                    coverage = summary.get(stage, {}).get("gpuTimingCoverage", {})
                    expected = coverage.get("expectedFrames", 0)
                    observed = coverage.get("distinctSourceFrames", 0)
                    required = max(2, math.ceil(expected * .95))
                    if not expected or observed < required:
                        failures.append(f"{stage}.{name}: GPU source coverage {observed}/{expected}, "
                                        f"requires at least {required} distinct source frames (95%, minimum 2)")
                        continue
            elif name.endswith("Growth") and name[:-6] in COUNTERS:
                values = summary.get(stage, {}).get("counters", {}).get(name[:-6])
                actual = values["last"] - values["first"] if values else None
            elif name.endswith("Max") and name[:-3] in COUNTERS:
                values = summary.get(stage, {}).get("counters", {}).get(name[:-3])
                actual = values["max"] if values else None
            else:
                raise SmokeFailure(f"Unknown budget metric: {stage}.{name}")
            if actual is None or actual > limit:
                failures.append(f"{stage}.{name}: observed {actual}, limit {limit}")
    return failures


def fixture_reports(stdout: str) -> list[dict]:
    marker = "ARC offline QA fixture stopped "
    reports = []
    for line in stdout.splitlines():
        if line.startswith(marker):
            value = json.loads(line[len(marker):])
            if not isinstance(value, dict):
                raise SmokeFailure("Malformed native fixture lifecycle report")
            reports.append(value)
    return reports


def validate_effect_cleanup(stdout: str, stopped: list[dict], installed: int) -> dict:
    for value in stopped:
        if any(type(value.get(name)) is not int or value[name] < 0 for name in ("fixedTicks", "routedP")):
            raise SmokeFailure("Fixture effects evidence needs nonnegative fixedTicks and routedP counts")
        if not value["fixedTicks"] and value["routedP"]:
            raise SmokeFailure("Fixture reported routed effects without executing a fixed tick")
    # An immediately stopped world never initializes rendered animation resources.
    initialized = sum(value["fixedTicks"] > 0 for value in stopped)
    lines = stdout.splitlines()
    animation_starts = [line for line in lines if line.startswith("ARC offline animation GPU instances:")]
    animation_stops = [line for line in lines if line.startswith("ARC offline animation stopped:")]
    if (len(animation_starts) != initialized or len(animation_stops) != initialized or
            any(line != "ARC offline animation GPU instances: sharedMesh=1 palettes=2 clips=3" for line in animation_starts) or
            any(line != "ARC offline animation stopped: instances=0 assets=0 released=1" for line in animation_stops)):
        raise SmokeFailure(f"Animation cleanup evidence mismatch: initialized worlds={initialized}, "
                           f"starts={len(animation_starts)}, stops={len(animation_stops)}; all stops must be clean")
    audio_lines = [line for line in lines if line.startswith("ARC offline audio stopped")]
    if len(audio_lines) != installed:
        raise SmokeFailure(f"Audio cleanup evidence mismatch: installed worlds={installed}, stops={len(audio_lines)}")
    audio = []
    # The host replaces one world at a time, so callback logs share fixture stop order.
    # The required --features-render fixture has no automatic first-tick audio event.
    for value, line in zip(stopped, audio_lines):
        match = re.fullmatch(r"ARC offline audio stopped events=(\d+) device=([01]) "
                             r"deviceSamples=(\d+) samples=(\d+) clean=([01])", line)
        if not match or match[5] != "1":
            raise SmokeFailure(f"Malformed or unclean audio stop evidence: {line}")
        events, device, device_samples, samples, clean = map(int, match.groups())
        if events != value["routedP"]:
            raise SmokeFailure(f"Audio event delivery mismatch for world {value.get('world')}: "
                               f"routedP={value['routedP']}, audio events={events}")
        audio.append({"world": value.get("world"), "events": events, "device": device,
                      "deviceSamples": device_samples, "samples": samples, "clean": clean})
    return {"animationInitializedWorlds": initialized, "animationStops": len(animation_stops), "audioStops": audio}


def validate_cycle_actions(report: dict, config: dict, stopped: list[dict]) -> dict:
    def world_id(value: object) -> int:
        if type(value) is not int or value <= 0:
            raise SmokeFailure("Native QA evidence has an invalid world identity")
        return value

    def require_actions(world: int, expected: dict, role: str) -> None:
        value = stops.get(world)
        if value is None:
            raise SmokeFailure(f"Missing fixture stop for {role} world {world}")
        if "fixedTicks" not in expected and (type(value.get("fixedTicks")) is not int or value["fixedTicks"] <= 0):
            raise SmokeFailure(f"Completed {role} world {world} did not execute fixed ticks")
        differences = {name: {"expected": count, "observed": value.get(name)}
                       for name, count in expected.items() if value.get(name) != count}
        if differences:
            raise SmokeFailure(f"Missing or duplicated actions in {role} world {world}: {differences}")

    stops = {}
    for value in stopped:
        world = world_id(value.get("world"))
        if world in stops:
            raise SmokeFailure(f"Duplicate fixture stop for world {world}")
        stops[world] = value
    scripted = set()
    soak_worlds = []
    for cycle in report["cycles"]:
        if cycle.get("kind") not in {"session", "soak"}:
            raise SmokeFailure("Native QA has an unknown completed cycle kind")
        world = world_id(cycle.get("end", {}).get("world"))
        if world_id(cycle.get("start", {}).get("world")) != world or world in scripted:
            raise SmokeFailure("Native QA cycles reuse a world or change identity before completing")
        scripted.add(world)
        if cycle["kind"] == "soak":
            soak_worlds.append(world)
        require_actions(world, {"spawnCommands": 2, "spawned": 16, "destroyed": 16, "routedP": 1,
                                "worldActions": 1, "value": 64, "denseVisible": 0}, cycle["kind"])
    if bool(soak_worlds) != (config["soakSeconds"] > 0):
        raise SmokeFailure("Completed soak cycles do not match the requested soak duration")

    stages = report.get("stages", {})
    performance_worlds = {world_id(stages.get(stage, {}).get(boundary, {}).get("world"))
                          for stage in ("quiet", "dense") for boundary in ("start", "end")}
    if len(performance_worlds) != 1 or performance_worlds & scripted:
        raise SmokeFailure("Quiet/dense stages must share one separate performance world")
    performance = performance_worlds.pop()
    # Dense events are sent after each interval except the final frame, before restart.
    dense_events = (config["warmupFrames"] + config["sampleFrames"] - 1) // config["eventIntervalFrames"]
    require_actions(performance, {"spawnCommands": 0, "spawned": 0, "destroyed": 0, "routedP": dense_events,
                                  "worldActions": 0, "value": 63, "denseVisible": config["denseEntities"]}, "performance")
    extra = stops.keys() - scripted - {performance}
    zero_tick = None
    if config["soakSeconds"] == 0 and len(extra) == 1:
        zero_tick = extra.pop()
        require_actions(zero_tick, {"fixedTicks": 0, "routedP": 0, "spawnCommands": 0, "spawned": 0,
                                    "destroyed": 0, "worldActions": 0, "value": 63, "denseVisible": 0}, "zero-tick final")
    elif extra or config["soakSeconds"] == 0:
        raise SmokeFailure(f"Unexplained fixture worlds or missing zero-tick final world: {sorted(extra)}")
    return {"scriptedWorlds": sorted(scripted), "soakWorlds": soak_worlds,
            "performanceWorld": performance, "zeroTickFinalWorld": zero_tick}


def validate_completed_jobs(boundary: dict, name: str) -> None:
    counts = {field: boundary.get(field) for field in ("jobsSubmitted", "jobsCompleted", "jobsFailed")}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise SmokeFailure(f"Missing or invalid job completion counters at {name}: {counts}")
    if counts["jobsSubmitted"] != counts["jobsCompleted"] or counts["jobsFailed"]:
        raise SmokeFailure(f"Unfinished or failed jobs at {name}: {counts}")
    if finite_number(boundary.get("queuedJobs"), f"{name}.queuedJobs") != 0:
        raise SmokeFailure(f"Native QA retained queued work at {name}")


def validate_native_report(report: dict, config: dict, summary: dict, stdout: str) -> dict:
    if (report.get("format") != "arc.offline-qa-report" or report.get("version") != 1 or
            report.get("completed") is not True):
        raise SmokeFailure("Native QA report is missing, incompatible, or incomplete")
    if report.get("config") != config:
        raise SmokeFailure("Native QA ran a different workload configuration")
    cycles = report.get("cycles")
    if not isinstance(cycles, list):
        raise SmokeFailure("Native QA report has no cycle evidence")
    sessions = [cycle for cycle in cycles if cycle.get("kind") == "session"]
    if len(sessions) != config["sceneCycles"]:
        raise SmokeFailure("Native QA did not complete the requested scene restart cycles")
    stable_fields = ("activeEntities", "materials", "textures", "geometry", "skinPalettes")
    boundary_resources = []
    for cycle in cycles:
        end = cycle.get("end", {})
        validate_completed_jobs(end, f"completed {cycle.get('kind')} world {end.get('world')}")
        counts = {name: finite_number(end.get(name), f"cycle.{name}") for name in stable_fields}
        if boundary_resources and counts != boundary_resources[0]:
            raise SmokeFailure("Native QA session resource counts did not return to the same bounded state")
        boundary_resources.append(counts)
    elapsed = finite_number(report.get("soakElapsedSeconds"), "soakElapsedSeconds")
    if elapsed < config["soakSeconds"]:
        raise SmokeFailure("Native QA soak ended before the requested wall-clock duration")
    for name in ("quiet", "dense"):
        validate_completed_jobs(report.get("stages", {}).get(name, {}).get("end", {}), f"completed {name} stage")
        stage = summary[name]
        if stage["counters"]["activeEntities"]["min"] <= 0:
            raise SmokeFailure("QA measured an empty world")
    if summary["dense"]["counters"]["visibleMeshes"]["max"] <= summary["quiet"]["counters"]["visibleMeshes"]["max"]:
        raise SmokeFailure("Dense workload did not actually increase visible meshes")
    stopped = fixture_reports(stdout)
    installed = stdout.count("ARC offline QA fixture installed")
    if installed < config["sceneCycles"] or installed != len(stopped):
        raise SmokeFailure("Fixture installations and completed cleanup reports do not match")
    for value in stopped:
        if value.get("activeSpawned") != 0 or value.get("spawned") != value.get("destroyed") or value.get("paused") is not False:
            raise SmokeFailure("Fixture stopped with live spawned objects, unmatched destruction or paused state")
    world_roles = validate_cycle_actions(report, config, stopped)
    # These existing runtime logs count actual lifecycle callbacks, not inferred subscriptions.
    for start, stop in (("ARC offline particles installed", "ARC offline particles stopped live=0 pool=0 clean=1"),
                        ("ARC offline services installed ", "ARC offline services stopped ")):
        if stdout.count(start) != installed or stdout.count(stop) != installed:
            raise SmokeFailure(f"Missing or duplicate runtime cleanup evidence: {start}")
    effects = validate_effect_cleanup(stdout, stopped, installed)
    if stdout.count("ARC interaction pause 1") < config["sceneCycles"] * 2 or stdout.count("ARC interaction pause 0") < config["sceneCycles"] * 2:
        raise SmokeFailure("Session script did not exercise both HUD and keyboard pause/resume")
    return {"sessions": len(sessions), "soakElapsedSeconds": elapsed,
            "fixtureInstallations": installed, "fixtureStops": stopped,
            "completedBoundaryResources": boundary_resources, "effects": effects, "worldRoles": world_roles}


def run_native_acceptance(distribution: Path, artifacts: Path, *, scene_cycles: int = 10,
                          soak_seconds: float = 600, warmup_frames: int = 120, sample_frames: int = 600,
                          dense_entities: int = 512, timeout: float = 1800, budgets: dict | None = None) -> dict:
    if os.name != "nt":
        raise SmokeFailure("Native offline QA requires Windows/Vulkan")
    if (scene_cycles < 1 or sample_frames < 1 or warmup_frames < 0 or dense_entities < 1 or
            not math.isfinite(soak_seconds) or soak_seconds < 0 or not math.isfinite(timeout) or timeout <= 0):
        raise SmokeFailure("Invalid QA workload or timeout")
    distribution, artifacts = distribution.resolve(), artifacts.resolve()
    if artifacts.is_relative_to(distribution) or distribution.is_relative_to(artifacts):
        raise SmokeFailure("QA artifacts and the input distribution must be separate directory trees")
    artifacts.mkdir(parents=True, exist_ok=False)
    manifest_path = distribution / "arc-distribution.json"
    manifest_bytes = manifest_path.read_bytes()
    raw = json.loads(manifest_bytes)
    manifest = verify_distribution(distribution, raw["target"]["configuration"])
    if manifest["role"] != "client":
        raise SmokeFailure("QA requires a packaged graphical client")
    stage, cwd, data = artifacts / "relocated", artifacts / "unrelated-cwd", artifacts / "user-data"
    shutil.copytree(distribution, stage)
    cwd.mkdir()
    data.mkdir()
    script = artifacts / "input.txt"
    script.write_text(QA_SCRIPT, encoding="utf-8")
    config = {"format": "arc.offline-qa-config", "version": 1,
              "outputPath": str(artifacts / "native-report.json"), "scriptPath": str(script),
              "warmupFrames": warmup_frames, "sampleFrames": sample_frames, "sceneCycles": scene_cycles,
              "soakSeconds": soak_seconds, "denseEntities": dense_entities, "eventIntervalFrames": 60}
    config_path = artifacts / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("ARC_")}
    environment.pop("ELECTRON_RUN_AS_NODE", None)
    environment.update(ARC_OFFLINE_QA_CONFIG=str(config_path), ARC_OFFLINE_QA_DENSE_ENTITIES=str(dense_entities),
                       ARC_CI_SMOKE_LOG=str(artifacts / "ci-smoke-diagnostic.txt"),
                       LOCALAPPDATA=str(data), APPDATA=str(data))
    entry = stage.joinpath(*PurePosixPath(manifest["entrypoint"]["value"]).parts)
    hardware = host_metadata()
    started = time.monotonic()
    with (artifacts / "stdout.txt").open("w", encoding="utf-8") as stdout, (artifacts / "stderr.txt").open("w", encoding="utf-8") as stderr:
        process = subprocess.run([str(entry)], cwd=cwd, env=environment, stdout=stdout, stderr=stderr,
                                 check=False, timeout=timeout)
    launch = {"exitCode": process.returncode, "elapsedSeconds": time.monotonic() - started,
              "distributionBuildId": hashlib.sha256(manifest_bytes).hexdigest(), "target": manifest["target"],
              "host": hardware}
    (artifacts / "launch.json").write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")
    if process.returncode:
        raise SmokeFailure(f"Native QA client exited {process.returncode}; retained stdout/stderr and any ci-smoke-diagnostic.txt")
    native = json.loads((artifacts / "native-report.json").read_text(encoding="utf-8"))
    summary = summarize_frames(artifacts / "frames.csv", sample_frames)
    lifecycle = validate_native_report(native, config, summary, (artifacts / "stdout.txt").read_text(encoding="utf-8"))
    failures = evaluate_budgets(summary, budgets if budgets is not None else {})
    result = {"format": "arc.offline-qa-analysis", "version": 1, "completed": not failures,
              "tasks": ["QA-1", "QA-2"], "workload": config, "launch": launch, "native": native,
              "stages": summary, "lifecycle": lifecycle, "budgets": budgets,
              "budgetFailures": failures, "performanceBudgetStatus": "evaluated" if budgets else "not-set",
              "limitations": [*native.get("limitations", []),
                  "fixedPhaseMs includes host input preparation and fixed systems; it is not individual fixed-tick timing.",
                  "Capture-free timing does not replace the separate packaged Vulkan pixel acceptance.",
                  "No performance budget is claimed when no measured-hardware budget file is supplied."]}
    (artifacts / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SmokeFailure("Native QA exceeded supplied budgets: " + "; ".join(failures))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--scene-cycles", type=int, default=10)
    parser.add_argument("--soak-seconds", type=float, default=600)
    parser.add_argument("--warmup-frames", type=int, default=120)
    parser.add_argument("--sample-frames", type=int, default=600)
    parser.add_argument("--dense-entities", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--budgets", type=Path, help="Measured-hardware budgets; omitted means collect evidence only")
    parser.add_argument("--shipping-distribution", type=Path)
    parser.add_argument("--shipping-zip", type=Path)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    report = {"format": "arc.offline-qa-suite", "version": 1, "completed": False, "checks": {}}
    try:
        budgets = json.loads(args.budgets.read_text(encoding="utf-8")) if args.budgets else None
        report["checks"]["sessionsAndPerformance"] = run_native_acceptance(
            args.distribution, args.artifacts / "native", scene_cycles=args.scene_cycles,
            soak_seconds=args.soak_seconds, warmup_frames=args.warmup_frames, sample_frames=args.sample_frames,
            dense_entities=args.dense_entities, timeout=args.timeout, budgets=budgets)
        if args.shipping_distribution:
            from offline_distribution_acceptance import run_distribution_acceptance
            report["checks"]["distribution"] = run_distribution_acceptance(
                args.shipping_distribution, args.shipping_zip, args.artifacts / "distribution", args.timeout)
            if report["checks"]["distribution"].get("completed") is not True:
                raise SmokeFailure("Distribution acceptance is incomplete")
        report["completed"] = True
    except (OSError, ValueError, KeyError, SmokeFailure, subprocess.SubprocessError) as error:
        report["failure"] = str(error)
        print(f"Offline QA failed: {error}")
    (args.artifacts / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
