"""Run an ARC packaged camera benchmark with isolated output and preserved evidence.

Shipping is required by default. Capture/validation and timing are separate
runs. Results never update visual goldens or assert a frame-rate target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from verify_relocated_package import verify_distribution
from render_capture_preview import write_output_preview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bookmark", default="route")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--warmup", type=float, default=10)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--allow-development", action="store_true")
    args = parser.parse_args()
    distribution, output = args.distribution.resolve(strict=True), args.output.resolve()
    configuration = "RelWithDebInfo" if args.allow_development else "Shipping"
    manifest = verify_distribution(distribution, configuration)
    if manifest["role"] != "client":
        parser.error("A graphics benchmark requires a client package")
    if not (0.1 <= args.duration <= 86400 and 0 <= args.warmup <= 3600):
        parser.error("Duration/warmup must be finite and within the supported range")
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.pop("ARC_OFFLINE_QA_CONFIG", None)
    environment.pop("ARC_CI_SMOKE_CAPTURE_DIR", None)
    environment["ARC_CI_SMOKE_LOG"] = str(output / "diagnostic.txt")
    environment["ARC_VULKAN_VALIDATION"] = "1" if args.capture else "0"
    command = [str(distribution / manifest["entrypoint"]["value"]), "--benchmark", "--benchmark-auto-exit",
        "--benchmark-report", str(output / "report.json"), "--benchmark-bookmark", args.bookmark,
        "--benchmark-duration", str(args.duration), "--benchmark-warmup", str(args.warmup),
        "--benchmark-width", str(args.width), "--benchmark-height", str(args.height)]
    if args.capture:
        command += ["--benchmark-capture-directory", str(output / "Captures")]
    hardware = {"os": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
                "logicalProcessors": os.cpu_count()}
    if os.name == "nt":
        script = "ConvertTo-Json -Depth 4 @{cpu=@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);system=(Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory);os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber);gpu=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)}"
        machine = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                                 timeout=30, check=False)
        if machine.returncode == 0:
            hardware["windows"] = json.loads(machine.stdout)
        else:
            hardware["windowsQueryFailed"] = True
    run = {"formatVersion": 1, "configuration": configuration, "command": command, "hardware": hardware,
           "distributionSha256": hashlib.sha256((distribution / "arc-distribution.json").read_bytes()).hexdigest(),
           "mode": "capture" if args.capture else "timing", "completed": False}
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    began = time.perf_counter()
    with (output / "stdout.txt").open("w", encoding="utf-8") as stdout, (output / "stderr.txt").open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=output, env=environment, stdout=stdout, stderr=stderr)
        try:
            code = process.wait(timeout=600 + args.duration + args.warmup)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            code = 124
    run.update(exitCode=code, elapsedSeconds=time.perf_counter() - began)
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    run["completed"] = code == 0 and report.get("completed") is True
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    if not run["completed"]:
        raise RuntimeError(f"Benchmark did not complete; inspect {output}")
    if args.capture:
        write_output_preview(output, report)
    print(json.dumps({"report": str(report_path), "frame": report["frame"], "mode": run["mode"]}, indent=2))


if __name__ == "__main__":
    main()
