"""Validate native QA evidence, without treating fabricated rows as graphics acceptance."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_qa_acceptance import (COUNTERS, TIMINGS, evaluate_budgets, summarize_frames,
                                   validate_native_report, windows_cpu_model, windows_power_scheme)
from verify_relocated_package import SmokeFailure


class HardwareMetadataTests(unittest.TestCase):
    def test_cpu_model_uses_registry_brand_name_and_reports_missing_value(self):
        registry = MagicMock()
        registry.QueryValueEx.return_value = ("  Example CPU 9000  ", 1)
        with patch.dict(sys.modules, {"winreg": registry}):
            self.assertEqual(windows_cpu_model()["value"], "Example CPU 9000")
            registry.QueryValueEx.side_effect = OSError("registry unavailable")
            missing = windows_cpu_model()
        self.assertEqual(missing["status"], "unavailable")
        self.assertIsNone(missing["value"])
        self.assertIn("registry unavailable", missing["reason"])

    def test_power_scheme_parses_localized_prefix_and_parenthesized_custom_name(self):
        with patch("offline_qa_acceptance.subprocess.run") as run:
            run.return_value.stdout = "Energieschema-GUID: 381B4222-F694-41F0-9685-FF5BB260DF2E  (Custom (QA))\r\n"
            result = windows_power_scheme()
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["guid"], "381b4222-f694-41f0-9685-ff5bb260df2e")
        self.assertEqual(result["name"], "Custom (QA)")
        self.assertEqual(run.call_args.args[0][-1], "/getactivescheme")
        self.assertEqual(run.call_args.kwargs["timeout"], 5)

    def test_power_scheme_query_failure_or_unrecognized_output_is_unavailable(self):
        import subprocess

        failures = (OSError("not installed"), subprocess.TimeoutExpired("powercfg", 5),
                    subprocess.CalledProcessError(1, "powercfg"))
        with patch("offline_qa_acceptance.subprocess.run") as run:
            for error in failures:
                with self.subTest(error=type(error).__name__):
                    run.side_effect = error
                    result = windows_power_scheme()
                    self.assertEqual(result["status"], "unavailable")
                    self.assertIsNone(result["guid"])
                    self.assertTrue(result["reason"])
            run.side_effect = None
            run.return_value.stdout = "unexpected output"
            self.assertEqual(windows_power_scheme()["status"], "unavailable")


class NativeQaEvidenceTests(unittest.TestCase):
    def rows(self):
        rows = []
        for stage in ("warmup", "quiet", "dense", "soak"):
            for index in range(3):
                rows.append({"stage": stage, "cycle": 0, "frame": len(rows) + 1,
                             "warmup": 1 if stage == "warmup" else 0,
                             "elapsedSeconds": len(rows) / 60, "renderWidth": 960, "renderHeight": 540,
                             "gpuTimingsAvailable": 0, "gpuPassMs": 0,
                             **{name: 1000 if stage == "warmup" else 10 + index for name in TIMINGS},
                             **{name: 1 for name in COUNTERS},
                             "activeEntities": 530, "visibleMeshes": 512 if stage == "dense" else 18})
        return rows

    def write(self, root, rows):
        file = root / "frames.csv"
        with file.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return file

    def test_warmup_is_separate_and_unavailable_gpu_cannot_pass_gpu_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            summary = summarize_frames(self.write(Path(temporary), self.rows()), 3)
            self.assertEqual(summary["quiet"]["timingsMs"]["frameMs"]["max"], 12)
            self.assertIsNone(summary["quiet"]["timingsMs"]["gpuPassMs"])
            self.assertEqual(evaluate_budgets(summary, {"quiet": {"frameP95Ms": 12}}), [])
            self.assertTrue(evaluate_budgets(summary, {"quiet": {"gpuPassP95Ms": 100}}))
            self.assertTrue(evaluate_budgets(summary, {"dense": {"activeEntitiesMax": 100}}))

    def test_missing_samples_nonfinite_and_duplicate_frames_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for field, value in (("frameMs", "nan"), ("privateBytes", "-1"), ("frame", "1"),
                                 ("gpuTimingsAvailable", "yes")):
                rows = self.rows()
                rows[-1][field] = value
                with self.subTest(field=field), self.assertRaises(SmokeFailure):
                    summarize_frames(self.write(root, rows), 3)
            rows = [row for row in self.rows() if not (row["stage"] == "dense" and row["frame"] == 9)]
            with self.assertRaisesRegex(SmokeFailure, "measured dense"):
                summarize_frames(self.write(root, rows), 3)

    def test_completed_flag_alone_does_not_prove_soak_or_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            summary = summarize_frames(self.write(Path(temporary), self.rows()), 3)
            config = {"sceneCycles": 1, "soakSeconds": 10}
            end = {name: 1 for name in ("activeEntities", "materials", "textures", "geometry", "skinPalettes", "gpuInstances")}
            end["queuedJobs"] = 0
            report = {"format": "arc.offline-qa-report", "version": 1, "completed": True,
                      "config": config, "cycles": [{"kind": "session", "end": end}], "soakElapsedSeconds": 10}
            stopped = {"activeSpawned": 0, "spawned": 16, "destroyed": 16, "spawnCommands": 2,
                       "routedP": 1, "worldActions": 1, "value": 64, "paused": False}
            stdout = ("ARC offline QA fixture installed\nARC offline QA fixture stopped " + json.dumps(stopped) + "\n"
                      "ARC offline particles installed\nARC offline particles stopped live=0 pool=0 clean=1\n"
                      "ARC offline services installed 1\nARC offline services stopped 1\n"
                      + "ARC interaction pause 1\nARC interaction pause 0\n" * 2)
            self.assertEqual(validate_native_report(report, config, summary, stdout)["sessions"], 1)
            with self.assertRaisesRegex(SmokeFailure, "cleanup"):
                validate_native_report(report, config, summary, stdout + "ARC offline QA fixture installed\n")
            with self.assertRaisesRegex(SmokeFailure, "wall-clock"):
                validate_native_report({**report, "soakElapsedSeconds": 9}, config, summary, stdout)
            with self.assertRaisesRegex(SmokeFailure, "queued work"):
                validate_native_report({**report, "cycles": [{"kind": "session", "end": {**end, "queuedJobs": 1}}]}, config, summary, stdout)
            with self.assertRaisesRegex(SmokeFailure, "bounded state"):
                validate_native_report({**report, "cycles": [*report["cycles"], {"kind": "soak", "end": {**end, "materials": 2}}]}, config, summary, stdout)
            for field in ("routedP", "worldActions"):
                duplicate = stdout.replace(json.dumps(stopped), json.dumps({**stopped, field: 2}))
                with self.subTest(field=field), self.assertRaisesRegex(SmokeFailure, "duplicated"):
                    validate_native_report(report, config, summary, duplicate)


if __name__ == "__main__":
    unittest.main()
