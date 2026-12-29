"""Validate native QA evidence, without treating fabricated rows as graphics acceptance."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_qa_acceptance import (COUNTERS, TIMINGS, evaluate_budgets, run_native_acceptance, summarize_frames,
                                   validate_effect_cleanup, validate_native_report, windows_cpu_model, windows_power_scheme)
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
            stopped = {"world": 1, "fixedTicks": 240, "activeSpawned": 0, "spawned": 16, "destroyed": 16, "spawnCommands": 2,
                       "routedP": 1, "worldActions": 1, "value": 64, "paused": False}
            stdout = ("ARC offline QA fixture installed\nARC offline QA fixture stopped " + json.dumps(stopped) + "\n"
                      "ARC offline particles installed\nARC offline particles stopped live=0 pool=0 clean=1\n"
                      "ARC offline services installed 1\nARC offline services stopped 1\n"
                      "ARC offline animation GPU instances: sharedMesh=1 palettes=2 clips=3\n"
                      "ARC offline animation stopped: instances=0 assets=0 released=1\n"
                      "ARC offline audio stopped events=1 device=1 deviceSamples=100 samples=100 clean=1\n"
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


class EffectCleanupTests(unittest.TestCase):
    def setUp(self):
        self.stopped = [{"world": 1, "fixedTicks": 240, "routedP": 1},
                        {"world": 2, "fixedTicks": 1500, "routedP": 20},
                        {"world": 3, "fixedTicks": 0, "routedP": 0}]
        self.start = "ARC offline animation GPU instances: sharedMesh=1 palettes=2 clips=3\n"
        self.stop = "ARC offline animation stopped: instances=0 assets=0 released=1\n"
        self.audio = [f"ARC offline audio stopped events={value['routedP']} device=1 deviceSamples=100 samples=100 clean=1\n"
                      for value in self.stopped]
        self.stdout = (self.start + self.audio[0] + self.stop +
                       self.start + self.audio[1] + self.stop + self.audio[2])

    def test_quiet_dense_event_counts_and_zero_tick_world_have_complete_cleanup(self):
        result = validate_effect_cleanup(self.stdout, self.stopped, 3)
        self.assertEqual(result["animationInitializedWorlds"], 2)
        self.assertEqual(result["animationStops"], 2)
        self.assertEqual([value["events"] for value in result["audioStops"]], [1, 20, 0])

    def test_missing_duplicate_or_unclean_animation_evidence_is_rejected(self):
        cases = {"missing start": self.stdout.replace(self.start, "", 1),
                 "missing stop": self.stdout.replace(self.stop, "", 1),
                 "duplicate start": self.stdout + self.start,
                 "duplicate stop": self.stdout + self.stop,
                 "live instance": self.stdout.replace("instances=0", "instances=1", 1),
                 "live asset": self.stdout.replace("assets=0", "assets=1", 1),
                 "not released": self.stdout.replace("released=1", "released=0", 1),
                 "both missing": self.stdout.replace(self.start, "", 1).replace(self.stop, "", 1)}
        for name, stdout in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(SmokeFailure, "Animation cleanup"):
                validate_effect_cleanup(stdout, self.stopped, 3)

    def test_missing_duplicate_unclean_or_malformed_audio_evidence_is_rejected(self):
        cases = {"missing": self.stdout.replace(self.audio[0], "", 1),
                 "duplicate": self.stdout + self.audio[1],
                 "unclean": self.stdout.replace("clean=1", "clean=0", 1),
                 "malformed": self.stdout.replace("deviceSamples=100", "deviceSamples=invalid", 1)}
        for name, stdout in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(SmokeFailure, "[Aa]udio"):
                validate_effect_cleanup(stdout, self.stopped, 3)

    def test_audio_events_must_match_each_world_not_just_total(self):
        # Swap the ordered worlds while preserving the aggregate of 21 events.
        swapped = self.start + self.audio[1] + self.stop + self.start + self.audio[0] + self.stop + self.audio[2]
        with self.assertRaisesRegex(SmokeFailure, "Audio event delivery mismatch"):
            validate_effect_cleanup(swapped, self.stopped, 3)
        extra = self.stdout.replace("events=0", "events=1", 1)
        with self.assertRaisesRegex(SmokeFailure, "world 3"):
            validate_effect_cleanup(extra, self.stopped, 3)


@unittest.skipUnless(sys.platform == "win32", "Native QA launch contract requires Windows")
class NativeQaLaunchTests(unittest.TestCase):
    def test_startup_failure_retains_the_native_file_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            distribution, artifacts = root / "distribution", root / "artifacts"
            distribution.mkdir()
            manifest = {"format": "arc.distribution", "formatVersion": 1, "role": "client",
                        "target": {"configuration": "Shipping"}, "entrypoint": {"value": "client.exe"}}
            manifest_bytes = (json.dumps(manifest, indent=2).replace("\n", "\r\n") + "\r\n").encode("utf-8")
            (distribution / "arc-distribution.json").write_bytes(manifest_bytes)

            def startup_failure(*args, **kwargs):
                diagnostic = Path(kwargs["env"]["ARC_CI_SMOKE_LOG"])
                self.assertEqual(diagnostic, artifacts / "ci-smoke-diagnostic.txt")
                diagnostic.write_text("failure: cannot load startup content\n", encoding="utf-8")
                return MagicMock(returncode=-5)

            with patch("offline_qa_acceptance.verify_distribution", return_value=manifest), \
                    patch("offline_qa_acceptance.host_metadata", return_value={}), \
                    patch("offline_qa_acceptance.subprocess.run", side_effect=startup_failure), \
                    self.assertRaisesRegex(SmokeFailure, "exited -5"):
                run_native_acceptance(distribution, artifacts)
            self.assertIn("cannot load startup content", (artifacts / "ci-smoke-diagnostic.txt").read_text())
            launch = json.loads((artifacts / "launch.json").read_text())
            self.assertEqual(launch["exitCode"], -5)
            self.assertEqual(launch["distributionBuildId"], hashlib.sha256(manifest_bytes).hexdigest())
            self.assertNotEqual(launch["distributionBuildId"], hashlib.sha256(json.dumps(manifest).encode()).hexdigest())


if __name__ == "__main__":
    unittest.main()
