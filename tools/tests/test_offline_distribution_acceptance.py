"""Harness regressions use synthetic packages; they are not native QA evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase, main, mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import offline_distribution_acceptance as distribution


class DistributionAcceptanceTests(TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="arc-qa3-unit-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.artifacts = self.root / "evidence"
        self.archive = self.root / "Shipping.zip"
        self.manifest = {
            "format": "arc.distribution", "formatVersion": 1,
            "projectGuid": "11111111-1111-4111-8111-111111111111", "role": "client",
            "target": {"configuration": "Shipping", "platform": "windows", "renderer": "vulkan"},
            "entrypoint": {"kind": "executable", "value": "bin/Game.exe"},
            "runtimeConfig": "Config/runtime.json",
            "content": {"cookManifests": ["Content/game.arccookmanifest"]}, "files": [],
        }
        for relative, kind, data in (
            ("bin/Game.exe", "executable", b"synthetic unit test executable"),
            ("Config/runtime.json", "configuration", b"{}"),
            ("Content/game.arccookmanifest", "content", b"synthetic cooked manifest"),
            ("Content/game.arcpak", "content", b"synthetic cooked payload"),
        ):
            target = self.source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            self.manifest["files"].append({"path": relative, "kind": kind, "size": len(data),
                                            "sha256": hashlib.sha256(data).hexdigest()})
        self.write_manifest()
        self.write_zip()
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(distribution, "WINDOWS", True).start()
        self.calls: list[tuple[list[str], dict]] = []

    def write_manifest(self) -> None:
        (self.source / "arc-distribution.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def write_zip(self) -> None:
        with zipfile.ZipFile(self.archive, "w") as archive:
            for file in self.source.rglob("*"):
                if file.is_file():
                    archive.write(file, file.relative_to(self.source).as_posix())

    def native_stub(self, argv: list[str], **kwargs):
        self.calls.append((argv, kwargs))
        stage = Path(argv[0]).parent.parent
        environment = kwargs["env"]
        diagnostic = Path(environment["ARC_CI_SMOKE_LOG"])
        if (not (stage / "Content/game.arccookmanifest").exists() or
                not (stage / "Content/game.arcpak").exists()):
            diagnostic.write_text(distribution.MISSING_CONTENT_DIAGNOSTIC + "missing file\n", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 4294967291, stdout="", stderr="")
        phase = environment["ARC_QA_DISTRIBUTION_PHASE"]
        settings = Path(environment["ARC_QA_USER_SETTINGS_ROOT"]) / "Input" / "Player0.json"
        if phase == "save":
            self.assertFalse(settings.exists())
            settings.parent.mkdir(parents=True, exist_ok=True)
            settings.write_text('{"contexts":[{"name":"DistributionQA"}]}', encoding="utf-8")
        else:
            self.assertTrue(settings.is_file())
        diagnostic.write_text(distribution.BOOT_MARKER + "\n", encoding="utf-8")
        stdout = "\n".join(distribution.FIXTURE_MARKERS) + "\n"
        stdout += "ARC offline services installed 1\nARC offline services stopped 1\n"
        stdout += distribution.SETTINGS_MARKER.format(phase="saved" if phase == "save" else "loaded") + "\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    def run_harness(self, stub=None, archive=True) -> dict:
        with mock.patch.object(distribution.subprocess, "run", side_effect=stub or self.native_stub):
            return distribution.run_distribution_acceptance(
                self.source, self.archive if archive else None, self.artifacts, 3)

    def test_relocates_both_forms_isolates_storage_and_relaunches_same_profile(self) -> None:
        hostile = {"PATH": "developer-sdk-and-cache", "ARC_CONTENT_SERVER": "http://localhost:7777",
                   "ARC_QA_DISTRIBUTION_PHASE": "untrusted", "ELECTRON_RUN_AS_NODE": "1",
                   "LOCALAPPDATA": "developer-data", "CMAKE_PREFIX_PATH": "developer-sdk",
                   "VK_LAYER_PATH": "developer-vulkan-sdk", "SystemRoot": "C:/Windows"}
        with mock.patch.dict(distribution.os.environ, hostile, clear=True):
            report = self.run_harness()
        self.assertTrue(report["completed"], report)
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(len(report["evidence"]), 4)
        profiles = []
        for argv, options in self.calls:
            executable = Path(argv[0])
            self.assertTrue(executable.is_relative_to(self.artifacts))
            self.assertNotEqual(executable, self.source / "bin/Game.exe")
            self.assertNotEqual(options["cwd"], executable.parent)
            self.assertEqual(argv[1:], ["--ci-smoke-step"])
            self.assertEqual(options["stdin"], subprocess.DEVNULL)
            environment = options["env"]
            for absent in ("CMAKE_PREFIX_PATH", "ELECTRON_RUN_AS_NODE", "ARC_CONTENT_SERVER", "VK_LAYER_PATH"):
                self.assertNotIn(absent, environment)
            self.assertNotIn("developer", environment["PATH"])
            for key in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "TEMP", "TMP", "XDG_CACHE_HOME"):
                self.assertTrue(Path(environment[key]).is_relative_to(self.artifacts))
            profiles.append(environment["LOCALAPPDATA"])
        self.assertEqual(profiles[0], profiles[1])
        self.assertEqual(profiles[2], profiles[3])
        self.assertNotEqual(profiles[0], profiles[2])
        self.assertTrue((self.source / "Content/game.arcpak").exists())
        self.assertTrue((self.source / "Content/game.arccookmanifest").exists())
        distribution.verify_distribution(self.source)
        self.assertTrue(any("physical network disconnection was not measured" in item for item in report["limitations"]))
        self.assertTrue(any("not a clean OS image" in item for item in report["limitations"]))

    def test_retained_file_without_native_semantic_marker_does_not_pass(self) -> None:
        def stub(argv, **kwargs):
            result = self.native_stub(argv, **kwargs)
            result.stdout = "\n".join(line for line in result.stdout.splitlines() if "settings saved" not in line)
            return result
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        self.assertIn("did not verify settings persistence", report["failure"])
        self.assertEqual(len(self.calls), 1)

    def test_native_marker_without_file_does_not_pass(self) -> None:
        def stub(argv, **kwargs):
            result = self.native_stub(argv, **kwargs)
            root = Path(kwargs["env"]["ARC_QA_USER_SETTINGS_ROOT"])
            (root / "Input/Player0.json").unlink()
            return result
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        self.assertIn("without a regular override file", report["failure"])

    def test_relaunch_cannot_silently_replace_settings(self) -> None:
        def stub(argv, **kwargs):
            result = self.native_stub(argv, **kwargs)
            if kwargs["env"].get("ARC_QA_DISTRIBUTION_PHASE") == "load":
                root = Path(kwargs["env"]["ARC_QA_USER_SETTINGS_ROOT"])
                (root / "Input/Player0.json").write_text('{"changed":true}', encoding="utf-8")
            return result
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        self.assertIn("Relaunch rewrote", report["failure"])

    def test_generic_crash_is_not_a_native_missing_content_diagnostic(self) -> None:
        def stub(argv, **kwargs):
            result = self.native_stub(argv, **kwargs)
            if result.returncode:
                Path(kwargs["env"]["ARC_CI_SMOKE_LOG"]).write_text("failure: GPU crashed", encoding="utf-8")
            return result
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        self.assertTrue(report["checks"]["settingsPersistence"])
        self.assertFalse(report["checks"]["nativeMissingContentDiagnostics"])
        self.assertIn("did not produce the native missing-file diagnostic", report["failure"])
        self.assertEqual(len(self.calls), 5)

    def test_timeout_retains_partial_output_and_never_passes(self) -> None:
        def stub(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, 3, output=b"partial client output", stderr=b"waiting")
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        launch = report["evidence"][0]["launches"][0]
        self.assertTrue(launch["timedOut"])
        self.assertEqual(Path(launch["stdout"]).read_text(), "partial client output")
        self.assertEqual(Path(launch["stderr"]).read_text(), "waiting")

    def test_crash_after_failure_diagnostic_does_not_count_as_clean_rejection(self) -> None:
        def stub(argv, **kwargs):
            result = self.native_stub(argv, **kwargs)
            if result.returncode:
                result.returncode = 0xC0000005  # Native access violation, not WinMain's explicit failure return.
            return result
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        self.assertFalse(report["checks"]["nativeMissingContentDiagnostics"])
        self.assertIn("did not produce the native missing-file diagnostic", report["failure"])

    def test_missing_executable_launch_is_not_confused_with_boot_rejection(self) -> None:
        def stub(argv, **kwargs):
            raise FileNotFoundError("native loader unavailable")
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        launch = report["evidence"][0]["launches"][0]
        self.assertFalse(launch["launched"])
        self.assertIn("native loader unavailable", launch["launchError"])

    def test_zip_must_match_directory_identity(self) -> None:
        self.manifest["projectGuid"] = "22222222-2222-4222-8222-222222222222"
        self.write_manifest()
        report = self.run_harness()
        self.assertFalse(report["completed"])
        self.assertIn("same distribution manifest", report["failure"])
        self.assertEqual(len(self.calls), 2)

    def test_no_archive_runs_available_checks_without_claiming_completion(self) -> None:
        report = self.run_harness(archive=False)
        self.assertFalse(report["completed"])
        self.assertFalse(report["checks"]["zipRelocation"])
        self.assertTrue(report["checks"]["nativeMissingContentDiagnostics"])
        self.assertEqual(len(self.calls), 4)

    def test_invalid_configuration_and_guid_fail_before_native_launch(self) -> None:
        self.manifest["target"]["configuration"] = "RelWithDebInfo"
        self.write_manifest()
        report = self.run_harness()
        self.assertFalse(report["completed"])
        self.assertIn("expected Shipping", report["failure"])
        self.manifest["target"]["configuration"] = "Shipping"
        self.manifest["projectGuid"] = "../../outside-profile"
        self.write_manifest()
        report = self.run_harness()
        self.assertFalse(report["completed"])
        self.assertIn("safe canonical projectGuid", report["failure"])
        self.assertEqual(self.calls, [])

    def test_early_failure_replaces_stale_success(self) -> None:
        self.artifacts.mkdir()
        (self.artifacts / "result.json").write_text('{"completed":true}', encoding="utf-8")
        with mock.patch.object(distribution, "WINDOWS", False):
            report = self.run_harness()
        self.assertFalse(report["completed"])
        self.assertFalse(json.loads((self.artifacts / "result.json").read_text())["completed"])

    def test_cannot_relocate_recursively_into_source(self) -> None:
        with self.assertRaisesRegex(distribution.SmokeFailure, "outside the input distribution"):
            distribution.run_distribution_acceptance(self.source, self.archive, self.source / "evidence", 3)
        self.assertFalse((self.source / "evidence").exists())

    def test_package_cannot_write_settings_inside_its_inventory(self) -> None:
        def stub(argv, **kwargs):
            result = self.native_stub(argv, **kwargs)
            (Path(argv[0]).parent / "settings.json").write_text("{}", encoding="utf-8")
            return result
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        self.assertIn("undeclared file", report["failure"])

    def test_self_consistent_manifest_rewrite_is_still_package_mutation(self) -> None:
        def stub(argv, **kwargs):
            result = self.native_stub(argv, **kwargs)
            manifest_path = Path(argv[0]).parent.parent / "arc-distribution.json"
            changed = json.loads(manifest_path.read_text(encoding="utf-8"))
            changed["buildId"] = "unexpected-runtime-edit"
            manifest_path.write_text(json.dumps(changed), encoding="utf-8")
            return result
        report = self.run_harness(stub)
        self.assertFalse(report["completed"])
        self.assertIn("changed the distribution manifest", report["failure"])


if __name__ == "__main__":
    main()
