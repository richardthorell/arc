"""QA-4 source identity, clean baseline, schema diff and rollback orchestration contracts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import offline_sdk_upgrade_acceptance as upgrade
from verify_relocated_package import SmokeFailure


class SdkUpgradeEvidenceTests(unittest.TestCase):
    def project(self, root):
        root.mkdir()
        (root / "Source/OfflineFixtureShared").mkdir(parents=True)
        (root / "Source/OfflineFixtureShared/RuntimeSystem.h").write_text("fixture code", encoding="utf-8")
        (root / "Content").mkdir()
        (root / "Content/Startup.arcscene").write_text("scene", encoding="utf-8")
        (root / "CMakeLists.txt").write_text("project(OfflineFixture)", encoding="utf-8")
        (root / "OfflineFixture.arcproject").write_text("{}", encoding="utf-8")
        return root

    def test_source_snapshot_excludes_caches_but_detects_authored_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = self.project(root / "project")
            (project / "Build").mkdir()
            (project / "Build/cache").write_text("generated")
            before = upgrade.source_inventory(project)
            upgrade.copy_sources(project, root / "snapshot", before)
            self.assertEqual(before, upgrade.source_inventory(root / "snapshot"))
            self.assertFalse((root / "snapshot/Build").exists())
            (project / "Content/Startup.arcscene").write_text("changed", encoding="utf-8")
            self.assertNotEqual(upgrade.inventory_digest(before), upgrade.inventory_digest(upgrade.source_inventory(project)))

    def test_known_good_requires_exact_recorded_full_feature_sdk(self):
        identity = {"commit": "a" * 40, "configuration": "RelWithDebInfo"}
        evidence = {"status": "passed", "sdk": identity, "animationAndEffectsRenderedVerified": True}
        upgrade.verify_known_good(evidence, identity)
        for changed in ({"status": "failed"}, {"animationAndEffectsRenderedVerified": False},
                        {"sdk": {**identity, "commit": "b" * 40}}):
            with self.subTest(changed=changed), self.assertRaises(SmokeFailure):
                upgrade.verify_known_good({**evidence, **changed}, identity)

    def test_schema_inventory_ignores_package_placement_and_preserves_versions(self):
        artifact = {"type": "material", "name": "runtime", "schema": "parameters", "schemaVersion": 1,
                    "chunk": "first", "offset": 10}
        manifest = {"format": "arc.cook-manifest", "version": 1, "artifacts": [artifact]}
        before = upgrade.asset_schemas(manifest)
        after = upgrade.asset_schemas({**manifest, "artifacts": [{**artifact, "chunk": "second", "offset": 100}]})
        self.assertEqual(upgrade.inventory_delta(before, after), {"added": [], "removed": [], "changed": []})
        after = upgrade.asset_schemas({**manifest, "artifacts": [{**artifact, "schemaVersion": 2}]})
        self.assertEqual(upgrade.inventory_delta(before, after)["changed"], ["material/runtime"])

    def test_stage_build_identity_hashes_exact_manifest_bytes_without_build_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.project(root / "source")
            (source / "OfflineFixture.arcproject").write_text('{"guid":"fixture-guid"}', encoding="utf-8")
            inputs = upgrade.source_inventory(source)
            workspace, artifacts = root / "work", root / "evidence"
            artifacts.mkdir()
            manifest = {"format": "arc.distribution", "formatVersion": 1, "role": "client",
                        "target": {"configuration": "RelWithDebInfo"}}
            manifest_bytes = (json.dumps(manifest, indent=2).replace("\n", "\r\n") + "\r\n").encode("utf-8")
            cooked_manifest = root / "fixture.arccookmanifest"
            cooked_manifest.write_text(json.dumps({"format": "arc.cook-manifest", "version": 1,
                                                    "artifacts": []}), encoding="utf-8")

            def command(label, argv, *unused):
                if label == "content":
                    return json.dumps({"manifest": str(cooked_manifest)})
                if label == "package":
                    release = Path(argv[argv.index("--output") + 1])
                    release.mkdir(parents=True)
                    (release / "arc-distribution.json").write_bytes(manifest_bytes)
                return ""

            def smoke(*args, **kwargs):
                capture = args[4]
                capture.mkdir(parents=True)
                (capture / "stdout.txt").write_text("fixture evidence", encoding="utf-8")

            with patch.object(upgrade, "command", side_effect=command), \
                    patch.object(upgrade, "verify_editor_module", return_value=1), \
                    patch.object(upgrade, "verify_distribution", return_value=manifest), \
                    patch.object(upgrade, "smoke", side_effect=smoke), \
                    patch.object(upgrade, "verify_feature_captures", return_value={}):
                result = upgrade.run_stage("baseline", root / "sdk", {"engineVersion": "0.1.0"}, source,
                                           inputs, workspace, artifacts, "RelWithDebInfo", "Ninja", "cmake", 10, 10)
            self.assertEqual(result["distributionBuildId"], hashlib.sha256(manifest_bytes).hexdigest())
            self.assertNotEqual(result["distributionBuildId"], hashlib.sha256(json.dumps(manifest).encode()).hexdigest())
            self.assertEqual(json.loads((artifacts / "baseline/result.json").read_text())["distributionBuildId"],
                             result["distributionBuildId"])

    def test_candidate_failure_still_attempts_and_records_baseline_rollback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = self.project(root / "project")
            sdks = [root / "baseline", root / "candidate"]
            for index, sdk in enumerate(sdks):
                (sdk / "include/arc").mkdir(parents=True)
                (sdk / "include/arc/test.h").write_text(str(index), encoding="utf-8")
            identities = [{"commit": str(index + 1) * 40, "configuration": "RelWithDebInfo"} for index in range(2)]
            evidence = root / "known-good.json"
            evidence.write_text(json.dumps({"status": "passed", "sdk": identities[0],
                                            "animationAndEffectsRenderedVerified": True}), encoding="utf-8")
            args = argparse.Namespace(artifacts=root / "artifacts", workspace=root / "workspace", project=project,
                                      baseline_sdk=sdks[0], candidate_sdk=sdks[1], baseline_evidence=evidence,
                                      configuration="RelWithDebInfo", generator="Ninja", cmake="cmake", timeout=10,
                                      build_timeout=10)
            called = []

            def stage(label, *unused):
                called.append(label)
                if label == "candidate":
                    raise SmokeFailure("incompatible API")
                return {"label": label, "completed": True, "assetSchemas": {"material/runtime": ["v1"]}}

            with patch.object(upgrade, "os", SimpleNamespace(name="nt")), \
                    patch.object(upgrade, "clean_sdk_identity", side_effect=identities), \
                    patch.object(upgrade, "run_stage", side_effect=stage), \
                    self.assertRaisesRegex(SmokeFailure, "rollback succeeded"):
                upgrade.run_upgrade_acceptance(args)
            self.assertEqual(called, ["baseline", "candidate", "rollback"])
            result = json.loads((args.artifacts / "result.json").read_text(encoding="utf-8"))
            self.assertFalse(result["completed"])
            self.assertTrue(result["rollbackVerified"])
            self.assertFalse(result["stages"][1]["completed"])


if __name__ == "__main__":
    unittest.main()
