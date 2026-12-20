"""Installed SDK identity and external fixture contracts."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_client_acceptance import sdk_identity
from d3_shipping_acceptance import command
from verify_relocated_package import SmokeFailure


class OfflineSdkIdentityTests(unittest.TestCase):
    def test_stalled_native_driver_retains_partial_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(SmokeFailure, "timed out"):
                command("native", [sys.executable, "-c",
                        "import time; print('entered driver', flush=True); time.sleep(10)"], root, root, timeout=1)
            self.assertIn("entered driver", (root / "native.stdout.txt").read_text(encoding="utf-8"))
            self.assertTrue((root / "native.stderr.txt").is_file())

    def test_rejects_mismatched_or_unidentified_sdk(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "share/arc/sdk/RelWithDebInfo/build-manifest.json"
            manifest.parent.mkdir(parents=True)
            identity = {"format": "arc-build-manifest", "version": 1, "engineVersion": "0.1.0",
                        "commit": "a" * 40, "sourceDirty": False, "configuration": "RelWithDebInfo",
                        "system": "Windows", "architecture": "AMD64", "compiler": "MSVC 19.44", "generator": "Ninja"}
            manifest.write_text(json.dumps(identity), encoding="utf-8")
            self.assertEqual(sdk_identity(root, "RelWithDebInfo"), identity)
            for changes in ({"configuration": "Shipping"}, {"system": "Linux"},
                            {"commit": "unknown"}, {"compiler": ""}):
                with self.subTest(changes=changes):
                    manifest.write_text(json.dumps({**identity, **changes}), encoding="utf-8")
                    with self.assertRaises(SmokeFailure):
                        sdk_identity(root, "RelWithDebInfo")


if __name__ == "__main__":
    unittest.main()
