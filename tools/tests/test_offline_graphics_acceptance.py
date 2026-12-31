"""Reject damaged graphics evidence and incomplete pacing runs."""
import csv
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_graphics_acceptance import Capture, STAGES, verify_timings
from verify_relocated_package import SmokeFailure


class GraphicsEvidenceTests(unittest.TestCase):
    def test_capture_rejects_truncation_nonfinite_hdr_and_wrong_extent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata = {"width": 4, "height": 4, "renderWidth": 4, "renderHeight": 4}
            (root / "test.json").write_text(json.dumps(metadata))
            (root / "test.ppm").write_bytes(b"P6\n4 4\n255\n" + bytes([100, 80, 60]) * 16)
            hdr = struct.pack("<4e", 1, 2, 3, 1) * 16
            (root / "test.rgba16f").write_bytes(hdr)
            (root / "test.r32u").write_bytes(bytes(64))
            Capture(root, "test")
            for corrupted, message in ((hdr[:-1], "truncated"),
                                       (struct.pack("<e", float("nan")) + hdr[2:], "non-finite")):
                (root / "test.rgba16f").write_bytes(corrupted)
                with self.assertRaisesRegex(SmokeFailure, message):
                    Capture(root, "test")
            (root / "test.rgba16f").write_bytes(hdr)
            (root / "test.json").write_text(json.dumps({**metadata, "renderWidth": 2}))
            with self.assertRaisesRegex(SmokeFailure, "extents differ"):
                Capture(root, "test")

    def test_float32_capture_preserves_solar_range_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata = {"width": 4, "height": 4, "renderWidth": 4, "renderHeight": 4, "hdrFormat": "rgba32f"}
            (root / "test.json").write_text(json.dumps(metadata))
            (root / "test.ppm").write_bytes(b"P6\n4 4\n255\n" + bytes([100, 80, 60]) * 16)
            (root / "test.r32u").write_bytes(bytes(64))
            hdr = struct.pack("<4f", 1e9, .25, .125, 1) * 16
            (root / "test.rgba32f").write_bytes(hdr)
            self.assertEqual(Capture(root, "test").linear(15), (1e9, .25, .125))
            for corrupted, message in ((hdr[:-1], "truncated"),
                                       (struct.pack("<f", float("inf")) + hdr[4:], "non-finite")):
                (root / "test.rgba32f").write_bytes(corrupted)
                with self.assertRaisesRegex(SmokeFailure, message):
                    Capture(root, "test")

    def test_timing_ignores_capture_stalls_and_rejects_missing_or_invalid_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for values in STAGES:
                for frame in range(1, values[1] + 1):
                    rows.append({"stage": values[0], "frame": frame, "capture": values[-1],
                                 "wall_ms": 500 if values[-1] else 16,
                                 "present_ms": 12, "gpu_pass_ms": 0})

            def write():
                with (root / "timings.csv").open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)

            write()
            metrics = verify_timings(root)
            self.assertEqual(metrics["wall_ms"]["maximum"], 16)
            self.assertFalse(metrics["gpu_pass_ms"]["available"])
            rows[-1]["wall_ms"] = "nan"
            write()
            with self.assertRaisesRegex(SmokeFailure, "Invalid wall_ms"):
                verify_timings(root)
            rows.pop()
            write()
            with self.assertRaisesRegex(SmokeFailure, "missing or duplicated"):
                verify_timings(root)


if __name__ == "__main__":
    unittest.main()
