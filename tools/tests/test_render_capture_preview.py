import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
import zlib


SPEC = importlib.util.spec_from_file_location("render_capture_preview", Path(__file__).parents[1] / "render_capture_preview.py")
PREVIEW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREVIEW)


class CapturePreviewTests(unittest.TestCase):
    def test_preserves_pixels_and_refuses_overwrite(self):
        for pixel_format, raw in [(0, bytes([255, 0, 0, 255, 0, 0, 255, 127])),
                                  (1, bytes([0, 0, 255, 255, 255, 0, 0, 127]))]:
            with self.subTest(pixel_format=pixel_format), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "Captures").mkdir()
                source = root / "Captures/0.raw"
                source.write_bytes(raw)
                report = {"capture": {"channels": [{"channel": 0, "format": pixel_format,
                           "width": 2, "height": 1, "file": "0.raw"}]}}
                png = PREVIEW.write_output_preview(root, report).read_bytes()
                self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
                offset, compressed = 8, b""
                while offset < len(png):
                    size = struct.unpack_from(">I", png, offset)[0]
                    name, data = png[offset + 4:offset + 8], png[offset + 8:offset + 8 + size]
                    self.assertEqual(struct.unpack_from(">I", png, offset + 8 + size)[0], zlib.crc32(name + data))
                    if name == b"IDAT":
                        compressed += data
                    offset += size + 12
                self.assertEqual(zlib.decompress(compressed), bytes([0, 255, 0, 0, 255, 0, 0, 255, 127]))
                self.assertEqual(source.read_bytes(), raw)
                with self.assertRaises(FileExistsError):
                    PREVIEW.write_output_preview(root, report)

    def test_rejects_invalid_buffers_and_external_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "Captures").mkdir()
            (root / "Captures/0.raw").write_bytes(b"bad")
            channel = {"channel": 0, "format": 0, "width": 1, "height": 1, "file": "0.raw"}
            report = {"capture": {"channels": [channel]}}
            with self.assertRaises(ValueError):
                PREVIEW.write_output_preview(root, report)
            (root / "outside.raw").write_bytes(bytes(4))
            channel["file"] = "../outside.raw"
            with self.assertRaises(ValueError):
                PREVIEW.write_output_preview(root, report)
            self.assertFalse((root / "output.png").exists())


if __name__ == "__main__":
    unittest.main()
