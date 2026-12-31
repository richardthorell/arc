import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bistro_benchmark", ROOT / "samples/bistro/tools/embed_benchmark_data.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class BenchmarkDataTests(unittest.TestCase):
    def test_shipped_data_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "one.h", Path(directory) / "two.h"
            module.generate(ROOT / "samples/bistro", first)
            module.generate(ROOT / "samples/bistro", second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertIn("10-high-overview", first.read_text())

    def test_invalid_camera_or_timeline_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "Authoring").mkdir()
            bookmarks = {"formatVersion": 1, "bookmarks": [{"id": "entrance", "position": [0, 1, 0], "target": [0, 1, -1]}]}
            (project / "Authoring/Bookmarks.json").write_text(json.dumps(bookmarks))
            (project / "Authoring/Walkthrough.json").write_text(json.dumps({"formatVersion": 1, "waypoints": [[0, 0, 0], [0, 0, 1]]}))
            key = {"seconds": 0, "position": [0, 1, 0], "target": [0, 1, -1]}
            for second in [{**key, "seconds": 0}, {**key, "seconds": 1, "target": [0, 1, 0]},
                           {**key, "seconds": 1, "position": [float("nan"), 1, 0]}]:
                (project / "Authoring/BenchmarkRoute.json").write_text(json.dumps({"formatVersion": 1, "keyframes": [key, second]}))
                with self.assertRaises(ValueError):
                    module.generate(project, project / "result.h")


if __name__ == "__main__":
    unittest.main()
