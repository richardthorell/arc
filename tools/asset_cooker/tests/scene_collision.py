"""Collision extraction: selected instances, mirrored winding and reproducibility."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    inspector, repository, test_root = map(Path, sys.argv[1:])
    test_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scene-collision-", dir=test_root) as directory:
        root = Path(directory)
        source = repository / "assets/fixtures/import/bent_quad.fbx"
        report = root / "report.json"
        prefix = [str(inspector), str(source), str(repository), str(report)]
        subprocess.run(prefix, check=True, capture_output=True)
        scene = json.loads(report.read_text())
        ids = [n["sourceId"] for n in scene["nodes"] if n["mesh"] is not None]
        recipe = {"formatVersion": 1, "nodeIds": ids, "targetRatio": 1, "maxErrorMeters": 0,
                  "rootMatrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]}
        selection, output = root / "selection.json", root / "shape.arccollision"

        def extract(success=True):
            selection.write_text(json.dumps(recipe))
            result = subprocess.run(prefix + ["--collision", str(selection), str(output)], capture_output=True, text=True)
            assert (result.returncode == 0) == success, result.stdout + result.stderr
            return output.read_bytes() if success else result.stderr

        first = extract()
        assert extract() == first, "Collision extraction is not deterministic"
        base = json.loads(first)
        assert base["kind"] == "mesh" and base["indices"] and len(base["indices"]) % 3 == 0
        assert len(base["vertices"]) == len(set(map(tuple, base["vertices"]))), "Unwelded positions"
        recipe["rootMatrix"] = [2, 0, 0, 7, 0, 3, 0, 5, 0, 0, -1, 4, 0, 0, 0, 1]
        mirrored = json.loads(extract())

        def canonical(triangle):
            index = triangle.index(min(triangle))
            return tuple(triangle[index:] + triangle[:index])

        def triangles(shape, transform):
            vertices = [transform(p) for p in shape["vertices"]]
            return {canonical([vertices[i] for i in shape["indices"][offset:offset + 3]])
                    for offset in range(0, len(shape["indices"]), 3)}

        expected = triangles(base, lambda p: (round(p[0] * 2 + 7, 4), round(p[1] * 3 + 5, 4), round(-p[2] + 4, 4)))
        expected = {canonical([t[0], t[2], t[1]]) for t in expected}
        actual = triangles(mirrored, lambda p: tuple(round(v, 4) for v in p))
        assert actual == expected, "Mirrored/nonuniform transform lost geometry or winding"
        recipe['worldBounds'] = {'minimum': [-100, -100, -100], 'maximum': [100, 100, 100]}
        assert json.loads(extract()) == mirrored, 'Enclosing bounds changed collision'
        recipe['worldBounds'] = {'minimum': [1000, 1000, 1000], 'maximum': [1001, 1001, 1001]}
        assert 'nondegenerate' in extract(False)
        recipe['worldBounds']['maximum'] = recipe['worldBounds']['minimum']
        assert 'extents' in extract(False)
        del recipe['worldBounds']
        recipe["nodeIds"] = ids + ["missing/source/node"]
        assert "not found" in extract(False)
        recipe["nodeIds"] = ids + ids
        assert "duplicate" in extract(False)
        recipe["nodeIds"] = []
        assert "empty" in extract(False)
    print("Collision selection, welding, mirrored winding and reproducibility passed")


if __name__ == "__main__":
    main()
