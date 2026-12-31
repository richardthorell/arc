"""Exercise explicit conventional cooking and the unchanged default artifact set."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    cooker, repository, test_root = (Path(value).resolve() for value in sys.argv[1:])
    test_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="conventional-", dir=test_root) as folder:
        root = Path(folder)
        content = root / "Content"
        content.mkdir()
        project = json.loads((repository / "samples/bistro/Bistro.arcproject").read_text(encoding="utf-8"))
        project.update(name="Mesh Cook Test", modules=[], startupScenes=[])
        (root / "Test.arcproject").write_text(json.dumps(project), encoding="utf-8")
        source = content / "bent.fbx"
        shutil.copyfile(repository / "assets/fixtures/import/bent_quad.fbx", source)
        meta = {"format": "arc.asset-meta", "formatVersion": 1,
                "guid": "17de0000-0000-4000-8000-000000000001",
                "type": "a7ca55e7-0000-0001-0000-000000000007",
                "importer": "a7ca55e7-0000-0002-0000-000000000008",
                "settings": {}, "settingsVersion": 1, "subassets": []}
        sidecar = source.with_suffix(".fbx.arcmeta")

        def cook(policy, success=True):
            meta["settings"] = {} if policy == "default" else {"geometryArtifacts": policy}
            sidecar.write_text(json.dumps(meta), encoding="utf-8")
            before = {p.relative_to(content): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in content.rglob("*") if p.is_file()}
            output = root / policy
            result = subprocess.run([str(cooker), "cook", "--project", str(root), "--root", "Content/bent.fbx",
                                     "--output", str(output), "--json"], capture_output=True, text=True, timeout=180)
            assert (result.returncode == 0) == success, result.stdout + result.stderr
            after = {p.relative_to(content): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in content.rglob("*") if p.is_file()}
            assert before == after, "Cooking published or changed source assets"
            manifests = list(output.rglob("*.arccookmanifest"))
            artifacts = json.loads(manifests[0].read_text(encoding="utf-8"))["artifacts"] if manifests else []
            return artifacts, result.stdout + result.stderr

        artifacts, _ = cook("conventional")
        assert len(artifacts) == 1, "Conventional cook did not publish one geometry artifact"
        mesh_schema = "a7ca55e7000000040000000000000002"
        assert artifacts[0]["schema"] == mesh_schema and artifacts[0]["schemaVersion"] == 3
        digest = artifacts[0]["hash"]
        first = (root / "Intermediate/Cache/cas/sha256" / digest[:2] / digest).read_bytes()
        assert b"ARC_MESH_3" in first[:32]
        repeated, _ = cook("conventional")
        assert repeated == artifacts, "Repeated cook changed geometry"
        artifacts, _ = cook("default")
        assert {a["schema"] for a in artifacts} == {
            mesh_schema, "a7ca55e7000000040000000000000008", "a7ca55e7000000040000000000000009",
            "a7ca55e700000004000000000000000a"}, "Default artifact policy changed"
        _, error = cook("invalid", success=False)
        assert "geometryArtifacts" in error
    print("Conventional/default mesh cooking, deterministic reimport and read-only source checks passed")


if __name__ == "__main__":
    main()
