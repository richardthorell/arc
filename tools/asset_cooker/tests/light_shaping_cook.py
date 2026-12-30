"""Exercise required light dependencies through the actual cooker and package CLI."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def main():
    cooker = Path(sys.argv[1]).resolve()
    test_root = Path(sys.argv[2]).resolve()
    test_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="light-shaping-", dir=test_root) as directory:
        root = Path(directory)
        content = root / "assets"
        content.mkdir()

        def write(path, value):
            path.write_text(json.dumps(value), encoding="utf-8")

        target = "windows-x64-vulkan"
        write(root / "Lighting.arcproject", {
            "format": "arc-project", "formatVersion": 3,
            "guid": "00000000-0000-4000-8000-000000009160", "name": "Light Shaping",
            "engineVersion": "0.1.0",
            "paths": {"source": "Source", "content": "assets", "config": "Config", "plugins": "Plugins",
                      "saved": "Saved", "intermediate": "Intermediate", "build": "Build"},
            "assetRoots": ["assets"], "modules": [], "plugins": [], "startupScenes": [],
            "targetPlatforms": [{"id": target, "enabled": True}],
            "toolchain": {"compiler": "auto", "minimumVersion": "", "generator": "auto",
                          "architecture": "x86_64", "cppStandard": 20},
            "buildConfigurations": ["Debug", "RelWithDebInfo", "Shipping"],
            "renderer": {"backend": "vulkan", "api": "1.2", "quality": "standard"},
            "cookProfiles": [{"id": target, "platform": "windows", "architecture": "x86_64",
                              "renderer": "vulkan", "api": "1.2", "textures": {"outputs": ["bc"], "quality": "balanced"},
                              "configuration": "Shipping"}],
            "package": {"applicationName": "Lighting", "companyName": "", "output": "Build/Packages", "regionChunks": True},
            "settings": {"editor": "Config/Editor.json", "renderer": "Config/Renderer.json", "input": "Config/Input.json"},
        })
        scene_id = "00000000-0000-4000-8000-000000009161"
        cookie_id = "00000000-0000-4000-8000-000000009162"
        ies_id = "00000000-0000-4000-8000-000000009163"
        owner = "00000000-0000-4000-8000-000000009164"
        spot_type = "a7c00000000000010000000000000010"
        texture_type = "a7ca55e7-0000-0001-0000-000000000005"
        ies_type = "a7ca55e7-0000-0001-0000-000000000013"
        cookie = {"guid": cookie_id, "expectedType": texture_type, "pathHint": "assets/cookie.tga"}
        ies = {"guid": ies_id, "expectedType": ies_type, "pathHint": "assets/lamp.ies"}
        write(content / "lighting.arcscene", {
            "format": "arc.scene", "formatVersion": 3, "scene": {"id": scene_id, "name": "Lighting"},
            "entities": [{"id": owner, "parent": None, "order": 0, "components": {
                "SpotLight": {"typeId": spot_type, "version": 5, "color": [1, 1, 1], "intensity": 800,
                              "range": 10, "innerAngle": 0.3, "outerAngle": 0.7, "cookie": cookie, "iesProfile": ies}}}],
            "dependencies": [{**reference, "ownerEntity": owner, "ownerComponent": spot_type,
                              "ownerField": f"{field:016x}", "required": True}
                             for reference, field in [(cookie, 1), (ies, 2)]],
        })
        for name, guid, kind, importer in [("lighting.arcscene", scene_id, 1, 1),
                                            ("cookie.tga", cookie_id, 5, 5), ("lamp.ies", ies_id, 0x13, 0x14)]:
            write(content / (name + ".arcmeta"), {
                "format": "arc.asset-meta", "formatVersion": 1, "guid": guid,
                "importer": f"a7ca55e7-0000-0002-0000-{importer:012x}",
                "type": f"a7ca55e7-0000-0001-0000-{kind:012x}",
                "settings": {}, "settingsVersion": 1, "subassets": [],
            })
        # A self-contained 2x2 uncompressed TGA and asymmetric Type C distribution.
        (content / "cookie.tga").write_bytes(struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 2, 2, 24, 32)
                                             + bytes([0, 0, 0, 255, 255, 255] * 2))
        profile = "IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 3 1 1 1 1 1 1 1 0 10\n0 90 180\n0\n100 50 0\n"
        (content / "lamp.ies").write_text(profile, encoding="ascii")

        def run(action, success=True):
            command = [str(cooker), action, "--project", str(root), "--output", str(root / "out"), "--json"]
            if action != "verify":
                command += ["--root", "assets/lighting.arcscene"]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
            if (completed.returncode == 0) != success:
                raise AssertionError(f"{action} returned {completed.returncode}:\n{completed.stdout}\n{completed.stderr}")
            return completed.stdout + completed.stderr

        run("cook")
        manifests = list((root / "out").rglob("*.arccookmanifest"))
        assert manifests, "Cook did not publish a manifest"
        manifest = manifests[0].read_text(encoding="utf-8")
        assert cookie_id in manifest and ies_id in manifest, "Required light dependencies missing"
        assert "a7ca55e7-0000-0004-0000-000000000013" in manifest, "IES artifact schema missing"
        run("package")
        run("verify")
        # A Type B profile must fail the cook; it cannot silently use Type C projection.
        (content / "lamp.ies").write_text(profile.replace("3 1 1 1", "3 1 2 1"), encoding="ascii")
        assert "Type C" in run("cook", success=False)
        (content / "lamp.ies").unlink()
        run("cook", success=False)
    print("Light cookie/IES dependency cook, package, verification and failures passed")


if __name__ == "__main__":
    main()
