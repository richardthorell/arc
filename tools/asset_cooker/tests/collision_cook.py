"""Exercise collision dependencies through the normal cook/package pipeline."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

cooker, destination = sys.argv[1:]
Path(destination).mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix="collision-", dir=destination) as directory:
    root = Path(directory)
    content = root / "Content"
    content.mkdir()
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")
    scene = "00000000-0000-4000-8000-000000000591"
    shape = "00000000-0000-4000-8000-000000000592"
    owner = "00000000-0000-4000-8000-000000000596"
    target = "windows-x64-vulkan"
    write(root / "Collision.arcproject", {
        "format":"arc-project", "formatVersion":3, "guid":"00000000-0000-4000-8000-000000000590",
        "name":"Collision", "engineVersion":"0.1.0",
        "paths":{"source":"Source","content":"Content","config":"Config","plugins":"Plugins",
                 "saved":"Saved","intermediate":"Intermediate","build":"Build"},
        "assetRoots":["Content"], "modules":[], "plugins":[], "startupScenes":[],
        "targetPlatforms":[{"id":target,"enabled":True}],
        "toolchain":{"compiler":"auto","minimumVersion":"","generator":"auto","architecture":"x86_64","cppStandard":20},
        "buildConfigurations":["Debug","RelWithDebInfo","Shipping"],
        "renderer":{"backend":"vulkan","api":"1.2","quality":"standard"},
        "cookProfiles":[{"id":target,"platform":"windows","architecture":"x86_64","renderer":"vulkan","api":"1.2",
                         "textures":{"outputs":["bc"],"quality":"balanced"},"configuration":"Shipping"}],
        "package":{"applicationName":"Collision","companyName":"","output":"Build/Packages","regionChunks":True},
        "settings":{"editor":"Config/Editor.json","renderer":"Config/Renderer.json","input":"Config/Input.json"}})
    shape_type = "a7ca55e7-0000-0001-0000-00000000000b"
    collider_type = "a7c0000000000001000000000000002b"
    reference = {"guid":shape,"expectedType":shape_type,"pathHint":"Content/floor.arccollision"}
    write(content / "collision.arcscene", {
        "format":"arc.scene","formatVersion":3,"scene":{"id":scene,"name":"Collision"},
        "entities":[{"id":owner,"parent":None,"order":0,"components":{
            "StaticCollider":{"typeId":collider_type,"version":1,"shape":reference,"enabled":True}}}],
        "dependencies":[{**reference,"ownerEntity":owner,"ownerComponent":collider_type,
                         "ownerField":"0000000000000001","required":True}]})
    write(content / "floor.arccollision", {"version":1,"kind":"box","halfExtents":[10,0.5,10]})
    for name, guid, kind in [("collision.arcscene",scene,1),("floor.arccollision",shape,11)]:
        write(content / (name + ".arcmeta"), {
            "format":"arc.asset-meta","formatVersion":1,"guid":guid,
            "importer":f"a7ca55e7-0000-0002-0000-{kind:012x}","type":f"a7ca55e7-0000-0001-0000-{kind:012x}",
            "settings":{},"settingsVersion":1,"subassets":[]})
    def run(action, success=True):
        command=[cooker,action,"--project",str(root),"--output",str(root / "out"),"--json"]
        if action != "verify": command += ["--root","Content/collision.arcscene"]
        completed=subprocess.run(command,capture_output=True,text=True,timeout=180)
        assert (completed.returncode == 0) == success, completed.stdout + completed.stderr
        return completed.stdout + completed.stderr
    run("cook")
    manifest=next((root / "out").rglob("*.arccookmanifest")).read_text()
    assert shape in manifest and "a7ca55e7000000040000000000000014" in manifest
    cooked=[path for path in root.rglob("*") if path.is_file() and path.read_bytes().startswith(b"ARC_COLLISION_1")]
    assert cooked, [str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()]
    hashes={path:hashlib.sha256(path.read_bytes()).hexdigest() for path in cooked}
    run("cook")
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path,digest in hashes.items())
    run("package")
    run("verify")
    write(content / "floor.arccollision", {"version":2,"kind":"box","halfExtents":[10,0.5,10]})
    assert "version" in run("cook",False)
    (content / "floor.arccollision").unlink()
    run("cook",False)
print("Collision dependency cook, deterministic reuse, package and failure fixtures passed")
