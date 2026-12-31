"""Assemble the pinned FBX sources through ARC's importer into a normal scene.

Existing authored entities and materials are retained on reimport. New source
nodes are added by stable identity; removals are reported for explicit review.
No source FBX or texture is changed by this tool.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import uuid

PROJECT = Path(__file__).resolve().parents[1]
NAMESPACE = uuid.UUID("2a2e1d64-0256-4810-9c36-c33cf406871a")


def identity(name: str) -> str:
    return str(uuid.uuid5(NAMESPACE, name))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def metadata(path: Path, kind: int, guid: str | None = None) -> dict:
    sidecar = path.with_name(path.name + ".arcmeta")
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    value = {"format": "arc.asset-meta", "formatVersion": 1,
             "guid": guid or identity(path.relative_to(PROJECT).as_posix()),
             "type": f"a7ca55e7-0000-0001-0000-{kind:012x}",
             "importer": f"a7ca55e7-0000-0002-0000-{kind:012x}",
             "settings": {}, "settingsVersion": 1, "subassets": []}
    write_json(sidecar, value)
    return value


def reference(path: Path, kind: int) -> dict:
    meta = metadata(path, kind)
    return {"guid": meta["guid"], "expectedType": meta["type"],
            "pathHint": path.relative_to(PROJECT).as_posix()}


def component(kind: int, version: int, **values) -> dict:
    return {"typeId": f"a7c000000000000100000000000000{kind:02x}", "version": version, **values}


def entity(key: str, name: str, order: int, parent=None, **transform) -> dict:
    return {"id": identity(key), "parent": parent, "order": order, "components": {
        "Name": component(1, 1, value=name), "Active": component(4, 2, active=True),
        "Transform": component(2, 1, position=transform.get("position", [0, 0, 0]),
                               rotation=transform.get("rotation", [0, 0, 0, 1]),
                               scale=transform.get("scale", [1, 1, 1]))}}


def initial_material(source: str, material: dict) -> Path:
    # Initial assignments retain source colors and base textures. The lighting
    # milestone replaces these with reviewed material families and packed maps.
    name = re.sub(r"[^A-Za-z0-9_-]", "_", material["name"])
    path = PROJECT / "Content/Materials/Imported" / f"{source}_{name}.arcmat"
    if not path.exists():
        nodes = [{"id": "output", "type": "output", "position": [600, 0], "values": {}},
                 {"id": "color", "type": "colorRgba", "position": [0, 0],
                  "values": {"value": material["baseColor"]}}]
        links = []

        def link(node, pin, target, target_pin):
            links.append({"id": f"{node}-{pin}-{target}-{target_pin}",
                          "from": {"nodeId": node, "pin": pin},
                          "to": {"nodeId": target, "pin": target_pin}})

        texture = material["textures"]["baseColor"]
        if texture:
            if not (PROJECT / texture).is_file():
                raise ValueError(f"Missing source texture: {texture}")
            nodes += [{"id": "texture", "type": "textureSample2D", "position": [0, 200],
                       "values": {"texture": texture.removeprefix("Content/"), "dimension": "2d"}},
                      {"id": "multiply", "type": "multiply", "position": [300, 0], "values": {}}]
            link("texture", "rgb", "multiply", "a")
            link("color", "rgb", "multiply", "b")
            link("multiply", "result", "output", "baseColor")
        else:
            link("color", "rgb", "output", "baseColor")
        for field in ["roughness", "metallic"]:
            nodes.append({"id": field, "type": "constant", "position": [0, 400],
                          "values": {"value": material[field]}})
            link(field, "value", "output", field)
        write_json(path, {"version": 4, "name": material["name"], "domain": "surface",
                          "blendMode": "opaque", "shadingModel": "standard",
                          "doubleSided": material["doubleSided"],
                          "graph": {"version": 1, "nodes": nodes, "connections": links}})
    metadata(path, 3)
    return path


def assemble(inspector: Path) -> None:
    assembly = json.loads((PROJECT / "Authoring/Assembly.json").read_text(encoding="utf-8"))
    descriptor = json.loads((PROJECT / "Bistro.arcproject").read_text(encoding="utf-8"))
    target = PROJECT / assembly["scene"]
    prior = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    existing = {item["id"]: item for item in prior.get("entities", [])}
    generated = []
    inventory = {"formatVersion": 1, "sources": {}}
    saved = PROJECT / "Saved/Import"
    saved.mkdir(parents=True, exist_ok=True)
    for source in assembly["sources"]:
        report_path = saved / (source["id"] + ".json")
        subprocess.run([str(inspector), str(PROJECT / source["path"]), str(PROJECT), str(report_path)], check=True)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["diagnostics"]:
            raise ValueError(f"{source['id']}: {report['diagnostics']}")
        inventory["sources"][source["id"]] = report["counts"]
        root = entity(source["id"], source["id"].title(), len(generated), **source)
        generated.append(root)
        materials = [reference(initial_material(source["id"], m), 3) for m in report["materials"]]
        mesh_source = reference(PROJECT / source["path"], 7)
        ids = [identity(source["id"] + "/" + node["sourceId"]) for node in report["nodes"]]
        for index, node in enumerate(report["nodes"]):
            parent = root["id"] if node["parent"] < 0 else ids[node["parent"]]
            item = entity(source["id"] + "/" + node["sourceId"], node["name"], index, parent, **{
                k: node[k] for k in ["position", "rotation", "scale"]})
            if node["mesh"] is not None:
                if node["material"] is None:
                    raise ValueError(f"Unassigned source material: {node['sourceId']}")
                item["components"]["MeshRenderer"] = component(8, 5, visible=True, castsShadows=True,
                                                                   receivesShadows=True, representationPolicy=1)
                item["assetBinding"] = {"version": 2, "kind": "imported", "source": mesh_source,
                                        "subresource": report["meshes"][node["mesh"]]["sourceId"],
                                        "material": materials[node["material"]]}
            overrides = source["nodeOverrides"].get(node["sourceId"], {})
            for name, values in overrides.get("components", {}).items():
                item["components"].setdefault(name, {}).update(values)
            generated.append(item)
    # These initial view/light defaults are ordinary editable ARC components.
    camera = entity("camera", "Bistro Camera", len(generated), position=[3, 2.2, 5])
    camera["components"]["Camera"] = component(7, 2, projection=0, fovY=1.0471975512, near=0.05, far=500,
        orthographicHeight=10, active=True, clearColor=[0.1, 0.2, 0.3, 1],
        exposure={"mode": 0, "metering": 0, "manualEV100": 10, "compensationEV": 0,
                  "minimumEV100": 6, "maximumEV100": 14, "brightenSpeed": 3, "darkenSpeed": 1})
    sun = entity("sun", "Bistro Sun", len(generated) + 1, rotation=[-0.3826834324, 0, 0, 0.9238795325])
    sun["components"]["DirectionalLight"] = component(14, 5, color=[1, 0.95, 0.88], intensity=50000,
        castsShadows=True, enabled=True, intensityUnit=3, useColorTemperature=False, temperatureKelvin=5300,
        sourceAngle=0.0093)
    generated += [camera, sun]
    ids = {item["id"] for item in generated}
    # Never overwrite an editor-authored material/transform/component on reimport.
    entities = [existing.get(item["id"], item) for item in generated]
    retained = [item for key, item in existing.items() if key not in ids]
    entities += retained
    dependencies = []
    for item in entities:
        binding = item.get("assetBinding", {})
        for field, key in [(1, "source"), (2, "material")]:
            if key in binding:
                dependencies.append({**binding[key], "ownerEntity": item["id"],
                    "ownerComponent": "a7c00000000000010000000000000008", "ownerField": f"{field:016x}", "required": True})
    # Preserve unrelated authored dependencies as well as newly imported ones.
    for dependency in prior.get("dependencies", []):
        if dependency not in dependencies:
            dependencies.append(dependency)
    scene_id = descriptor["startupScenes"][0]["guid"]
    document = {"format": "arc.scene", "formatVersion": 3, "scene": {"id": scene_id, "name": "Bistro"},
                "entities": entities, "dependencies": dependencies}
    unsealed = saved / "assembly.json"
    write_json(unsealed, document)
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(inspector), "--seal", str(unsealed), str(target)], check=True)
    metadata(target, 1, scene_id)
    write_json(PROJECT / "Authoring/Inventory.json", inventory)
    print(f"Assembled {len(generated)} entities; retained {len(retained)} additional authored entities")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspector", required=True, type=Path, help="Built or installed arc-scene-inspect executable")
    args = parser.parse_args()
    assemble(args.inspector.resolve(strict=True))


if __name__ == "__main__":
    main()
