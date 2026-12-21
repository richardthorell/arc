"""Generated, neutral graphics specimens added to the external SDK fixture."""
from __future__ import annotations

import json
from pathlib import Path
import struct


def prepare_graphics_fixture(project: Path, supplement: Path) -> None:
    folder = project / "Content" / "OfflineVisual"
    scene = json.loads(supplement.read_text(encoding="utf-8"))

    def guid(index: int) -> str:
        return f"ce120000-0000-4000-8000-{index:012x}"

    def reference(index: int, kind: int, name: str) -> dict:
        return {"guid": guid(index), "expectedType": f"a7ca55e7-0000-0001-0000-{kind:012x}",
                "pathHint": "Content/OfflineVisual/" + name}

    def metadata(name: str, index: int, kind: int) -> None:
        (folder / (name + ".arcmeta")).write_text(json.dumps({
            "format": "arc.asset-meta", "formatVersion": 1, "guid": guid(index),
            "type": f"a7ca55e7-0000-0001-0000-{kind:012x}",
            "importer": f"a7ca55e7-0000-0002-0000-{kind:012x}",
            "settings": {}, "settingsVersion": 1, "subassets": [],
        }), encoding="utf-8")

    # A single two-sided quad gives one transparent layer per specimen.
    vertices = [(-1, -1, 0, 0, 0, 1, 0, 0), (1, -1, 0, 0, 0, 1, 1, 0),
                (1, 1, 0, 0, 0, 1, 1, 1), (-1, 1, 0, 0, 0, 1, 0, 1)]
    payload = b"".join(struct.pack("<8f", *v) for v in vertices) + struct.pack("<6H", 0, 1, 2, 0, 2, 3)
    model = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
             "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}],
             "buffers": [{"byteLength": len(payload)}],
             "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 128, "byteStride": 32},
                             {"buffer": 0, "byteOffset": 128, "byteLength": 12}],
             "accessors": [{"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 4,
                            "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
                           {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 4, "type": "VEC3"},
                           {"bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 4, "type": "VEC2"},
                           {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}]}
    document = json.dumps(model, separators=(",", ":")).encode("utf-8")
    document += b" " * (-len(document) % 4)
    (folder / "Panel.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(document) + len(payload)) +
                                      struct.pack("<I4s", len(document), b"JSON") + document +
                                      struct.pack("<I4s", len(payload), b"BIN\0") + payload)
    metadata("Panel.glb", 1, 7)
    for index, (name, color, z) in enumerate((("Red", [2000, 80, 20, 1], 1.1),
                                            ("Blue", [20, 80, 2000, 1], 1.7)), 2):
        material = {"version": 4, "name": "Graphics " + name, "domain": "surface", "blendMode": "blend",
                    "shadingModel": "unlit", "doubleSided": True,
                    "graph": {"version": 1, "nodes": [
                        {"id": "output", "type": "output", "position": [0, 0], "values": {}},
                        {"id": "color", "type": "colorRgba", "position": [0, 0], "values": {"value": color}},
                        {"id": "opacity", "type": "constant", "position": [0, 0], "values": {"value": 0.4}}],
                        "connections": [{"id": pin, "from": {"nodeId": node, "pin": source},
                                         "to": {"nodeId": "output", "pin": pin}}
                                        for node, source, pin in (("color", "rgb", "emissive"),
                                                                  ("opacity", "value", "opacity"))]}}
        filename = name + ".arcmat"
        (folder / filename).write_text(json.dumps(material), encoding="utf-8")
        metadata(filename, index, 3)
        mesh, surface = reference(1, 7, "Panel.glb"), reference(index, 3, filename)
        entity = guid(index + 10)
        scene["entities"].append({"id": entity, "parent": None, "order": index + 3, "components": {
            "Name": {"value": "Graphics " + name, "version": 1}, "Active": {"active": True, "version": 2},
            "Transform": {"position": [-1.1, 1.2, z], "rotation": [0, 0, 0, 1], "scale": [1.1, 1.1, 1], "version": 1},
            "MeshRenderer": {"visible": True, "castsShadows": False, "receivesShadows": False, "version": 5}},
            "assetBinding": {"version": 2, "kind": "imported", "source": mesh, "subresource": "", "material": surface}})
        scene["dependencies"].extend({**ref, "ownerEntity": entity,
                                      "ownerComponent": "a7c00000000000010000000000000008",
                                      "ownerField": f"{field:016x}", "required": True}
                                     for field, ref in ((1, mesh), (2, surface)))
    supplement.write_text(json.dumps(scene), encoding="utf-8")
