"""Small, generated source assets for installed-SDK visual acceptance."""
from __future__ import annotations

import json
from pathlib import Path
import struct


MESH_GUID = "ce110000-0000-4000-8000-000000000001"
MATERIAL_GUID = "ce110000-0000-4000-8000-000000000002"
INSTANCE_GUID = "ce110000-0000-4000-8000-000000000003"
TEXTURE_GUID = "ce110000-0000-4000-8000-000000000004"
ENTITY_GUID = "ce110000-0000-4000-8000-000000000005"


def prepare_visual_fixture(project: Path) -> Path:
    """Write test-owned glTF, texture and material sources; never vendor binary art."""
    content = project / "Content"
    folder = content / "OfflineVisual"
    folder.mkdir(parents=True, exist_ok=True)

    def write_json(name: str, value: dict) -> None:
        (folder / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    def metadata(name: str, guid: str, kind: int) -> None:
        write_json(name + ".arcmeta", {
            "format": "arc.asset-meta", "formatVersion": 1, "guid": guid,
            "type": f"a7ca55e7-0000-0001-0000-{kind:012x}",
            "importer": f"a7ca55e7-0000-0002-0000-{kind:012x}",
            "settings": {}, "settingsVersion": 1, "subassets": [],
        })

    # A UV-mapped box with independent face normals exercises actual mesh import.
    vertices = []
    indices = []
    faces = [
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)]),
        ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
        ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]),
        ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
    ]
    for normal, corners in faces:
        start = len(vertices)
        for position, uv in zip(corners, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            vertices.append((*position, *normal, *uv))
        indices.extend(start + index for index in [0, 1, 2, 0, 2, 3])
    vertex_bytes = b"".join(struct.pack("<8f", *vertex) for vertex in vertices)
    payload = vertex_bytes + struct.pack("<36H", *indices)
    model = {
        "asset": {"version": "2.0", "generator": "ARC offline acceptance"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"name": "Offline Box", "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}],
        "buffers": [{"byteLength": len(payload)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(vertex_bytes), "byteStride": 32},
                        {"buffer": 0, "byteOffset": len(vertex_bytes), "byteLength": 72}],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 24, "type": "VEC3",
             "min": [-1, -1, -1], "max": [1, 1, 1]},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 24, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 24, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"},
        ],
    }
    document = json.dumps(model, separators=(",", ":")).encode("utf-8")
    document += b" " * (-len(document) % 4)
    binary = payload + b"\0" * (-len(payload) % 4)
    glb = struct.pack("<4sII", b"glTF", 2, 28 + len(document) + len(binary))
    glb += struct.pack("<I4s", len(document), b"JSON") + document
    glb += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    (folder / "Box.glb").write_bytes(glb)
    metadata("Box.glb", MESH_GUID, 7)

    # Uncompressed 8x8 RGB BMP: large asymmetric colored squares survive mip filtering.
    pixels = b"".join(bytes((32, 48, 240) if (x < 4) == (y < 4) else (240, 220, 32))
                      for y in range(8) for x in range(8))
    header = struct.pack("<2sIHHI", b"BM", 54 + len(pixels), 0, 0, 54)
    header += struct.pack("<IiiHHIIiiII", 40, 8, 8, 1, 24, 0, len(pixels), 0, 0, 0, 0)
    (folder / "Checker.bmp").write_bytes(header + pixels)
    metadata("Checker.bmp", TEXTURE_GUID, 5)

    def node(identity: str, kind: str, values: dict, exposed: bool = False) -> dict:
        return {"id": identity, "type": kind, "position": [0, 0], "values": values,
                **({"parameter": {"exposed": True, "name": identity}} if exposed else {})}

    def connection(source: str, pin: str, target: str, target_pin: str) -> dict:
        return {"id": f"{source}-{pin}-{target}-{target_pin}", "from": {"nodeId": source, "pin": pin},
                "to": {"nodeId": target, "pin": target_pin}}

    write_json("Textured.arcmat", {
        "version": 4, "name": "Offline Textured", "domain": "surface", "blendMode": "opaque",
        "shadingModel": "standard", "doubleSided": False,
        "graph": {"version": 1, "nodes": [
            node("output", "output", {}),
            node("tint", "colorRgba", {"value": [1, 1, 1, 1]}, True),
            node("texture", "textureSample2D", {"texture": "OfflineVisual/Checker.bmp", "dimension": "2d"}),
            node("multiply", "multiply", {}),
        ], "connections": [connection("texture", "rgb", "multiply", "a"),
                            connection("tint", "rgb", "multiply", "b"),
                            connection("multiply", "result", "output", "baseColor")]},
    })
    metadata("Textured.arcmat", MATERIAL_GUID, 3)
    # Stable parameter ID emitted by ARC for the graph node named "tint".
    write_json("Tinted.arcmatinst", {
        "version": 1, "name": "Offline Tinted", "parent": {
            "guid": MATERIAL_GUID, "pathHint": "OfflineVisual/Textured.arcmat"},
        "parameterOverrides": [{"parameterId": "2182421657251318348", "value": [0.3, 1, 0.6, 1]}],
        "functionOverrides": [],
    })
    metadata("Tinted.arcmatinst", INSTANCE_GUID, 14)

    def reference(guid: str, kind: int, name: str) -> dict:
        return {"guid": guid, "expectedType": f"a7ca55e7-0000-0001-0000-{kind:012x}",
                "pathHint": "Content/OfflineVisual/" + name}

    mesh = reference(MESH_GUID, 7, "Box.glb")
    material = reference(INSTANCE_GUID, 14, "Tinted.arcmatinst")
    # The SDK author utility merges this unsealed input through public persistence,
    # then writes integrity metadata for the final scene.
    supplement = project / "offline-visual-input.arcscene"
    supplement.write_text(json.dumps({
        "format": "arc.scene", "formatVersion": 3,
        "scene": {"id": "ce110000-0000-4000-8000-000000000006", "name": "Visual Input"},
        "entities": [{"id": ENTITY_GUID, "parent": None, "order": 3, "components": {
            "Name": {"value": "Imported Textured Box", "version": 1}, "Active": {"active": True, "version": 2},
            "Transform": {"position": [0, 1.25, 0], "rotation": [0, 0, 0, 1], "scale": [0.75, 0.75, 0.75], "version": 1},
            "MeshRenderer": {"visible": True, "castsShadows": True, "receivesShadows": True, "version": 5},
        }, "assetBinding": {"version": 2, "kind": "imported", "source": mesh, "subresource": "", "material": material}}],
        "dependencies": [{**ref, "ownerEntity": ENTITY_GUID, "ownerComponent": "a7c00000000000010000000000000008",
                          "ownerField": f"{field:016x}", "required": True}
                         for field, ref in [(1, mesh), (2, material)]],
    }), encoding="utf-8")
    return supplement
