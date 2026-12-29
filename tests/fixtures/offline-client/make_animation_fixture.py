"""Generate the test-owned two-joint GLB and its three imported animation clips."""
from __future__ import annotations

import json
from pathlib import Path
import math
import struct

RIG_GUID = "ce120000-0000-4000-8000-000000000001"


def prepare_animation_fixture(project: Path, visual: Path) -> None:
    folder = project / "Content" / "OfflineAnimation"
    folder.mkdir(parents=True, exist_ok=True)
    binary = bytearray()
    views = []
    accessors = []

    def accessor(values, components, kind="f", semantic=None):
        binary.extend(b"\0" * (-len(binary) % 4))
        offset = len(binary)
        for value in values:
            binary.extend(struct.pack("<" + kind * components, *value))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(binary) - offset})
        description = {"bufferView": len(views) - 1, "componentType": {"f": 5126, "H": 5123}[kind],
                       "count": len(values), "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[components]}
        if semantic == "position":
            description.update(min=[min(v[i] for v in values) for i in range(3)],
                               max=[max(v[i] for v in values) for i in range(3)])
        accessors.append(description)
        return len(accessors) - 1

    # Two stacked narrow boxes. The upper section bends around a hand joint at y=1.
    vertices, normals, indices, joints = [], [], [], []
    faces = [((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
             ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
             ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)]),
             ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
             ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]),
             ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)])]
    for part in range(2):
        for normal, corners in faces:
            base = len(vertices)
            for x, y, z in corners:
                vertices.append((x * .22, y * .5 + .5 + part, z * .22))
                normals.append(normal)
                # Deliberately reverse glTF skin order (child,root) to test remapping.
                joints.append((1 - part, 0, 0, 0))
            indices.extend((base + i,) for i in (0, 1, 2, 0, 2, 3))
    positions = accessor(vertices, 3, semantic="position")
    normal_accessor = accessor(normals, 3)
    joint_accessor = accessor(joints, 4, "H")
    weight_accessor = accessor([(1, 0, 0, 0)] * len(vertices), 4)
    index_accessor = accessor(indices, 1, "H")
    identity = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    inverse_hand = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1)
    bind_accessor = accessor([inverse_hand, identity], 16)
    times = accessor([(0,), (.5,), (1,)], 1)
    animations = []
    for name, angles, looping in [("idle", (0, .12, 0), True), ("move", (-.65, .65, -.65), True),
                                  ("action", (0, 1.4, 0), False)]:
        rotations = accessor([(0, 0, math.sin(angle / 2), math.cos(angle / 2)) for angle in angles], 4)
        animations.append({"name": name, "samplers": [{"input": times, "output": rotations, "interpolation": "LINEAR"}],
                           "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}],
                           "extras": {"arcLooping": looping, "arcEvents": [{"time": .5, "name": name + "-contact"}]}})
    document = {"asset": {"version": "2.0", "generator": "ARC ANIM-1 deterministic fixture"},
                "scene": 0, "scenes": [{"nodes": [0, 1]}],
                "nodes": [{"mesh": 0, "skin": 0}, {"name": "root", "children": [2]},
                          {"name": "hand", "translation": [0, 1, 0]}],
                "skins": [{"name": "Fixture rig", "joints": [2, 1], "skeleton": 1, "inverseBindMatrices": bind_accessor}],
                "meshes": [{"name": "Fixture rig", "primitives": [{"attributes": {"POSITION": positions,
                            "NORMAL": normal_accessor, "JOINTS_0": joint_accessor, "WEIGHTS_0": weight_accessor},
                            "indices": index_accessor}]}], "animations": animations,
                "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": accessors}
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    glb = struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(binary))
    glb += struct.pack("<I4s", len(encoded), b"JSON") + encoded
    glb += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    (folder / "Rig.glb").write_bytes(glb)
    (folder / "Rig.glb.arcmeta").write_text(json.dumps({"format": "arc.asset-meta", "formatVersion": 1,
        "guid": RIG_GUID, "type": "a7ca55e7-0000-0001-0000-000000000007",
        "importer": "a7ca55e7-0000-0002-0000-000000000007", "settings": {"cookAnimation": True}, "settingsVersion": 1, "subassets": []}), encoding="utf-8")
    supplement = json.loads(visual.read_text(encoding="utf-8"))
    supplement.setdefault("dependencies", []).append({"guid": RIG_GUID, "expectedType": "a7ca55e7-0000-0001-0000-000000000007",
        "pathHint": "Content/OfflineAnimation/Rig.glb", "required": True})
    visual.write_text(json.dumps(supplement), encoding="utf-8")
