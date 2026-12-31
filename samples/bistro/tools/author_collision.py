"""Rebuild authored Bistro collision and player data without editing original FBX.

Selections are reviewed, stable node IDs in Authoring. --initialize-selection
creates missing recipes from the imported architectural groups; subsequent runs
reuse them. Collision assets are ordinary versioned sources handled by ARC cook.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import subprocess

from prepare import PROJECT, component, entity, metadata, reference, write_json


def initialize_selection(source: dict, report: dict) -> dict:
    selected = []
    for node in report["nodes"]:
        if node["mesh"] is None:
            continue
        overrides = source.get("nodeOverrides", {}).get(node["sourceId"], {}).get("components", {})
        if overrides.get("MeshRenderer", {}).get("visible") is False:
            continue
        name = node["name"].lower()
        mesh = report["meshes"][node["mesh"]]
        matrix = node["worldMatrix"]
        corners = list(itertools.product(*zip(mesh["minimum"], mesh["maximum"])))
        lower_y = min(sum(matrix[4 + c] * p[c] for c in range(3)) + matrix[7] for p in corners)
        architecture = "paris_street" in name or "paris_building" in name
        props = any(term in name for term in ["paris_chair", "paris_table", "vespa", "trash", "bench", "planter"])
        # Ignore facade details above traversal height, foliage cards, tableware,
        # curtains and bottles. The separate entrance doors are authored open.
        if lower_y < 3 and (architecture or props) and not any(term in name for term in ["curtain", "awning", "chandelier"]):
            selected.append(node["sourceId"])
    if source["rotation"] != [0, 0, 0, 1]:
        raise ValueError("Initialize a rotated assembly's collision rootMatrix explicitly")
    scale, position = source["scale"], source["position"]
    return {"formatVersion": 1, "source": source["path"],
            "rootMatrix": [scale[0], 0, 0, position[0], 0, scale[1], 0, position[1],
                           0, 0, scale[2], position[2], 0, 0, 0, 1],
            "worldBounds": {"minimum": [-100, -4, -100], "maximum": [100, 3.5, 100]},
            "targetRatio": 0.25, "maxErrorMeters": 0.02, "nodeIds": selected}


def build(inspector: Path, initialize: bool) -> None:
    assembly = json.loads((PROJECT / "Authoring/Assembly.json").read_text())
    scene_path = PROJECT / assembly["scene"]
    scene = json.loads(scene_path.read_text())
    existing = {item["id"]: item for item in scene["entities"]}
    saved = PROJECT / "Saved/Collision"
    saved.mkdir(parents=True, exist_ok=True)
    authored = []
    dependencies = []
    for source in assembly["sources"]:
        selection = PROJECT / f"Authoring/CollisionSelection-{source['id']}.json"
        report_path = saved / f"{source['id']}.json"
        source_path = PROJECT / source["path"]
        if not selection.exists():
            if not initialize:
                raise ValueError(f"Missing reviewed collision selection: {selection}")
            subprocess.run([str(inspector), str(source_path), str(PROJECT), str(report_path)], check=True)
            write_json(selection, initialize_selection(source, json.loads(report_path.read_text())))
        target = PROJECT / f"Content/Collision/{source['id']}.arccollision"
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(inspector), str(source_path), str(PROJECT), str(report_path),
                        "--collision", str(selection), str(target)], check=True)
        metadata(target, 11)
        shape = reference(target, 11)
        owner = entity("collision/" + source["id"], source["id"].title() + " Collision", len(scene["entities"]) + len(authored))
        owner["components"]["StaticCollider"] = component(43, 1, shape=shape, enabled=True)
        authored.append(owner)
        dependencies.append({**shape, "ownerEntity": owner["id"],
                             "ownerComponent": "a7c0000000000001000000000000002b",
                             "ownerField": "0000000000000001", "required": True})
    settings = json.loads((PROJECT / "Config/Player.json").read_text())
    player = entity("player", "Bistro Player", len(scene["entities"]) + len(authored), position=settings["spawn"])
    player["components"]["CharacterController"] = component(44, 1, height=settings["height"], radius=settings["radius"],
        max_slope_degrees=settings["slopeLimitDegrees"], step_height=settings["stepHeight"], ground_snap_distance=0.3,
        jump_speed=settings["jumpSpeed"], enabled=True)
    authored.append(player)
    owned = {item["id"] for item in authored}
    for item in authored:
        if item["id"] in existing:
            item["order"] = existing[item["id"]]["order"]
    # Only this tool's three entities are replaced; imported/material/camera and
    # unrelated authored entities retain their current overrides.
    scene["entities"] = [item for item in scene["entities"] if item["id"] not in owned] + authored
    scene["dependencies"] = [item for item in scene.get("dependencies", []) if item.get("ownerEntity") not in owned] + dependencies
    unsealed = saved / "scene.json"
    write_json(unsealed, scene)
    subprocess.run([str(inspector), "--seal", str(unsealed), str(scene_path)], check=True)
    print("Authored collision and player; perform doorway/traversal review before acceptance.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspector", required=True, type=Path)
    parser.add_argument("--initialize-selection", action="store_true")
    args = parser.parse_args()
    build(args.inspector.resolve(), args.initialize_selection)
