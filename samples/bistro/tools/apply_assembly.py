"""Explicitly apply reviewed assembly transforms and node overrides to the scene.

Normal reimport preserves authored overrides. Run this separately when accepting
changes to Authoring/Assembly.json; unrelated scene and material edits survive.
"""
import argparse
import json
from pathlib import Path
import subprocess

from prepare import PROJECT, identity, write_json


def apply(inspector: Path) -> None:
    recipe = json.loads((PROJECT / "Authoring/Assembly.json").read_text())
    target = PROJECT / recipe["scene"]
    scene = json.loads(target.read_text())
    entities = {e["id"]: e for e in scene["entities"]}
    for source in recipe["sources"]:
        root = entities[identity(source["id"])]["components"]["Transform"]
        for field in ["position", "rotation", "scale"]:
            root[field] = source[field]
        for node, override in source["nodeOverrides"].items():
            components = entities[identity(source["id"] + "/" + node)]["components"]
            for name, fields in override.get("components", {}).items():
                if name not in components:
                    raise ValueError(f"Cannot patch absent component {name} on {node}")
                components[name].update(fields)
    temporary = PROJECT / "Saved/Import/assembly-overrides.json"
    write_json(temporary, scene)
    subprocess.run([str(inspector), "--seal", str(temporary), str(target)], check=True)
    print("Applied reviewed assembly transforms/overrides; original sources and unrelated authored data retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspector", required=True, type=Path)
    apply(parser.parse_args().inspector.resolve(strict=True))
