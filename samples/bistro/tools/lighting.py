"""Install initial editable lighting from Authoring/Lighting.json.

Existing authored lights and camera settings win on subsequent runs. Use the
editor to tune them; never modify the original FBX for a lighting adjustment.
"""
import argparse
import json
from pathlib import Path
import subprocess

from prepare import PROJECT, component, entity, identity, write_json


def apply(inspector: Path) -> None:
    recipe = json.loads((PROJECT / "Authoring/Lighting.json").read_text())
    path = PROJECT / "Content/Scenes/Startup.arcscene"
    scene = json.loads(path.read_text())
    entities = {e["id"]: e for e in scene["entities"]}
    environment_id = identity("daytime-environment")
    if environment_id not in entities:
        environment = entity("daytime-environment", "Bistro Daytime Environment", len(entities))
        environment["components"]["WorldEnvironment"] = {**recipe["environment"], "sunLight": identity("sun")}
        scene["entities"].append(environment)
        sun = entities[identity("sun")]
        sun["components"]["Transform"]["rotation"] = recipe["sun"]["rotation"]
        sun["components"]["DirectionalLight"].update(
            intensity=recipe["sun"]["illuminanceLux"], intensityUnit=3, useColorTemperature=True,
            temperatureKelvin=recipe["sun"]["temperatureKelvin"], sourceAngle=recipe["sun"]["sourceAngleRadians"])
        entities[identity("camera")]["components"]["Camera"]["exposure"] = recipe["exposure"]
    for light in recipe["interiorFills"]:
        key = "fill/" + light["id"]
        if identity(key) in entities:
            continue
        item = entity(key, "Interior Fill " + light["id"], len(scene["entities"]), position=light["position"])
        item["components"]["PointLight"] = component(15, 5, color=[1, 1, 1], intensity=light["lumens"],
            intensityUnit=1, enabled=True, castsShadows=True, useColorTemperature=True,
            temperatureKelvin=light["kelvin"], range=light["range"], sourceRadius=0.12, sourceLength=0)
        scene["entities"].append(item)
    intermediate = PROJECT / "Saved/Import/lighting-scene.json"
    write_json(intermediate, scene)
    subprocess.run([str(inspector), "--seal", str(intermediate), str(path)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspector", required=True, type=Path)
    apply(parser.parse_args().inspector.resolve(strict=True))
