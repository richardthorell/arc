"""Apply the sample's source-specific recipe using normal ARC material assets.

Only bootstrap Imported bindings are migrated. Existing family/instance files and
authored scene overrides are preserved. Source FBX and texture bytes are untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

from prepare import PROJECT, identity, metadata, reference, write_json


def parameter_id(name: str) -> str:
    value = 14695981039346656037
    for byte in name.encode("utf-8"):
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return str(value or 1)


def family_document(family: str) -> dict:
    transparent = family in {"windows", "bottles", "liquids"}
    nodes, links = [], []

    def node(key, kind, values=None, exposed=False):
        item = {"id": key, "type": kind, "position": [0, len(nodes) * 120], "values": values or {}}
        if exposed:
            item["parameter"] = {"exposed": True, "name": key.replace("-", " ").title()}
        nodes.append(item)

    def link(source, pin, target, target_pin):
        links.append({"id": f"{source}-{pin}-{target}-{target_pin}",
                      "from": {"nodeId": source, "pin": pin}, "to": {"nodeId": target, "pin": target_pin}})

    def scalar(key, value, target=None, pin=None):
        node(key, "constant", {"value": value}, True)
        if target:
            link(key, "value", target, pin or key)

    node("output", "output")
    node("uv", "texCoord")
    node("uv-scale", "vector2", {"value": [1, 1]}, True)
    node("uv-offset", "vector2", {"value": [0, 0]}, True)
    node("uv-multiply", "multiply")
    node("uv-add", "add")
    link("uv", "uv", "uv-multiply", "a")
    link("uv-scale", "value", "uv-multiply", "b")
    link("uv-multiply", "result", "uv-add", "a")
    link("uv-offset", "value", "uv-add", "b")
    for key, semantic in [("base", "base_color"), ("packed", "metallic_roughness"), ("normal", "normal")]:
        node(key, "textureSample2D", {"texture": "", "dimension": "2d", "semantic": semantic}, True)
        link("uv-add", "result", key, "uv")
    node("tint", "colorRgba", {"value": [1, 1, 1, 1]}, True)
    node("tinted", "multiply")
    link("base", "rgb", "tinted", "a")
    link("tint", "rgb", "tinted", "b")
    link("tinted", "result", "output", "baseColor")
    scalar("packed-weight", 1)
    for key, channel, fallback in [("roughness", "g", 0.5), ("metallic", "b", 0), ("occlusion", "r", 1)]:
        scalar(key, fallback)
        node(key + "-mix", "lerp")
        link(key, "value", key + "-mix", "a")
        link("packed", channel, key + "-mix", "b")
        link("packed-weight", "value", key + "-mix", "t")
        link(key + "-mix", "result", "output", key)
    # The recipe can convert an alternate normal convention without decompressing
    # or rewriting the shared DDS. Bistro's imported V-down basis uses identity.
    node("normal-scale", "vector3", {"value": [1, 1, 1]}, True)
    node("normal-bias", "vector3", {"value": [0, 0, 0]}, True)
    node("normal-multiply", "multiply")
    node("normal-add", "add")
    node("normal-map", "normalMap", {"strength": 1, "encoding": "xy"})
    link("normal", "rgb", "normal-multiply", "a")
    link("normal-scale", "value", "normal-multiply", "b")
    link("normal-multiply", "result", "normal-add", "a")
    link("normal-bias", "value", "normal-add", "b")
    link("normal-add", "result", "normal-map", "texture")
    link("normal-map", "normal", "output", "normal")
    if transparent or family == "foliage":
        scalar("opacity", 0.2 if transparent else 1)
        node("alpha", "multiply")
        link("base", "a", "alpha", "a")
        link("opacity", "value", "alpha", "b")
        link("alpha", "result", "output", "opacity")
    if transparent:
        scalar("ior", 1.5, "output", "indexOfRefraction")
        scalar("transmission", 1, "output")
    if family == "emissive":
        node("emissive", "textureSample2D", {"texture": "", "dimension": "2d", "semantic": "emissive"}, True)
        link("uv-add", "result", "emissive", "uv")
        scalar("emissive-strength", 1000)
        node("emission", "multiply")
        link("emissive", "rgb", "emission", "a")
        link("emissive-strength", "value", "emission", "b")
        link("emission", "result", "output", "emissive")
    return {"version": 4, "name": f"Bistro {family.title()}", "domain": "surface",
            "blendMode": "blend" if transparent else "masked" if family == "foliage" else "opaque",
            "shadingModel": "transmission" if transparent else "standard",
            "doubleSided": transparent or family == "foliage", "alphaCutoff": 0.5,
            "graph": {"version": 1, "nodes": nodes, "connections": links}}


def classify(material: dict, recipe: dict) -> str:
    name = material["name"]
    for group in ["liquids", "bottles", "windows"]:
        if name in recipe[group]:
            return group
    if name.endswith(recipe["foliageSuffix"]) or name in recipe["maskedMaterials"]:
        return "foliage"
    return "emissive" if material["textures"]["emissive"] else "opaque"


def apply(inspector: Path) -> None:
    recipe = json.loads((PROJECT / "Authoring/MaterialRecipe.json").read_text())
    families = {}
    for family in ["opaque", "foliage", "emissive", "windows", "bottles", "liquids"]:
        path = PROJECT / f"Content/Materials/Families/{family}.arcmat"
        if not path.exists():
            write_json(path, family_document(family))
        families[family] = reference(path, 3)
    scene_path = PROJECT / "Content/Scenes/Startup.arcscene"
    scene = json.loads(scene_path.read_text())
    assignments, used_textures = {}, {}
    for source in ["exterior", "interior"]:
        report = json.loads((PROJECT / f"Saved/Import/{source}.json").read_text())
        source_assignments = []
        for index, material in enumerate(report["materials"]):
            family = classify(material, recipe)
            name = re.sub(r"[^A-Za-z0-9_-]", "_", material["name"])
            path = PROJECT / f"Content/Materials/Instances/{source}_{index:03d}_{name}.arcmatinst"
            values = {"tint": material["baseColor"], "uv-scale": recipe["uvScale"], "uv-offset": recipe["uvOffset"],
                      "roughness": material["roughness"], "metallic": material["metallic"], "packed-weight": 0,
                      "normal-scale": [1, recipe["normalGreenSign"], 1],
                      "normal-bias": [0, (1 - recipe["normalGreenSign"]) / 2, 0]}
            textures = {"base": material["textures"]["baseColor"], "normal": material["textures"]["normal"]}
            packed = textures["base"].replace(recipe["packedMap"]["baseSuffix"], recipe["packedMap"]["packedSuffix"])
            if packed and packed != textures["base"] and (PROJECT / packed).exists():
                textures["packed"] = packed
                values["packed-weight"] = 1
            if family == "emissive":
                textures["emissive"] = material["textures"]["emissive"]
                values["emissive-strength"] = recipe["emissiveStrength"]
            if family in {"windows", "bottles", "liquids"}:
                values.update({"packed-weight": 0, "roughness": 0.08, "metallic": 0, "opacity": 0.2, "ior": 1.5})
            values.update(recipe["overrides"].get(material["name"], {}))
            for key, texture in textures.items():
                if not texture:
                    continue
                texture_path = PROJECT / texture
                if not texture_path.is_file():
                    raise ValueError(f"Missing {key} texture: {texture}")
                values[key] = reference(texture_path, 5)
                semantic = {"base": "base_color", "normal": "normal", "packed": "metallic_roughness", "emissive": "emissive"}[key]
                if texture in used_textures and used_textures[texture] != semantic:
                    raise ValueError(f"Incompatible shared texture semantics: {texture}")
                used_textures[texture] = semantic
            if not path.exists():
                write_json(path, {"version": 1, "name": material["name"], "parent": families[family],
                                  "parameterOverrides": [{"parameterId": parameter_id(key), "value": value}
                                                         for key, value in sorted(values.items())], "functionOverrides": []})
            source_assignments.append(reference(path, 14))
        for node in report["nodes"]:
            if node["mesh"] is not None:
                assignments[identity(source + "/" + node["sourceId"])] = source_assignments[node["material"]]
    for item in scene["entities"]:
        binding = item.get("assetBinding", {})
        if not binding.get("material", {}).get("pathHint", "").startswith("Content/Materials/Imported/"):
            continue
        binding["material"] = assignments[item["id"]]
    owners = {item["id"] for item in scene["entities"] if "assetBinding" in item}
    scene["dependencies"] = [d for d in scene.get("dependencies", []) if not
                             (d.get("ownerEntity") in owners and d.get("ownerField") == "0000000000000002")]
    for item in scene["entities"]:
        if "assetBinding" in item:
            scene["dependencies"].append({**item["assetBinding"]["material"], "ownerEntity": item["id"],
                "ownerComponent": "a7c00000000000010000000000000008", "ownerField": "0000000000000002", "required": True})
    for texture, semantic in used_textures.items():
        path = PROJECT / texture
        meta = metadata(path, 5)
        # Explicit existing settings win over recipe defaults on every rerun.
        defaults = {"preset": "normal_map" if semantic == "normal" else "data" if semantic == "metallic_roughness" else "color",
                    "semantic": semantic, "colorSpace": "linear" if semantic in {"normal", "metallic_roughness"} else "srgb",
                    "mipPolicy": "preserve_source", "compression": "automatic", "anisotropy": 8}
        meta["settings"] = {**defaults, **meta["settings"]}
        meta["settingsVersion"] = 8
        write_json(path.with_name(path.name + ".arcmeta"), meta)
    intermediate = PROJECT / "Saved/Import/materials-scene.json"
    write_json(intermediate, scene)
    subprocess.run([str(inspector), "--seal", str(intermediate), str(scene_path)], check=True)
    print(f"Bound {len(assignments)} sections to 6 reusable families; {len(used_textures)} referenced textures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspector", required=True, type=Path)
    apply(parser.parse_args().inspector.resolve(strict=True))
