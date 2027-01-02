"""Validate and embed authored bookmarks/route without runtime source-file access."""
import argparse
import json
import math
from pathlib import Path
import re


def generate(project: Path, output: Path) -> None:
    bookmarks = json.loads((project / "Authoring/Bookmarks.json").read_text(encoding="utf-8"))
    route = json.loads((project / "Authoring/BenchmarkRoute.json").read_text(encoding="utf-8"))
    walkthrough = json.loads((project / "Authoring/Walkthrough.json").read_text(encoding="utf-8"))
    if bookmarks["formatVersion"] != 1 or route["formatVersion"] != 1 or walkthrough["formatVersion"] != 1:
        raise ValueError("Unsupported bookmark/route version")
    views, keys = bookmarks["bookmarks"], route["keyframes"]
    if not 1 <= len(views) <= 128 or not 2 <= len(keys) <= 1024:
        raise ValueError("Invalid number of views or route keyframes")
    names = [v["id"] for v in views]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", n) or n in ("route", "walk-route") for n in names):
        raise ValueError("Invalid or duplicate bookmark identifier")
    waypoints = walkthrough["waypoints"]
    if not 2 <= len(waypoints) <= 1024 or any(len(p) != 3 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in p) for p in waypoints):
        raise ValueError("Walkthrough needs bounded finite waypoints")
    for view in [*views, *keys]:
        for name in ["position", "target"]:
            values = view[name]
            if len(values) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                raise ValueError("Camera vectors must contain three finite numbers")
        if sum((a-b)**2 for a, b in zip(view["position"], view["target"])) < 1e-6:
            raise ValueError("Camera needs a nonzero viewing direction")
    times = [k["seconds"] for k in keys]
    if (any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in times) or
            times[0] != 0 or times[-1] > 86400 or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("Route times must increase strictly from zero")
    def vector(values):
        return "{" + ",".join(f"{float(v)!r}f" for v in values) + "}"
    lines = ["#pragma once", "#include <arc/math/vector.h>", "#include <string_view>",
        "namespace Bistro::data {", "struct benchmark_view { std::string_view id; arc::math::vector3f position, target; };",
        "struct benchmark_key { double seconds; arc::math::vector3f position, target; };",
        "inline const benchmark_view benchmark_views[]{"]
    lines += ["{" + json.dumps(v["id"]) + "," + vector(v["position"]) + "," + vector(v["target"]) + "}," for v in views]
    lines += ["};", "inline const benchmark_key benchmark_route[]{"]
    lines += ["{" + repr(float(k["seconds"])) + "," + vector(k["position"]) + "," + vector(k["target"]) + "}," for k in keys]
    lines += ["};", "inline const arc::math::vector3f walkthrough_route[]{"]
    lines += [vector(p) + "," for p in waypoints]
    lines += ["};", "}", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.project, args.output)
