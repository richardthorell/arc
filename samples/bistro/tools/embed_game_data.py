"""Compile small project settings and the licensed UI font into both game hosts.

Generated files belong in the build tree. Runtime relocation needs no authoring
directories; Config/Input.json remains ARC's normal semantic mapping format.
"""
import argparse
import json
import math
from pathlib import Path


def generate(project: Path, output: Path) -> None:
    player = json.loads((project / "Config/Player.json").read_text(encoding="utf-8"))
    controls = json.loads((project / "Config/Input.json").read_text(encoding="utf-8"))
    if player.get("formatVersion") != 1:
        raise ValueError("Unsupported player settings")
    names = ["height", "radius", "eyeHeight", "walkSpeed", "sprintSpeed", "acceleration", "braking", "slopeLimitDegrees",
             "stepHeight", "jumpSpeed", "mouseRadiansPerPixel", "spawnYawRadians", "recoveryHeight"]
    numbers = [player[n] for n in names] + player["spawn"]
    if len(player["spawn"]) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in numbers):
        raise ValueError("Player settings must contain finite numbers")
    if not (0 < player["radius"] * 2 <= player["height"] and 0 < player["eyeHeight"] <= player["height"]):
        raise ValueError("Invalid capsule dimensions or eye height")
    if not (0 < player["walkSpeed"] <= player["sprintSpeed"] and 0 <= player["slopeLimitDegrees"] < 90 and
            0 <= player["stepHeight"] < player["height"] and player["jumpSpeed"] >= 0 and player["mouseRadiansPerPixel"] > 0 and
            player["acceleration"] > 0 and player["braking"] > 0):
        raise ValueError("Invalid movement settings")
    output.mkdir(parents=True, exist_ok=True)
    lines = ["#pragma once", "#include <arc/math/vector.h>", "#include <cstddef>", "#include <span>",
             "#include <string_view>", "namespace Bistro::data {"]
    lines += [f"inline constexpr float {n} = {float(player[n])!r}f;" for n in names]
    lines += ["inline constexpr arc::math::vector3f spawn{" + ",".join(f"{float(v)!r}f" for v in player["spawn"]) + "};",
              "inline constexpr std::string_view controls = " + json.dumps(json.dumps(controls, separators=(",", ":"))) + ";",
              "std::span<const std::byte> font_bytes() noexcept;", "}", ""]
    (output / "BistroData.h").write_text("\n".join(lines), encoding="utf-8")
    font = (project / "Content/Fonts/NotoSans.ttf").read_bytes()
    rows = [",".join(str(v) for v in font[i:i + 32]) + "," for i in range(0, len(font), 32)]
    source = '#include "BistroData.h"\nnamespace Bistro::data {\nnamespace { const unsigned char font[]{\n' + "\n".join(rows) + '\n}; }\nstd::span<const std::byte> font_bytes() noexcept { return {reinterpret_cast<const std::byte*>(font), sizeof(font)}; }\n}\n'
    (output / "BistroFont.cpp").write_text(source, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate(args.project, args.output)
