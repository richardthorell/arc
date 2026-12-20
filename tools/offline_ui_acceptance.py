"""Pixel and batch checks for the project-owned runtime UI fixture."""
import json
from pathlib import Path

from verify_relocated_package import SmokeFailure


def verify_ui_captures(directory: Path) -> dict:
    anchors = []
    for frame in range(1, 16):
        magic, dimensions, depth, pixels = (directory / f"frame-{frame}.ppm").read_bytes().split(b"\n", 3)
        width, height = map(int, dimensions.split())
        if magic != b"P6" or depth != b"255" or len(pixels) != width * height * 3:
            raise SmokeFailure("UI capture has an invalid pixel layout")

        def rgb(x, y):
            return tuple(pixels[(y * width + x) * 3:(y * width + x) * 3 + 3])

        def expect(x, y, expected):
            if any(abs(a - b) > 3 for a, b in zip(rgb(x, y), expected)):
                raise SmokeFailure(f"UI frame {frame} pixel ({x},{y}) is {rgb(x,y)}, expected {expected}")

        # Panel, clipping boundary, painter order, and atlas icon quadrants.
        for x, y, value in ((20, 20, (0, 0, 0)), (40, 70, (0, 255, 255)),
                            (127, 70, (0, 255, 255)), (128, 70, (0, 0, 255)),
                            (220, 70, (0, 0, 255)), (250, 70, (255, 0, 0)),
                            (270, 85, (0, 255, 0)), (250, 26, (255, 0, 0)),
                            (278, 26, (255, 255, 0)), (250, 54, (0, 255, 0)),
                            (278, 54, (0, 0, 255))):
            expect(x, y, value)

        def white_count(x, y, w, h):
            return sum(min(rgb(px, py)) > 160 for py in range(y, y + h) for px in range(x, x + w))

        small = white_count(32, 108, 18, 9)
        large = white_count(32, 140, 36, 18)
        if small < 35 or not 2.8 * small < large < 4.8 * small:
            raise SmokeFailure(f"UI glyphs or scale are wrong: {small} and {large} white pixels")
        for row in range(8):
            for col in range(8):
                if white_count(350 + col * 40, 16 + row * 16, 18, 9) != small:
                    raise SmokeFailure("Repeated UI labels differ from the reference text")
        magenta = [(i % width, i // width) for i in range(width * height)
                   if pixels[i * 3] > 250 and pixels[i * 3 + 1] < 4 and pixels[i * 3 + 2] > 250]
        if len(magenta) < 400:
            raise SmokeFailure("World-anchored label is absent")
        anchors.append((min(x for x, _ in magenta), min(y for _, y in magenta)))
        profile = json.loads((directory / f"ui-{frame}.json").read_text(encoding="utf-8"))
        if profile["drawCalls"] != 5 or profile["residentImages"] != 3 or profile["vertices"] < 1200:
            raise SmokeFailure(f"UI batching/residency changed in frame {frame}: {profile}")
    movement_squared = sum((a - b) ** 2 for a, b in zip(anchors[0], anchors[1]))
    if movement_squared < 400 or anchors[2:14] != [anchors[0]] * 12:
        raise SmokeFailure("World label did not follow movement and scene restarts")
    if anchors[14] == anchors[0]:
        raise SmokeFailure("World label did not respond to viewport resize")
    result = {"textIconsQuadsVerified": True, "clipOrderScaleVerified": True,
              "worldAnchorsVerified": True, "repeatedLabels": 64, "drawCalls": 5,
              "residentImages": 3, "framesVerified": 15}
    (directory / "ui-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
