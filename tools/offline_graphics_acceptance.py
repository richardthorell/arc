"""Repeatable packaged Vulkan references; no approved golden images are implied."""
import csv
import json
import math
import statistics
import struct
from pathlib import Path

from verify_relocated_package import SmokeFailure


def stage(name, frames=48, position=(4, 6, 8), *, automatic=0, compensation=0,
          aa=0, shadows=1, transparent=3, light=1, capture=1):
    return (name, frames, *position, 0, 1, 0, automatic, 10, compensation,
            aa, shadows, transparent, light, capture)


STAGES = [
    stage("baseline"), stage("repeat"), stage("no-shadow", shadows=0),
    stage("dim-light", light=.1), stage("bright-exposure", compensation=1),
    stage("dark-exposure", compensation=-1), stage("no-transparent", transparent=0),
    stage("red", transparent=1), stage("blue", transparent=2), stage("both"),
    stage("fxaa", aa=1), stage("taa", 96, aa=2),
    stage("move-left", 96, (-4, 6, 8), aa=2),
    stage("move-back", 96, (-4, 6, -8), aa=2),
    stage("move-right", 96, (4, 6, -8), aa=2), stage("return", 96, aa=2),
    stage("auto-dim", 240, automatic=1, light=.1),
    stage("auto-dim-settle", 120, automatic=1, light=.1),
    stage("auto-bright", 240, automatic=1), stage("auto-bright-settle", 120, automatic=1),
    stage("manual-return"), stage("pacing-warm", 64, aa=2, capture=0),
    stage("pacing-left", 180, (-4, 6, 8), aa=2, capture=0),
    stage("pacing-right", 180, aa=2, capture=0), stage("pacing-still", 180, aa=2, capture=0),
]
GRAPHICS_SCRIPT = "\n".join(" ".join(map(str, values)) for values in STAGES) + "\nfinish\n"


def require(condition, message):
    if not condition:
        raise SmokeFailure(message)


class Capture:
    def __init__(self, directory, name):
        self.name = name
        self.metadata = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        magic, dimensions, maximum, self.rgb = (directory / f"{name}.ppm").read_bytes().split(b"\n", 3)
        self.width, self.height = map(int, dimensions.split())
        require(magic == b"P6" and maximum == b"255" and self.width > 0 and self.height > 0
                and len(self.rgb) == self.width * self.height * 3, f"{name}: invalid PPM layout")
        require((self.metadata["width"], self.metadata["height"], self.metadata["renderWidth"],
                 self.metadata["renderHeight"]) == (self.width, self.height) * 2,
                f"{name}: reference render/output extents differ")
        hdr_format = self.metadata.get("hdrFormat", "rgba16f")
        require(hdr_format in ("rgba16f", "rgba32f"), f"{name}: unsupported HDR format")
        self.hdr_layout = "<4f" if hdr_format == "rgba32f" else "<4e"
        self.hdr_stride = struct.calcsize(self.hdr_layout)
        self.hdr = (directory / f"{name}.{hdr_format}").read_bytes()
        self.ids = (directory / f"{name}.r32u").read_bytes()
        require(len(self.hdr) == self.width * self.height * self.hdr_stride and len(self.ids) == self.width * self.height * 4,
                f"{name}: truncated HDR or ObjectID image")
        require(all(math.isfinite(value) for pixel in struct.iter_unpack(self.hdr_layout, self.hdr) for value in pixel),
                f"{name}: non-finite HDR pixel")
        self.samples = [y * self.width + x for y in range(2, self.height, 4) for x in range(2, self.width, 4)]
        require(any(max(self.color(i)) > 16 for i in self.samples), f"{name}: black output")

    def color(self, pixel):
        return self.rgb[pixel * 3:pixel * 3 + 3]

    def linear(self, pixel):
        return struct.unpack_from(self.hdr_layout, self.hdr, pixel * self.hdr_stride)[:3]

    def named_pixels(self, name):
        ids = {obj["id"] for obj in self.metadata["objects"] if obj["name"] == name}
        return [i for i in self.samples if struct.unpack_from("<I", self.ids, i * 4)[0] in ids]


def difference(first, second, pixels=None):
    require((first.width, first.height) == (second.width, second.height), "Reference dimensions changed")
    return statistics.mean(abs(a - b) for i in (pixels if pixels is not None else first.samples)
                           for a, b in zip(first.color(i), second.color(i)))


def luminance(capture, pixels, linear=False):
    return statistics.mean(sum(a * b for a, b in zip(
        capture.linear(i) if linear else capture.color(i), (.2126, .7152, .0722))) for i in pixels)


def verify_timings(directory):
    with (directory / "timings.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    expected = {values[0]: values[1] for values in STAGES}
    for name, count in expected.items():
        selected = [row for row in rows if row["stage"] == name]
        require([int(row["frame"]) for row in selected] == list(range(1, count + 1)),
                f"{name}: missing or duplicated timing frames")
    samples = [row for row in rows if row["capture"] == "0" and row["stage"] != "pacing-warm"
               and int(row["frame"]) > 32]
    require(len(samples) >= 400, "Insufficient capture-free pacing samples")
    result = {"samples": len(samples), "warmupFramesPerStage": 32,
              "scope": "CPU wall/present time includes the packaged smoke driver; no GPU budget asserted"}
    for field in ("wall_ms", "present_ms", "gpu_pass_ms"):
        values = sorted(float(row[field]) for row in samples)
        require(all(math.isfinite(value) and value >= 0 for value in values), f"Invalid {field} samples")
        if field != "gpu_pass_ms":
            require(min(values) > 0, f"Missing {field} measurement")
        result[field] = {"median": statistics.median(values), "p95": values[math.ceil(len(values) * .95) - 1],
                         "maximum": max(values), "available": max(values) > 0}
    return result


def verify_graphics_captures(directory: Path, repeated: Path) -> dict:
    captures = {}
    for values in STAGES:
        name, _, x, y, z = values[:5]
        if not values[-1]:
            continue
        capture = Capture(directory, name)
        require(capture.metadata["aa"] == values[11] + 1, f"{name}: requested AA path was not used")
        if values[11] == 2:
            require(capture.metadata["historyValid"], f"{name}: TAA history never became valid")
        require(all(abs(a - b) < .001 for a, b in zip(capture.metadata["camera"], (x, y, z))),
                f"{name}: camera did not reach the requested pose")
        require(len(capture.named_pixels("Imported Textured Box")) > 8, f"{name}: imported box is not visible")
        captures[name] = capture
        other = Capture(repeated, name)
        require(other.metadata["aa"] == capture.metadata["aa"] and
                other.metadata["camera"] == capture.metadata["camera"],
                f"{name}: repeated run used different camera/AA settings")
    for folder in (directory, repeated):
        require(json.loads((folder / "result.json").read_text())["graphicsStages"] == len(STAGES),
                "Graphics script did not finish")
    baseline = captures["baseline"]
    floor = baseline.named_pixels("Floor")
    require(len(floor) > 100, "Reference floor is not visible")
    shadow_delta = difference(baseline, captures["no-shadow"], floor)
    require(shadow_delta > .01, "Disabling shadows did not change floor pixels")
    lit = luminance(baseline, floor, True)
    dim = luminance(captures["dim-light"], floor, True)
    require(0 < dim < lit * .95, "Directional light reduction did not dim the floor")
    normal = luminance(baseline, floor)
    bright = luminance(captures["bright-exposure"], floor)
    dark = luminance(captures["dark-exposure"], floor)
    require(dark < normal - 1 and bright > normal + 1, "Manual exposure compensation has no expected effect")
    # Unlit, alpha=.4 panes: near blue over far red. Compare scene-linear HDR
    # to the blend equation, excluding pixels unaffected by either pane.
    none, red, blue, both = (captures[name] for name in ("no-transparent", "red", "blue", "both"))
    errors = []
    unlit_errors = []
    for i in baseline.samples:
        n, r, b, combined = (capture.linear(i) for capture in (none, red, blue, both))
        if max(abs(a - c) for a, c in zip(r, n)) > 10 and max(abs(a - c) for a, c in zip(b, n)) > 10:
            predicted = tuple(.6 * a + c - .6 * d for a, c, d in zip(r, b, n))
            errors.append(max(abs(a - b) for a, b in zip(combined, predicted)) / max(1, max(map(abs, predicted))))
            for observed, emission in ((r, (2000, 80, 20)), (b, (20, 80, 2000))):
                # The graph's unconnected base color defaults to linear 0.8.
                expected = tuple(.6 * background + .4 * (radiance + .8)
                                 for background, radiance in zip(n, emission))
                unlit_errors.append(max(abs(a - b) for a, b in zip(observed, expected)) / max(1, max(expected)))
    require(len(errors) > 30, "Transparent panes have insufficient overlapping visible pixels")
    require(statistics.median(errors) < .03, "Transparent panes do not obey ordered alpha blending")
    require(statistics.median(unlit_errors) < .03, "Unlit panes received lighting or lost authored emission/opacity")
    repeat = {name: difference(captures[name], Capture(repeated, name)) for name in ("baseline", "manual-return")}
    require(max(repeat.values()) < 1, f"Fresh-process references differ by more than 1 RGB code value: {repeat}")
    adaptation = {name: difference(captures[name], captures[name + "-settle"])
                  for name in ("auto-dim", "auto-bright")}
    require(max(adaptation.values()) < 3, f"Automatic exposure did not settle: {adaptation}")
    taa_return = difference(captures["taa"], captures["return"])
    require(taa_return < 2, f"TAA did not recover its reference view after camera motion: {taa_return}")
    fxaa_delta = difference(baseline, captures["fxaa"])
    require(.001 < fxaa_delta < 2, f"FXAA did not produce a bounded change to the reference: {fxaa_delta}")
    result = {"status": "passed", "capturesPerRun": len(captures), "referenceRuns": 2, "comparisonSampleStride": 4,
              "device": json.loads((directory / "device.json").read_text(encoding="utf-8")),
              "floorShadowMeanRgbDifference": shadow_delta, "floorLinearLuminance": {"lit": lit, "dim": dim},
              "manualExposureLuminance": {"dark": dark, "normal": normal, "bright": bright},
              "transparencyOverlapSamples": len(errors), "transparencyMedianRelativeError": statistics.median(errors),
              "unlitMedianRelativeError": statistics.median(unlit_errors), "fxaaMeanRgbDifference": fxaa_delta,
              "freshProcessMeanRgbDifference": repeat, "autoExposureSettlingMeanRgbDifference": adaptation,
              "taaReturnMeanRgbDifference": taa_return,
              "pacing": verify_timings(directory), "repeatPacing": verify_timings(repeated)}
    (directory / "graphics-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("repeated", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify_graphics_captures(args.captures, args.repeated), indent=2))
    except (OSError, ValueError, KeyError, SmokeFailure) as error:
        parser.exit(1, f"Graphics acceptance failed: {error}\n")
