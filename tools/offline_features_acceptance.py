"""GPU object coverage and device callback evidence for ANIM-1 and FX-1."""
from array import array
import json
from pathlib import Path
import re

from verify_relocated_package import SmokeFailure


FEATURE_SCRIPT = """focus 1
key_down 80
key_up 80
wait 20
key_down 80
key_up 80
wait 20
key_down 80
key_up 80
wait 20
wait 60
key_down 80
key_up 80
wait 20
wait 75
restart
key_down 80
key_up 80
wait 20
wait 160
finish
"""

MOVING_FEATURE_PREFIXES = ("Offline animated actor ", "Offline hand attachment", "Offline particle ")


def verify_motion(name: str, before: dict[str, set[int]], after: dict[str, set[int]],
                  before_rgb: bytes, after_rgb: bytes, minimum: int) -> dict:
    """Prove visible motion outside other moving features' old or new coverage."""
    if len(before_rgb) != len(after_rgb) or len(before_rgb) % 3:
        raise SmokeFailure("Feature motion captures have incompatible RGB extents")
    changed = before[name] ^ after[name]
    occluders = set()
    for coverage in (before, after):
        for other, pixels in coverage.items():
            if other != name and other.startswith(MOVING_FEATURE_PREFIXES):
                occluders.update(pixels)
    unoccluded = changed - occluders
    rgb_changes = sum(
        max(abs(before_rgb[pixel * 3 + channel] - after_rgb[pixel * 3 + channel]) for channel in range(3)) >= 8
        for pixel in unoccluded)
    counts = {"silhouetteChangedPixels": len(changed), "occludedChangedPixels": len(changed & occluders),
              "unoccludedChangedPixels": len(unoccluded), "rgbChangedPixels": rgb_changes,
              "minimumChangedPixels": minimum, "minimumRgbChannelDelta": 8}
    if len(unoccluded) < minimum or rgb_changes < minimum:
        raise SmokeFailure(f"{name} lacks unoccluded output-color motion: {counts}")
    return counts


def verify_runtime_evidence(stdout: str) -> dict:
    for marker in ("ARC offline particle burst 3 accepted=0 live=32",
                   "ARC offline audio decoded spatial output verified"):
        if marker not in stdout:
            raise SmokeFailure(f"Feature runtime evidence missing: {marker}")
    audio = [tuple(map(int, match)) for match in re.findall(
        r"ARC offline audio stopped events=(\d+) device=(\d+) deviceSamples=(\d+) samples=(\d+) clean=(\d+)", stdout)]
    active = [value for value in audio if value[0]]
    if len(active) != 2 or active[0][0] != 4 or active[1][0] != 1:
        raise SmokeFailure(f"Project audio events or scene cleanup incomplete: {active}")
    if any(not device or samples == 0 or not clean for _, device, samples, _, clean in active):
        raise SmokeFailure("No real non-silent device callback evidence; offline mixing alone does not pass FX-1")
    lifecycle = {
        "installedWorlds": stdout.count("ARC offline particles installed"),
        "particleStops": stdout.count("ARC offline particles stopped"),
        "cleanParticleStops": stdout.count("ARC offline particles stopped live=0 pool=0 clean=1"),
        "animationStops": stdout.count("ARC offline animation stopped:"),
        "cleanAnimationStops": stdout.count("ARC offline animation stopped: instances=0 assets=0 released=1"),
        "audioStops": stdout.count("ARC offline audio stopped"),
        "parsedAudioStops": len(audio),
    }
    # Initial world, twelve built-in scene restarts, and one scripted restart.
    if any(count != 14 for count in lifecycle.values()) or any(value[-1] != 1 for value in audio):
        raise SmokeFailure(f"Expected 14 installed and cleanly stopped feature worlds: {lifecycle}")
    transitions = stdout.count("ARC offline animation transitions verified: ticks=160")
    if transitions != 2:
        raise SmokeFailure(f"Expected 2 complete animation transition checks, observed {transitions}")
    lifecycle["animationTransitionChecks"] = transitions
    return {"deviceCallbackSamples": sum(value[2] for value in active), "lifecycleEvidence": lifecycle}


def verify_feature_captures(directory: Path, stdout: str) -> dict:
    frames = {}
    images = {}
    particle_counts = {}
    for number in range(16, 24):
        magic, dimensions, depth, pixels = (directory / f"frame-{number}.ppm").read_bytes().split(b"\n", 3)
        width, height = map(int, dimensions.split())
        if magic != b"P6" or depth != b"255" or len(pixels) != width * height * 3:
            raise SmokeFailure("Invalid feature frame")
        if images and (width, height) != images[16][:2]:
            raise SmokeFailure("Feature captures changed viewport extent during motion checks")
        images[number] = (width, height, pixels)
        ids = array("I")
        ids.frombytes((directory / f"objects-{number}.bin").read_bytes())
        if len(ids) != width * height:
            raise SmokeFailure("Invalid feature object coverage")
        names = {item["id"]: item["name"] for item in json.loads((directory / f"objects-{number}.json").read_text())}
        coverage = {}
        for offset, object_id in enumerate(ids):
            name = names.get(object_id, "")
            if name.startswith("Offline "):
                coverage.setdefault(name, set()).add(offset)
        for name in ("Offline animated actor 0", "Offline animated actor 1", "Offline hand attachment"):
            if len(coverage.get(name, ())) < (4 if "attachment" in name else 32):
                raise SmokeFailure(f"{name} has no visible GPU geometry in frame {number}")
        particle_counts[number] = sum(len(points) for name, points in coverage.items() if name.startswith("Offline particle "))
        frames[number] = coverage
    motion = {}
    for actor, before, after in ((0, 16, 17), (1, 16, 18)):
        name = f"Offline animated actor {actor}"
        motion[name] = {"before": before, "after": after, **verify_motion(
            name, frames[before], frames[after], images[before][2], images[after][2], 20)}
    attachment = "Offline hand attachment"
    motion[attachment] = {"before": 16, "after": 17, **verify_motion(
        attachment, frames[16], frames[17], images[16][2], images[17][2], 4)}
    for number in (16, 17, 18, 20, 22):
        if particle_counts[number] < 8:
            raise SmokeFailure(f"Burst has no visible particles in frame {number}")
    for number in (19, 21, 23):
        if particle_counts[number] != 0:
            raise SmokeFailure(f"Expired particles remain visible in frame {number}")
    runtime_evidence = verify_runtime_evidence(stdout)
    result = {"skinnedInstances": 2, "clips": 3, "visibleDeformationVerified": True,
              "attachmentPixelsVerified": True, "boundedBurstAndExpiryVerified": True,
              "motionEvidence": motion,
              "particlePixels": particle_counts, **runtime_evidence,
              "spatialDecodedMixVerified": True, "sceneCleanupVerified": True, "captureCount": 8}
    (directory / "features-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
