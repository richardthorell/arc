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


def verify_feature_captures(directory: Path, stdout: str) -> dict:
    frames = {}
    particle_counts = {}
    for number in range(16, 24):
        magic, dimensions, depth, pixels = (directory / f"frame-{number}.ppm").read_bytes().split(b"\n", 3)
        width, height = map(int, dimensions.split())
        if magic != b"P6" or depth != b"255" or len(pixels) != width * height * 3:
            raise SmokeFailure("Invalid feature frame")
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
    for actor, before, after in ((0, 16, 17), (1, 16, 18)):
        name = f"Offline animated actor {actor}"
        if len(frames[before][name] ^ frames[after][name]) < 20:
            raise SmokeFailure(f"Actor {actor}'s skin palette did not visibly deform its mesh")
    attachment = "Offline hand attachment"
    if len(frames[16][attachment] ^ frames[17][attachment]) < 4:
        raise SmokeFailure("Joint attachment did not move with animation")
    for number in (16, 17, 18, 20, 22):
        if particle_counts[number] < 8:
            raise SmokeFailure(f"Burst has no visible particles in frame {number}")
    for number in (19, 21, 23):
        if particle_counts[number] != 0:
            raise SmokeFailure(f"Expired particles remain visible in frame {number}")
    for marker in ("ARC offline particle burst 3 accepted=0 live=32",
                   "ARC offline animation transitions verified: ticks=160",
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
    installs = stdout.count("ARC offline particles installed")
    if (stdout.count("ARC offline particles stopped live=0 pool=0 clean=1") != installs or
            stdout.count("ARC offline animation stopped: instances=0 assets=0 released=1") != installs or
            len(audio) != installs or any(value[-1] != 1 for value in audio)):
        raise SmokeFailure("Animation/effects resources survived a scene stop")
    result = {"skinnedInstances": 2, "clips": 3, "visibleDeformationVerified": True,
              "attachmentPixelsVerified": True, "boundedBurstAndExpiryVerified": True,
              "particlePixels": particle_counts, "deviceCallbackSamples": sum(value[2] for value in active),
              "spatialDecodedMixVerified": True, "sceneCleanupVerified": True, "captureCount": 8}
    (directory / "features-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
