"""Capture authored Bistro bookmarks through the authenticated ARC Editor Gateway.

Run with Bistro open. This moves only the editor camera and changes viewport
display options; it does not edit or save the scene or update golden references.
Capture runs are diagnostic runs, never performance measurements.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import urllib.parse
import urllib.request
import urllib.error

PROJECT = Path(__file__).resolve().parents[1]


class Gateway:
    def __init__(self, discovery: Path):
        # Read on every launch; a previous editor's token must never be reused.
        self.session = json.loads(discovery.read_text(encoding="utf-8"))
        self.endpoint = self.session["endpoint"]
        origin = urllib.parse.urlsplit(self.endpoint)
        if origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Expected a local editor gateway")
        self.headers = {"Authorization": "Bearer " + self.session["token"],
                        "X-Arc-Client-Id": "bistro-capture", "X-Arc-Client-Name": "Bistro capture",
                        "Content-Type": "application/json"}
        self.origin = (origin.scheme, origin.netloc)
        self.call("gateway.status")
        # Discover the current protocol instead of assuming another editor's API.
        self.schema = self.read(self.session["openApiEndpoint"])

    def read(self, url: str) -> bytes:
        target = urllib.parse.urlsplit(url)
        if (target.scheme, target.netloc) != self.origin:
            raise ValueError("Refusing to send gateway credentials to another origin")
        with urllib.request.urlopen(urllib.request.Request(url, headers=self.headers), timeout=60) as response:
            return response.read()

    def call(self, method: str, params=None) -> dict:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode()
        request = urllib.request.Request(self.session["rpcEndpoint"], data=body, headers=self.headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    value = json.load(response)
                break
            except urllib.error.HTTPError as error:
                if error.code != 429 or attempt == 3:
                    raise
                retry = error.headers.get("Retry-After", "5")
                time.sleep(max(1.0, float(retry) if retry.isdigit() else 5.0))
        if "error" in value:
            raise RuntimeError(value["error"].get("message", "Gateway operation failed"))
        return value["result"]


def capture(args) -> None:
    gateway = Gateway(args.discovery)
    scene = gateway.call("scene.overview")
    document = json.loads((PROJECT / "Authoring/Bookmarks.json").read_text())
    bookmarks = [b for b in document["bookmarks"] if not args.bookmark or b["id"] == args.bookmark]
    if not bookmarks:
        raise ValueError("Unknown bookmark")
    # Fail instead of overwriting previous captures or accidentally blessing them.
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "scene.json").write_text(json.dumps(scene, indent=2), encoding="utf-8")
    (args.output / "gateway-openapi.json").write_bytes(gateway.schema)
    render_options = {"visualization": "standard", "grid": False, "selectionOutline": False,
                      "hoverOutline": False, "selectionBounds": False, "componentGizmos": False,
                      "shadows": not args.no_shadows}
    gateway.call("viewport.setRenderOptions", {**render_options, "waitFrames": 0})
    for bookmark in bookmarks:
        state = gateway.call("viewport.move", {
            "action": "place", "position": bookmark["position"], "target": bookmark["target"], "waitFrames": 0})
        settle_frames = args.settle_frames if args.settle_frames is not None else document["settleFrames"]
        target_frame = int(state["frameIndex"]) + settle_frames
        deadline = time.monotonic() + args.settle_timeout
        # Keep the gateway's individual operations bounded even during expensive
        # first-frame pipeline preparation. Never accept a partially settled view.
        while int(state["frameIndex"]) < target_frame:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{bookmark['id']} did not settle {settle_frames} frames")
            time.sleep(1.0)
            state = gateway.call("viewport.state")
        result = gateway.call("viewport.debug", {
            "renderOptions": render_options,
            "capture": {"color": True, **{channel: not args.color_only for channel in
                        ["depth", "normals", "objectId", "sceneColor", "baseColor", "materialProperties",
                         "motionVectors", "temporalConfidence"]},
                        "maxWidth": args.width, "maxHeight": args.height},
            "waitFrames": 1})
        folder = args.output / bookmark["id"]
        folder.mkdir()
        for index, channel in enumerate(result.get("capture", {}).get("images", [])):
            name = str(channel.get("channel", index))
            if not name.replace("_", "").replace("-", "").isalnum():
                raise ValueError("Invalid capture channel")
            for key, suffix in [("artifact", ".png"), ("rawArtifact", ".raw.gz")]:
                artifact = channel.get(key, {})
                if artifact.get("url"):
                    destination = folder / (name + suffix)
                    destination.write_bytes(gateway.read(artifact["url"]))
                    channel[key] = {k: v for k, v in artifact.items() if k != "url"}
                    channel[key]["localPath"] = destination.name
        (folder / "capture.json").write_text(json.dumps({"bookmark": bookmark,
            "settleFrames": settle_frames, "colorOnly": args.color_only, **result}, indent=2), encoding="utf-8")
        print(f"Captured {bookmark['id']}: {result.get('anomalies', [])}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery", type=Path, default=Path(os.environ.get("APPDATA", "")) / "arc-editor/ai-gateway/active.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bookmark")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--settle-frames", type=int)
    parser.add_argument("--settle-timeout", type=float, default=600)
    parser.add_argument("--color-only", action="store_true", help="Color-only diagnosis; not full acceptance")
    parser.add_argument("--no-shadows", action="store_true", help="Disable shadows for fault isolation")
    capture(parser.parse_args())
