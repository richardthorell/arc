"""Verify or restore the pinned, original Bistro source set (normally retrieved by LFS)."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Source manifest path escapes sample: {relative}")
    return path


def verify(root, manifest):
    failures = []
    for item in manifest["files"]:
        path = target(root, item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            failures.append(item["path"])
    return failures


def acquire(root, manifest, archive):
    source = manifest["source"]
    with tempfile.TemporaryDirectory(prefix="arc-bistro-") as temporary:
        if archive is None:
            archive = Path(temporary) / source["archive"]
            print(f"Downloading {source['name']} {source['version']} ({source['bytes']:,} bytes)", flush=True)
            with urllib.request.urlopen(source["download"], timeout=120) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, 1024 * 1024)
        if archive.stat().st_size != source["bytes"] or digest(archive) != source["sha256"]:
            raise ValueError("Archive does not match the pinned source; no assets were published")
        # Verify every staged file before replacing any project source file.
        with zipfile.ZipFile(archive) as package:
            for index, item in enumerate(manifest["files"]):
                target(root, item["path"])
                staged = Path(temporary) / str(index)
                with package.open(item["archivePath"]) as input_stream, staged.open("wb") as output:
                    shutil.copyfileobj(input_stream, output, 1024 * 1024)
                if staged.stat().st_size != item["bytes"] or digest(staged) != item["sha256"]:
                    raise ValueError(f"Extracted source checksum mismatch: {item['path']}")
        for index, item in enumerate(manifest["files"]):
            destination = target(root, item["path"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(temporary) / str(index), destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquire", action="store_true", help="Restore pinned sources if LFS is unavailable")
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded original archive")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "SourceAssets.json").read_text(encoding="utf-8"))
    if args.acquire:
        acquire(root, manifest, args.archive)
    failures = verify(root, manifest)
    if failures:
        raise SystemExit("Missing or altered source assets (run git lfs pull):\n" + "\n".join(failures))
    print(f"Verified {len(manifest['files'])} source files; archive SHA-256 {manifest['source']['sha256']}")


if __name__ == "__main__":
    main()
