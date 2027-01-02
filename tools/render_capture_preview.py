"""Write an unchanged RGBA/BGRA output capture as a reviewable PNG.

Raw buffers remain the measurement source. This conversion never creates or
updates golden references and never overwrites an existing preview.
"""
from __future__ import annotations

from pathlib import Path
import struct
import zlib


def write_output_preview(directory: Path, report: dict) -> Path | None:
    channel = next((item for item in report.get("capture", {}).get("channels", [])
                    if item["channel"] == 0), None)
    if not channel or channel["format"] not in (0, 1):
        return None
    width, height = channel["width"], channel["height"]
    if not isinstance(width, int) or not isinstance(height, int) or not 0 < width <= 16384 or not 0 < height <= 16384:
        raise ValueError("Invalid capture dimensions")
    captures = (directory / "Captures").resolve(strict=True)
    source = (captures / channel["file"]).resolve(strict=True)
    if not source.is_relative_to(captures):
        raise ValueError("Capture file escapes its output directory")
    if source.stat().st_size != width * height * 4:
        raise ValueError("Capture byte count does not match its dimensions")
    pixels = bytearray(source.read_bytes())
    if channel["format"] == 1:
        pixels[0::4], pixels[2::4] = pixels[2::4], pixels[0::4]

    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    stride = width * 4
    rows = b"".join(b"\0" + pixels[offset:offset + stride] for offset in range(0, len(pixels), stride))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    destination = directory / "output.png"
    with destination.open("xb") as output:
        output.write(png)
    return destination
