#!/usr/bin/env python3
"""Draw the lab app's icon: a bright waveform of five bars on one dark color.

usage: icon.py <existing app folder>

Writes AppIcon60x60@2x.png and AppIcon60x60@3x.png, using only the standard library.
"""
from pathlib import Path
import struct
import sys
import zlib

BACKGROUND, WAVE = (30, 27, 75), (94, 234, 212)
# Center and half height of every bar, and their half width, for an icon of size 1.
BARS = [(0.22, 0.09), (0.36, 0.20), (0.50, 0.30), (0.64, 0.16), (0.78, 0.07)]
RADIUS = 0.042


def pixel(x, y, size):
    # Distance to the nearest bar with round ends, in pixels.
    distance = min(((x - center) ** 2 + max(abs(y - 0.5) - half + RADIUS, 0) ** 2) ** 0.5 for center, half in BARS)
    cover = min(max((RADIUS - distance) * size + 0.5, 0), 1)
    return bytes(round(a + (b - a) * cover) for a, b in zip(BACKGROUND, WAVE))


def png(size):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    # Opaque RGB, because icons must not be transparent.
    rows = b"".join(b"\0" + b"".join(pixel((x + 0.5) / size, (y + 0.5) / size, size) for x in range(size)) for y in range(size))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for scale in (2, 3):
        (Path(sys.argv[1]) / f"AppIcon60x60@{scale}x.png").write_bytes(png(60 * scale))
