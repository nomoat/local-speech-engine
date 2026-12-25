#!/usr/bin/env python3
"""Make a small supplement from an existing int4 export.

usage: pack.py <folder with the eight verified data files> <exported packages> <new supplement file>

The 192 matrices in the export are a reordering of bytes that the app already
has. This leaves them out and records where they come from. Everything else is
copied. `coreml-asr restore` rebuilds the export byte for byte. The export is
only read. The supplement contains private data: keep it outside any repository.

File: magic, header length (uint32, little-endian), JSON header, then the
remaining bytes of every file in the order of the header.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True

import numpy as np

from export import Layout, SEGMENTS

MAGIC = b"ASRSEGS1"
LIMIT = 5 << 20  # PackageRestore.mm has the same limit.
PACKAGE = ["Manifest.json", "Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin"]


def expected_files():
    # The manifest is last, as in the export.
    return [f"segment_{i:02d}.mlpackage/{name}" for i in range(SEGMENTS) for name in PACKAGE] + ["manifest.json"]


def check_tree(folder, files):
    expected = set(files) | {str(p) for f in files for p in Path(f).parents if str(p) != "."}
    entries = list(folder.rglob("*"))
    if {str(p.relative_to(folder)) for p in entries} != expected or any(p.is_symlink() for p in entries):
        raise SystemExit("The export has missing or unexpected files")


def segment_matrices(layout, index):
    result = []
    if index:
        b = layout.blocks[index - 1]
        result += [b.attention_out, b.gate, b.pointwise, b.up2, b.down2]
    if index < SEGMENTS - 1:
        b = layout.blocks[index]
        result += [b.up, b.down, b.qkv]
    return result


def dense(layout, matrix):
    """Signed int4 rows, low nibble first, made in the same way as on the device."""
    outputs, inputs = matrix.codes.shape
    tiles = (outputs + 31) // 32
    raw = layout.bytes_at(matrix.position).reshape(tiles, -1)
    rows = raw[:, :16 * inputs].reshape(tiles, inputs // 4, 32, 2).transpose(0, 2, 1, 3).reshape(tiles * 32, inputs // 2)
    result = rows[:outputs] ^ 0x88
    # The decoded coefficients are what the exporter gave to coremltools.
    codes = (matrix.codes & 15).astype(np.uint8)
    if not np.array_equal(result, codes[:, 0::2] | codes[:, 1::2] << 4):
        raise SystemExit("The weight conversion is wrong")
    return result.tobytes()


def split(content, layout, matrices):
    found = []
    for matrix in matrices:
        data = dense(layout, matrix)
        at = content.find(data)
        if at < 0 or content.find(data, at + 1) >= 0:
            raise SystemExit("A matrix does not occur exactly once in the exported weights")
        outputs, inputs = matrix.codes.shape
        found.append({"at": at, "shard": matrix.position.shard, "offset": matrix.position.start,
                      "inputs": inputs, "outputs": outputs})
    found.sort(key=lambda entry: entry["at"])
    rest, end = [], 0
    for entry in found:
        if entry["at"] < end:
            raise SystemExit("Matrices overlap in the exported weights")
        rest.append(content[end:entry["at"]])
        end = entry["at"] + entry["inputs"] * entry["outputs"] // 2
    return found, b"".join(rest + [content[end:]])


def write_private(path, content):
    """Creates the file with mode 0600. Never replaces one, or leaves a partial one."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(content)
    except BaseException:
        path.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("packages", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    output = options.output.resolve()
    if any((parent / ".git").exists() for parent in output.parents):
        raise SystemExit("Choose an output file outside any repository")
    if output.exists() or output.is_relative_to(options.packages.resolve()):
        raise SystemExit("Choose a new output file outside the export")
    layout = Layout(options.data)
    files = expected_files()
    check_tree(options.packages, files)
    manifest = json.loads((options.packages / "manifest.json").read_text())
    if manifest.get("schema") != 1 or manifest.get("segments") != SEGMENTS or manifest.get("sources") != layout.sources:
        raise SystemExit("The export does not match these data files")
    if manifest.get("settings", {}).get("weights") != "int4":
        raise SystemExit("Only exports with --weights int4 can be reduced")

    entries, payload, total, count = [], [], 0, 0
    for i, name in enumerate(files):
        content = (options.packages / name).read_bytes()
        matrices, rest = [], content
        if name.endswith("weight.bin"):
            matrices, rest = split(content, layout, segment_matrices(layout, i // len(PACKAGE)))
        entries.append({"path": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(), "matrices": matrices})
        payload.append(rest)
        total += len(content)
        count += len(matrices)
    if count != layout.matrices:
        raise SystemExit("Some matrices are missing")
    header = json.dumps({"schema": 1, "sources": layout.sources, "settings": manifest["settings"], "files": entries},
                        sort_keys=True, separators=(",", ":")).encode()
    result = MAGIC + struct.pack("<I", len(header)) + header + b"".join(payload)
    if len(result) > LIMIT:
        raise SystemExit(f"The supplement has {len(result)} bytes, more than the limit of {LIMIT}")
    write_private(output, result)
    print(json.dumps({"kind": "pack", "settings": manifest["settings"], "supplementBytes": len(result),
                      "headerBytes": len(header), "exportBytes": total, "matrices": count,
                      "sha256": hashlib.sha256(result).hexdigest()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
