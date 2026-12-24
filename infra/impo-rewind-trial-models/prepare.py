#!/usr/bin/env python3
"""Create the three small data files and check them against files.json.

No network access, credentials or arguments that contain secrets. The output
folder must be private and outside every app project.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = json.loads((HERE / "files.json").read_text())


def arrays(header):
    text = re.sub(r"//.*", "", (ROOT / "solution/src" / header).read_text())
    found = {}
    for name, value in re.findall(r"constexpr float (\w+)(?:\[\d*\])*\s*=\s*(.*?);", text, re.S):
        found[name] = [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?(?=f)", value)]
    return found


def parameters():
    """The order of asr::Parameters in solution/src/engine.h."""
    cmvn, scales = arrays("cmvn.h"), arrays("scales.h")
    parts = [(cmvn["mean"], 80), (cmvn["invstd"], 80), (scales["kDecoderScale"], 48),
             (scales["kFrontScale"], 1), (scales["kAudioScale"], 1), (scales["kAcousticScale"], 192)]
    if any(len(values) != count for values, count in parts):
        raise SystemExit("Unexpected calibration layout")
    values = [value for part, _ in parts for value in part]
    return struct.pack(f"<{len(values)}f", *values)


def small_files():
    return {
        "vad.safetensors": (ROOT / "vad/weights/model.safetensors").read_bytes(),
        "vocab.bin": (ROOT / "solution/vocab.bin").read_bytes(),
        "parameters.bin": parameters(),
    }


def matches(data, entry):
    return len(data) == entry["bytes"] and hashlib.sha256(data).hexdigest() == entry["sha256"]


def entries(bucket):
    return [f for f in MANIFEST["files"] if f["bucket"] == bucket]


def prepare(output, shards=None):
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    generated = small_files()
    for entry in entries("TRIAL"):
        data = generated[entry["name"]]
        if not matches(data, entry):
            raise SystemExit(f"Unexpected content: {entry['name']}")
        (output / entry["name"]).write_bytes(data)
    if shards:
        for entry in entries("MODELS"):
            source = (shards / entry["name"]).resolve(strict=True)
            if source.stat().st_size != entry["bytes"]:
                raise SystemExit(f"Incorrect shard size: {entry['name']}")
            link = output / entry["name"]
            link.unlink(missing_ok=True)
            link.symlink_to(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shards", type=Path, help="also link the five local CPU shards, for the SDK check")
    options = parser.parse_args()
    prepare(options.output, options.shards)
    print(f"Prepared {options.output}")
