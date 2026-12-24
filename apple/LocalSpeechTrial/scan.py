#!/usr/bin/env python3
"""Look for private model data inside an SDK, archive, app or IPA.

Searches every file, including members of .ipa and .zip files, for short runs
taken from the model data, and for file names that must not ship. Prints names
and offsets only. --expect-found is the positive control: the scan must find
the embedded vocabulary and calibration in a VoiceLocalASR library.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RUN = 48
FORBIDDEN = {"vad.safetensors", "model.safetensors", "vocab.bin", "parameters.bin", "download-code"}


def small_files():
    path = ROOT / "infra/impo-rewind-trial-models/prepare.py"
    spec = importlib.util.spec_from_file_location("trial_prepare", path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module.small_files()


def runs(data, count):
    """Evenly spaced runs with enough different bytes to identify the data."""
    step = max(RUN, (len(data) - RUN) // count)
    found = [data[i:i + RUN] for i in range(0, len(data) - RUN + 1, step)]
    return {run for run in found if len(set(run)) >= 12}


def patterns(shards=None):
    result = {name: runs(data, 80) for name, data in small_files().items()}
    # Every aligned group of four calibration values, in case a compiler reorders the arrays.
    calibration = small_files()["parameters.bin"]
    result["parameters.bin"] |= {calibration[i:i + 16] for i in range(0, len(calibration) - 15, 16)}
    for path in sorted(shards.glob("0_0_0_0_*.static")) if shards else []:
        result[path.name] = runs(path.read_bytes(), 40)
    if any(not values for values in result.values()):
        raise SystemExit("No usable patterns")
    return result


def contents(path):
    if path.is_dir():
        for folder, _, names in os.walk(path):
            for name in sorted(names):
                file = Path(folder) / name
                if not file.is_symlink():
                    yield from contents(file)
    elif path.suffix.lower() in (".ipa", ".zip"):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield f"{path.name}:{info.filename}", archive.read(info)
    else:
        yield str(path), path.read_bytes()


def scan(path, wanted):
    problems = []
    for name, data in contents(path):
        base = name.rsplit("/", 1)[-1]
        if base in FORBIDDEN or base.endswith(".static"):
            problems.append((name, "file name"))
        for source, values in wanted.items():
            hits = sum(value in data for value in values)
            if hits:
                problems.append((name, f"{source}: {hits} of {len(values)} runs"))
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--shards", type=Path, help="local folder with the five CPU shards, to search for them too")
    parser.add_argument("--expect-found", action="store_true")
    options = parser.parse_args()
    wanted = patterns(options.shards)
    failed = False
    for artifact in options.artifacts:
        if not artifact.exists():
            raise SystemExit(f"Missing artifact: {artifact}")
        problems = scan(artifact, wanted)
        for name, reason in problems:
            print(f"{name}: {reason}")
        found = {reason.split(":")[0] for _, reason in problems}
        if options.expect_found:
            failed |= not {"vocab.bin", "parameters.bin"} <= found
        else:
            failed |= bool(problems)
    if failed:
        raise SystemExit("Positive control failed" if options.expect_found else "Private model data found")
    print("Positive control passed" if options.expect_found else "No private model data found")
