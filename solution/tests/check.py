#!/usr/bin/env python3
"""Run local numerical and CLI regression tests with the installed model."""
import argparse
import array
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unicodedata

SOLUTION = Path(__file__).resolve().parents[1]
ROOT = SOLUTION.parent
ASSETS = ROOT / "assets"
MODEL = ASSETS / "model"
MAX_BYTES = 60 * 16000 * 2


def normalize(s):
    return "".join(unicodedata.normalize("NFKC", s).split()).rstrip("\u3002.")


def check_math(work):
    exe = work / "check-weights"
    subprocess.run([
        "xcrun", "clang++", "-arch", "arm64", "-std=c++20", "-O3",
        "-mmacosx-version-min=13.3", "-DACCELERATE_NEW_LAPACK", "-Isrc",
        "-Wall", "-Wextra", "-ffp-contract=fast", "tests/weights.cpp",
        "src/model.cpp", "src/packed.cpp", "src/math.cpp", "-framework", "Accelerate", "-o", exe,
    ], check=True, cwd=SOLUTION)
    subprocess.run([exe, MODEL], check=True, cwd=work)


def check_stream(work, program, env, clips):
    """Exercise pipe framing, chunk invariance, utterance resets and partial results."""
    def send(block):
        return struct.pack("<I", len(block)) + block

    def run(payload, valid=True):
        p = subprocess.run([program, "--stream"], cwd=work, env=env, input=payload,
                           capture_output=True, timeout=60)
        if not valid:
            assert p.returncode > 0 and p.stderr, "expected a clean protocol error"
            return
        assert p.returncode == 0 and not p.stderr, p.stderr
        data = p.stdout
        parts = []
        offset = 0
        while offset < len(data):
            size, = struct.unpack_from("<I", data, offset)
            offset += 4
            assert size <= len(data) - offset
            parts.append(data[offset:offset + size].decode("utf-8"))
            offset += size
        return parts

    packets, utterances = [], []
    for step in (640, 2378, 5120):
        for pcm, expected in clips:
            start = len(packets)
            packets.extend(send(pcm[i:i + step]) for i in range(0, len(pcm), step))
            packets.append(send(b""))
            utterances.append((start, len(packets), expected))
    packets.extend([send(bytes(32_000)), send(b""), send(b"")])
    replies = run(b"".join(packets))
    assert len(replies) == len(packets)
    for start, end, expected in utterances:
        updates = replies[start:end]
        assert normalize(updates[-1]) == expected
        assert any(updates[:len(updates) // 2]), "no text before midpoint"
        assert len(set(updates[:-1])) >= 3, "batch-only result"
        assert all(b.startswith(a) for a, b in zip(updates, updates[1:])), "revised prefix"
    assert replies[-3:] == ["", "", ""], "stale text after reset"
    for broken in (b"x", send(b"x"), send(bytes(320))[:-1], struct.pack("<I", 640_002)):
        run(broken, valid=False)
    print("Passed streaming checks with three packet sizes, silence, resets and malformed input.")


def check_cli(work, engine):
    cases = json.loads((ASSETS / "samples/cases.json").read_text(encoding="utf-8"))["cases"]
    clips = [
        ((ROOT / c["pcm"]).read_bytes(),
         normalize(json.loads((ROOT / c["expected"]).read_text(encoding="utf-8"))))
        for c in cases
    ]
    standalone = work / "speech engine"
    shutil.copy2(engine, standalone)
    base = {k: v for k, v in os.environ.items() if k not in ("ASR_MODEL", "ASR_ASSETS")}
    by_model = dict(base, ASR_MODEL=str(MODEL), ASR_ASSETS=str(work / "unused"))
    by_assets = dict(base, ASR_ASSETS=str(ASSETS))
    path = work / "recording with spaces.pcm"
    count = 0

    def run(args, env=by_model, expected=None, program=standalone):
        nonlocal count
        p = subprocess.run([program, *args], env=env, cwd=work, capture_output=True, timeout=60)
        text = p.stdout.decode("utf-8")
        if expected is None:
            if p.returncode <= 0 or text or not p.stderr:
                raise AssertionError(f"invalid input accepted or crashed: {args!r}, {p!r}")
        elif (p.returncode or p.stderr or len(text.splitlines()) > 1
              or normalize(text) != expected):
            raise AssertionError(f"expected {expected!r}, got {p!r}")
        count += 1

    # Run the same file name with unrelated contents, in a new directory.
    for pcm, expected in clips:
        path.write_bytes(pcm)
        run([path], expected=expected)
    first, expected = clips[0]
    path.write_bytes(first)
    run([path], by_assets, expected)
    if engine == SOLUTION / "asr-engine":
        run([path], base, expected, engine)
    for pcm in (first.rjust(MAX_BYTES, b"\0"), first.ljust(MAX_BYTES, b"\0")):
        path.write_bytes(pcm)
        run([path], expected=expected)
    samples = array.array("h", first)
    path.write_bytes(array.array("h", (v // 2 for v in samples)).tobytes())
    run([path], expected=expected)
    second, other = clips[1]
    path.write_bytes(first + bytes(3 * 32000) + second)
    run([path], expected=expected + "\u3002" + other)
    for length in (3200, MAX_BYTES):
        path.write_bytes(bytes(length))
        run([path], expected="")

    run([])
    run([work / "missing.pcm"])
    run([path], dict(by_assets, ASR_MODEL=str(work / "missing-model")))
    # Missing, truncated and same-size corrupt shards must fail even
    # when the default directory contains valid weights.
    isolated = dict(by_assets, ASR_MODEL=str(work))
    cache = work / "cpu"
    cache.mkdir()
    run([path], isolated)
    shard = cache / "0_0_0_0_0.static"
    shard.write_bytes(b"short")
    run([path], isolated)
    with shard.open("wb") as f:
        f.truncate(64 << 20)
    run([path], isolated)
    for pcm in (b"", bytes(3198), bytes(3201), bytes(MAX_BYTES + 2),
                b"RIFF0000WAVE" + bytes(3200), b"FORM0000AIFF" + bytes(3200)):
        path.write_bytes(pcm)
        run([path])
    print(f"Passed {count} CLI checks.")
    check_stream(work, standalone, by_model, clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=SOLUTION / "asr-engine")
    parser.add_argument("--skip-math", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="asr-check-") as directory:
        work = Path(directory)
        if not args.skip_math:
            check_math(work)
        check_cli(work, args.engine.resolve())
