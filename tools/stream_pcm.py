#!/usr/bin/env python3
"""Replay 16 kHz mono s16le PCM through the local streaming recognizer.

Each file is one utterance. The audio_ms field measures PCM sent to the
recognizer, not wall-clock latency. The final event includes the drained tail.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess


ENGINE = Path(__file__).resolve().parents[1] / "solution/asr-engine"
LENGTH = struct.Struct("<I")
BYTES_PER_MS = 32


def exchange(proc, pcm):
    proc.stdin.write(LENGTH.pack(len(pcm)) + pcm)
    proc.stdin.flush()
    header = proc.stdout.read(LENGTH.size)
    if len(header) != LENGTH.size:
        raise ValueError("Recognizer closed before replying")
    size, = LENGTH.unpack(header)
    if size > 1_048_576:
        raise ValueError("Invalid reply length")
    payload = proc.stdout.read(size)
    if len(payload) != size:
        raise ValueError("Incomplete reply")
    return payload.decode("utf-8")


def replay(proc, source):
    with source.open("rb") as f:
        size = f.seek(0, 2)
        if not size or size % 2 or size > 48_000 * BYTES_PER_MS:
            raise ValueError("Expected one nonempty utterance up to 48 seconds of s16le PCM")
        f.seek(0)
        header = f.read(12)
        if ((header[:4] == b"RIFF" and header[8:] == b"WAVE") or
                (header[:4] == b"FORM" and header[8:] in (b"AIFF", b"AIFC"))):
            raise ValueError("Expected headerless PCM")
        f.seek(0)
        previous = ""
        while True:
            block = f.read(20 * BYTES_PER_MS)
            text = exchange(proc, block)
            if text != previous or not block:
                yield {"audio_ms": f.tell() / BYTES_PER_MS, "final": not block, "text": text}
            if not block:
                break
            previous = text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pcm", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        with subprocess.Popen([ENGINE, "--stream"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            for i, path in enumerate(args.pcm, 1):
                for event in replay(proc, path):
                    print(json.dumps({"clip": i, **event}, ensure_ascii=False), flush=True)
        if proc.returncode:
            raise ValueError(f"Recognizer exited with code {proc.returncode}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
