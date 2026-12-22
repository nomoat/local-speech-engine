#!/usr/bin/env python3
"""Replay 16 kHz mono s16le PCM through the local streaming recognizer.

Each file is one utterance. The audio_ms field measures PCM sent to the
recognizer, not wall-clock latency. With --second-pass, the streaming output
is a preview and the non-streaming model transcribes the exact same audio.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess


ENGINE = Path(__file__).resolve().parents[1] / "solution/asr-engine"
SECOND_PASS = ENGINE.parents[1] / "nonstream/asr-nonstream"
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


def transcribe_again(pcm, hotwords):
    command = [SECOND_PASS, *[f"--hotword={word}" for word in hotwords], "-"]
    result = subprocess.run(command, input=pcm, stdout=subprocess.PIPE)
    if result.returncode:
        raise ValueError(f"Second-pass recognizer exited with code {result.returncode}")
    return result.stdout.decode("utf-8").strip()


def replay(proc, source, *, second_pass=False, hotwords=()):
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
        recording = bytearray()
        while True:
            block = f.read(20 * BYTES_PER_MS)
            text = exchange(proc, block)
            if second_pass:
                recording.extend(block)
            if text != previous or (not block and not second_pass):
                event = {"audio_ms": f.tell() / BYTES_PER_MS,
                         "final": not block and not second_pass, "text": text}
                if second_pass:
                    event["pass"] = "stream"
                yield event
            if not block:
                break
            previous = text
    if second_pass:
        yield {"audio_ms": len(recording) / BYTES_PER_MS, "final": True,
               "pass": "nonstream", "text": transcribe_again(recording, hotwords)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pcm", type=Path, nargs="+")
    parser.add_argument("--second-pass", action="store_true", help="Run nonstream/asr-nonstream at EOF")
    parser.add_argument("--hotword", action="append", default=[], help="Second-pass spelling hint")
    args = parser.parse_args()
    if args.hotword and not args.second_pass:
        parser.error("--hotword requires --second-pass")
    try:
        with subprocess.Popen([ENGINE, "--stream"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            for i, path in enumerate(args.pcm, 1):
                for event in replay(proc, path, second_pass=args.second_pass, hotwords=args.hotword):
                    print(json.dumps({"clip": i, **event}, ensure_ascii=False), flush=True)
        if proc.returncode:
            raise ValueError(f"Recognizer exited with code {proc.returncode}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
