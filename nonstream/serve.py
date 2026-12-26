"""Serve second-pass recognition to one local parent process over its pipes.

Requests on stdin are frames: one type byte, a little-endian uint32 length,
then the payload.
  S  JSON {"id": 1, "hotwords": ["Alice"]}   start an utterance
  A  16 kHz mono s16le PCM                 audio of the current utterance
  E  (empty)                               end of audio: answer with the text
  C  (empty)                               drop the current utterance
Answers on stdout are one JSON object per line: {"ready": true} once the
model is loaded, then {"id": 1, "text": "…", "segments": 2} or
{"id": 1, "error": "…"} for each utterance that ended with E.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import struct
import sys
import threading

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

POLICY = b"(version 1)(allow default)(deny network*)"


def offline_only():
    """Refuse every network operation before any model or audio is read."""
    import ctypes

    if ctypes.CDLL(None).sandbox_init(POLICY, 0, None) != 0:
        os._exit(77)
    os.umask(0o077)
    if os.environ.get("VOXT_CHECK_NETWORK"):
        import errno
        import socket

        def blocked(family, address):
            try:
                with socket.socket(family, socket.SOCK_STREAM) as probe:
                    probe.connect(address)
            except OSError as error:
                return error.errno == errno.EPERM
            return False

        denied = blocked(socket.AF_INET, ("127.0.0.1", 1)) and blocked(socket.AF_INET6, ("::1", 1))
        os._exit(0 if denied else 78)


class Dropped(Exception):
    """The parent no longer wants this utterance."""


class Feed:
    """Audio of one utterance. The reader thread writes, the model thread reads."""

    def __init__(self, ident, hotwords):
        self.ident = ident
        self.hotwords = hotwords
        self.parts = queue.Queue()
        self.rest = b""
        self.ended = False
        self.dropped = False

    def write(self, data):
        self.parts.put(data)

    def end(self):
        self.parts.put(b"")

    def drop(self):
        self.dropped = True
        self.parts.put(b"")

    def read(self, size):
        if not self.rest and not self.ended:
            self.rest = self.parts.get()
            self.ended = not self.rest
        if self.dropped:
            raise Dropped
        data, self.rest = self.rest[:size], self.rest[size:]
        return data


def read_frames(stream, jobs):
    """Runs on its own thread, so audio never waits for the model."""
    current = None

    def exactly(count):
        data = b""
        while len(data) < count:
            part = stream.read(count - len(data))
            if not part:
                raise EOFError
            data += part
        return data

    try:
        while True:
            kind, size = struct.unpack("<cI", exactly(5))
            if size > 4_000_000:
                raise ValueError("frame too large")
            payload = exactly(size) if size else b""
            if kind == b"S":
                if current:
                    current.drop()
                request = json.loads(payload)
                words = [str(word) for word in request.get("hotwords", [])]
                current = Feed(request.get("id"), words)
                jobs.put(current)
            elif kind == b"A" and current:
                current.write(payload)
            elif kind == b"E" and current:
                current.end()
                current = None
            elif kind == b"C" and current:
                current.drop()
                current = None
    except (EOFError, ValueError, struct.error, OSError):
        pass
    if current:
        current.drop()
    jobs.put(None)


def main():
    offline_only()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()

    def answer(message):
        sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    try:
        from nonstream.recognizer import Recognizer, join
        from nonstream.resources import TOKENIZER, WEIGHTS
        model = Recognizer(args.weights or WEIGHTS, args.tokenizer or TOKENIZER)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        answer({"error": str(error)})
        sys.exit(1)
    jobs = queue.Queue()
    threading.Thread(target=read_frames, args=(sys.stdin.buffer, jobs), daemon=True).start()
    answer({"ready": True})
    while (feed := jobs.get()) is not None:
        try:
            parts = list(model.segments(feed, hotwords=feed.hotwords))
            if not feed.dropped:
                answer({"id": feed.ident, "text": join(parts), "segments": len(parts)})
        except Dropped:
            pass
        except (ValueError, OverflowError, RuntimeError) as error:
            if not feed.dropped:
                answer({"id": feed.ident, "error": str(error)})


if __name__ == "__main__":
    main()
