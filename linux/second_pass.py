"""nonstream/serve.py for the x86-64 network, or for an NVIDIA GPU with NS_DEVICE=cuda.

The same frames in, JSON lines out, plus timings.
"""

import json, os, queue, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.umask(0o077)

if os.environ.get("NS_DEVICE", "cpu") == "cpu":
    from linux import network
else:  # Loads only with the GPU. It never falls back to the processor.
    from linux.gpu import network

sys.modules["nonstream.network"] = network  # recognizer.py then loads without MLX.
from nonstream.recognizer import Recognizer, join
from nonstream.serve import Dropped, Feed, read_frames

ended = {}


def end(self, original=Feed.end):
    ended[self.ident] = time.monotonic()
    original(self)


Feed.end = end


def answer(m):
    sys.stdout.write(json.dumps(m, ensure_ascii=False) + "\n")
    sys.stdout.flush()


model = Recognizer()
if hasattr(model.network, "warm"):
    model.network.warm()
    print("second pass on", network.describe(), file=sys.stderr, flush=True)
model.transcribe(bytes(32000)) if not os.environ.get("NO_WARMUP") else None
jobs = queue.Queue()
threading.Thread(target=read_frames, args=(sys.stdin.buffer, jobs), daemon=True).start()
answer({"ready": True})
while (feed := jobs.get()) is not None:
    model.network.log.clear()
    try:
        parts = list(model.segments(feed, hotwords=feed.hotwords))
        if not feed.dropped:
            answer(
                {
                    "id": feed.ident,
                    "text": join(parts),
                    "segments": len(parts),
                    "ms": round((time.monotonic() - ended.pop(feed.ident, time.monotonic())) * 1000, 1),
                    "detail": model.network.log,
                }
            )
    except Dropped:
        pass
    except (ValueError, OverflowError, RuntimeError) as e:
        if not feed.dropped:
            answer({"id": feed.ident, "error": str(e)})
