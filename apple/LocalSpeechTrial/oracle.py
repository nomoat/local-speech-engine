#!/usr/bin/env python3
"""Write PCM inputs and the probabilities of vad/infer.py for check.cpp.

Uses the public samples and generated noise and tones. Needs NumPy.
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.vad_v4_scores import events  # noqa: E402
from vad.infer import HOP, RATE, probabilities  # noqa: E402

PAD = 3 * RATE


def pcm(values):
    return np.clip(np.rint(values), -32768, 32767).astype("<i2")


def cases():
    clips = [np.fromfile(ROOT / f"assets/samples/public_{n:02}.pcm", dtype="<i2") for n in (1, 2, 3)]
    rng = np.random.default_rng(1234)
    time = np.arange(6 * RATE) / RATE
    for index, clip in enumerate(clips, 1):
        yield f"public{index}", np.pad(clip, PAD)
        yield f"quiet{index}", np.pad(pcm(clip * .063), PAD)
    yield "silence", np.zeros(4 * RATE, dtype="<i2")
    yield "noise", pcm(rng.normal(0, 900, 6 * RATE))
    yield "tone", pcm(3000 * np.sin(2 * np.pi * 440 * time))
    yield "hum", pcm(np.pad(clips[0], PAD) + 700 * np.sin(2 * np.pi * 220 * np.arange(len(clips[0]) + 2 * PAD) / RATE))
    pair = np.pad(np.concatenate((clips[0], np.zeros(4 * RATE), clips[1])), PAD)
    yield "pair", pcm(pair + rng.normal(0, 32, len(pair)))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for name, samples in cases():
        scores = probabilities(samples).astype("<f4")
        samples.tofile(out / f"{name}.pcm")
        scores.tofile(out / f"{name}.scores")
        found = [e for e in events(scores) if e["event"] != "eof"]
        (out / f"{name}.events").write_text("".join(f"{e['event']} {e['scores_read']}\n" for e in found))
        names.append(name)
    (out / "cases.txt").write_text("\n".join(names) + "\n")
    print(json.dumps({"cases": len(names), "hop": HOP}))
