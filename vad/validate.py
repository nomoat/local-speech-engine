"""Replay the development speech corpus or generate non-speech controls.

Run from the repository root with python -m vad.validate. The --corpus and
--controls modes only need NumPy. Speech regeneration uses local macOS voices.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from tools.vad_v4_scores import TAIL, events
from .infer import HOP, RATE, probabilities


ROOT = Path(__file__).resolve().parents[1]
PAD = 3 * RATE
NOISE_RMS = 32


def recordings(directory):
    cases = json.loads((ROOT / "synthetic_report.json").read_text())["cases"]
    if directory is not None:
        clips = [(directory / f"{case['id']:02d}.pcm").read_bytes() for case in cases]
    else:
        from nonstream.validate import corpus
        with tempfile.TemporaryDirectory() as folder:
            clips = list(corpus(Path(folder), cases))
    digest = hashlib.sha256(b"".join(clips)).hexdigest()
    expected = json.loads((ROOT / "nonstream/validation.json").read_text())
    if digest != expected["concatenated_pcm_sha256"]:
        raise ValueError("PCM does not match the recorded nonstream validation corpus")
    return clips, digest


def classify(pcm):
    """Check boundaries against the known inserted padding, not word timestamps."""
    found = list(events(probabilities(pcm)))
    if not found:
        return "miss"
    if found[0]["scores_read"] * HOP < PAD:
        return "early_start"
    if [e["event"] for e in found] != ["begin", "end"]:
        return "split_or_open"
    if found[0]["scores_read"] * HOP >= len(pcm) - PAD:
        return "late_start"
    if found[1]["scores_read"] * HOP < len(pcm) - PAD:
        return "early_end"
    return "ok"


def validate(clips):
    rng = np.random.default_rng(1234)
    results = {}
    for level in (0, NOISE_RMS):
        errors = {}
        for index, data in enumerate(clips, 1):
            x = np.pad(np.frombuffer(data, "<i2"), PAD)
            if level:
                # Include both padding intervals in the noise. Silence alone
                # cannot reproduce the false start at the first full window.
                noise = np.rint(rng.normal(0, level, len(x)))
                x = np.clip(x + noise, -32768, 32767).astype("<i2")
            status = classify(x)
            if status != "ok":
                errors.setdefault(status, []).append(index)
        count = len(clips) - sum(map(len, errors.values()))
        results[f"added_noise_rms_{level}"] = {"bounded_segments": count, "errors": errors}
    return results


def controls():
    """Fixed seed, random levels and phases, with both abrupt and delayed starts."""
    rng = np.random.default_rng(422354)
    t = np.arange(321 * HOP) / RATE
    hz = np.fft.rfftfreq(t.size, 1 / RATE)
    for i in range(1000):
        if i < 500:
            kind = "tone"
            freq = rng.uniform(120, 560) if i % 2 else 10 ** rng.uniform(1.65, 3.9)
            level = 10 ** rng.uniform(1, 4.5)
            x = level * np.sin(t * 2 * np.pi * freq + rng.uniform(0, 2 * np.pi))
        elif i < 750:
            kind = "tone_with_noise"
            freq = rng.uniform(100, 650)
            level = 10 ** rng.uniform(1.5, 4.3)
            snr = 10 ** rng.uniform(0, 3)
            x = level * np.sin(t * 2 * np.pi * freq + rng.uniform(0, 2 * np.pi))
            x += rng.normal(0, level / snr, t.size)
        else:
            kind = "colored_noise"
            beta, low = rng.uniform(-1, 2.3), rng.uniform(5, 200)
            spectrum = np.fft.rfft(rng.normal(size=t.size))
            x = np.fft.irfft(spectrum / np.maximum(hz, low) ** (beta / 2))
            x *= 10 ** rng.uniform(0, 3.8) / x.std()
        if i % 5:
            x[:rng.integers(2 * HOP, RATE)] = 0
        yield kind, np.clip(np.rint(x), -32768, 32767).astype("<i2")


def validate_controls():
    results = {}
    for kind, pcm in controls():
        row = results.setdefault(kind, {"cases": 0, "main_starts": 0, "tail_starts": 0})
        scores = probabilities(pcm)
        row["cases"] += 1
        row["main_starts"] += int(any(events(scores)))
        row["tail_starts"] += int(any(events(scores, TAIL)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--corpus", type=Path, help="directory with 01.pcm through 80.pcm")
    group.add_argument("--controls", action="store_true", help="test only synthetic non-speech")
    args = parser.parse_args()
    if args.controls:
        results = validate_controls()
        print(json.dumps(results, indent=2))
        return int(any(row["main_starts"] for row in results.values()))
    clips, digest = recordings(args.corpus)
    results = validate(clips)
    print(json.dumps({"cases": len(clips), "concatenated_pcm_sha256": digest,
                      "padding_seconds_per_side": PAD / RATE, **results}, indent=2))
    return int(any(case["errors"] for case in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
