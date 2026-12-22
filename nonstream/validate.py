"""Recreate the local macOS synthetic comparison. Discard recordings on exit."""
import hashlib
import io
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time
import unicodedata

import mlx.core as mx
import numpy as np

from .recognizer import RATE, Recognizer, join
from .resources import ROOT
from tools.evaluate import levenshtein, normalize_text


PASSAGE = (
    "\u8fd9\u5468\u4e94\u4e0a\u5348\u6211\u4eec\u51c6\u5907\u53bb\u9644\u8fd1\u7684\u56fe\u4e66\u9986\uff0c\u5148\u628a\u501f\u6765\u7684\u4e66\u8fd8\u6389\uff0c\u518d\u5e26\u5b69\u5b50\u53bb\u770b\u4e8c\u697c\u7684\u6444\u5f71\u5c55\u3002\u4e0a"
    "\u6b21\u53bb\u7684\u65f6\u5019\uff0c\u95e8\u53e3\u90a3\u6761\u8def\u8fd8\u5728\u65bd\u5de5\uff0c\u73b0\u5728\u53ef\u4ee5\u4ece\u5317\u95e8\u76f4\u63a5\u8fdb\u53bb\u3002\u770b\u5b8c\u5c55\u89c8\u4ee5\u540e\uff0c\u6211\u4eec\u53bb\u6cb3\u8fb9"
    "\u7684\u5c0f\u996d\u9986\u5403\u5348\u996d\uff0c\u4e0b\u5348\u6cbf\u7740\u8001\u8857\u6563\u6b65\uff0c\u5230\u8f66\u7ad9\u9644\u8fd1\u7684\u5496\u5561\u5e97\u5750\u4e00\u4f1a\u513f\u3002\u5982\u679c\u4e0b\u96e8\uff0c\u6211\u4eec\u5c31\u5750"
    "\u5730\u94c1\u56de\u5bb6\uff0c\u7b49\u5929\u6c14\u597d\u4e86\u518d\u53bb\u690d\u7269\u56ed\u3002\u8fd9\u4e2a\u8ba1\u5212\u6211\u5df2\u7ecf\u8ddf\u5bb6\u91cc\u4eba\u8bf4\u8fc7\u4e86\uff0c\u5927\u5bb6\u90fd\u89c9\u5f97\u633a\u5408\u9002\u7684"
    "\uff0c\u53ea\u6709\u5f1f\u5f1f\u8fd8\u6ca1\u786e\u5b9a\u5468\u4e94\u80fd\u4e0d\u80fd\u8bf7\u5047\u3002\u4f60\u65b9\u4fbf\u7684\u65f6\u5019\u5e2e\u6211\u518d\u95ee\u4e00\u4e0b\u4ed6\uff0c\u8bb0\u5f97\u544a\u8bc9\u4ed6\u4e0d\u9700\u8981\u63d0"
    "\u524d\u4e70\u7968\u3002"
    "\u6628\u5929\u6211\u8ddf\u540c\u4e8b\u8ba8\u8bba\u4e86\u4e00\u4e0b\u5f55\u97f3\u6574\u7406\u7684\u95ee\u9898\u3002\u5927\u5bb6\u90fd\u5e0c\u671b\u5728\u8bf4\u8bdd\u7684\u65f6\u5019\uff0c\u80fd\u7acb\u523b\u770b\u89c1\u81ea\u5df1\u521a\u624d"
    "\u8bf4\u7684\u90a3\u53e5\u8bdd\u3002\u7b49\u5230\u8fd9\u4e00\u6bb5\u8bb2\u5b8c\u4ee5\u540e\uff0c\u518d\u628a\u524d\u9762\u8bfb\u9519\u7684\u4eba\u540d\u548c\u5730\u540d\u6539\u8fc7\u6765\u3002\u8981\u662f\u4e2d\u95f4\u505c\u4e0b\u6765\u559d"
    "\u53e3\u6c34\uff0c\u5df2\u7ecf\u8bb0\u5f55\u7684\u6587\u5b57\u4e5f\u5e94\u8be5\u4fdd\u7559\u4e0b\u6765\u3002\u63a5\u4e0b\u6765\u7684\u5de5\u4f5c\u662f\u628a\u51e0\u79cd\u5e38\u89c1\u60c5\u51b5\u653e\u5728\u4e00\u8d77\u6d4b\u8bd5\uff0c\u5148"
    "\u5728\u5b89\u9759\u7684\u529e\u516c\u5ba4\u91cc\u8bf4\u4e00\u6bb5\u8bdd\uff0c\u518d\u5230\u6bd4\u8f83\u5435\u7684\u8d70\u5eca\u4e0a\u91cd\u590d\u4e00\u904d\uff0c\u6700\u540e\u6234\u4e0a\u8033\u673a\u8bd5\u4e00\u6b21\u3002\u6211\u4eec\u4f1a"
    "\u5206\u522b\u8bb0\u5f55\u542f\u52a8\u5230\u7b2c\u4e00\u6b21\u51fa\u5b57\u7684\u65f6\u95f4\uff0c\u6700\u540e\u5b8c\u6210\u8bc6\u522b\u7684\u65f6\u95f4\uff0c\u8fd8\u6709\u5728\u4e0d\u540c\u73af\u5883\u4e0b\u5199\u9519\u7684\u5b57\u3002"
)


def synthesize(folder, text, voice="Tingting", rate=None):
    path = folder / "speech.aiff"
    options = ["-r", str(rate)] if rate else []
    subprocess.run(["/usr/bin/say", "-v", voice + " (Chinese (China mainland))",
                    *options, "-o", path, text], check=True)
    return subprocess.check_output(["ffmpeg", "-loglevel", "error", "-nostdin", "-i", path,
                                    "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-"])


def corpus(folder, cases):
    """Use the recorded settings in synthetic_report.json, including RNG order."""
    rng = np.random.default_rng(3930)
    for case in cases:
        data = synthesize(folder, case["script"], case["voice"], case["rate"])
        index = case["id"]
        if index > 62:
            x = np.frombuffer(data, "<i2").astype(np.float32)
            if index <= 68:
                x = np.pad(x, (int(rng.uniform(.3, 2) * RATE), int(rng.uniform(.15, .9) * RATE)))
            elif index <= 74:
                x = x + rng.normal(0, x.std() / 11, len(x))
            else:
                x = x * .063 + rng.normal(0, 3, len(x))
            data = np.clip(x, -32768, 32767).astype("<i2").tobytes()
        if abs(len(data) / (2 * RATE) - case["audio_sec"]) > .001:
            raise ValueError(f"Case {index}: synthesized duration changed, check installed voices")
        yield data


def plain(text):
    return "".join(ch for ch in normalize_text(text).lower()
                   if not unicodedata.category(ch).startswith("P"))


def compare(targets, outputs, normalize):
    expected = [normalize(s) for s in targets]
    actual = [normalize(s) for s in outputs]
    distances = [levenshtein(a, b) for a, b in zip(expected, actual, strict=True)]
    total = sum(map(len, expected))
    return {"exact": distances.count(0), "cases": len(expected), "edits": sum(distances),
            "characters": total, "cer": round(sum(distances) / total, 6)}


def scores(refs, scripts, outputs):
    return {"reference": compare(refs, outputs, normalize_text),
            "reference_no_punctuation_lowercase": compare(refs, outputs, plain),
            "script_no_punctuation_lowercase": compare(scripts, outputs, plain)}


def main():
    cases = json.loads((ROOT / "synthetic_report.json").read_text(encoding="utf-8"))["cases"]
    with tempfile.TemporaryDirectory() as folder:
        clips = list(corpus(Path(folder), cases))
        name = synthesize(Path(folder), "\u8bf7\u628a\u4f1a\u8bae\u7eaa\u8981\u53d1\u7ed9\u5f20\u5c71\uff0c\u4e0b\u5348\u4e09\u70b9\u524d\u4ea4\u7ed9\u6211\u3002", rate=185)
        readings = {v: synthesize(Path(folder), PASSAGE, v, rate)
                    for v, rate in (("Tingting", 204), ("Flo", 270))}
    refs = [e["reference"] for e in cases]
    scripts = [e["script"] for e in cases]
    data = b"".join(clips)
    start = time.perf_counter()
    model = Recognizer()
    initialized = time.perf_counter() - start
    outputs, seconds = [], []
    for pcm in clips:
        start = time.perf_counter()
        outputs.append(model.transcribe(pcm, spoken=True))
        seconds.append(time.perf_counter() - start)
    start = time.perf_counter()
    parts = list(model.segments(io.BytesIO(data), spoken=True))
    duration = time.perf_counter() - start
    offset = 0
    for part in parts:
        if part.start_sample != offset:
            raise ValueError("Gap or overlap between segments")
        offset = part.end_sample
    if offset * 2 != len(data):
        raise ValueError("Missing samples at the end of the recording")
    continuous = {}
    for voice, reading in readings.items():
        text = model.transcribe(reading, spoken=True)
        continuous[voice] = {
            "audio_sec": len(reading) / (2 * RATE),
            "script_no_punctuation_lowercase": compare([PASSAGE], [text], plain),
        }
    report = {
        "description": "Development comparison on regenerated synthetic speech, spoken mode.",
        "macos": platform.mac_ver()[0],
        "device": mx.device_info()["device_name"],
        "audio_sec": len(data) / (2 * RATE),
        "concatenated_pcm_sha256": hashlib.sha256(data).hexdigest(),
        "init_sec": round(initialized, 4),
        "individual": {**scores(refs, scripts, outputs),
                       "total_sec": round(sum(seconds), 4),
                       "median_sec": round(statistics.median(seconds), 4)},
        "concatenated": {**scores(["".join(refs)], ["".join(scripts)], [join(parts)]),
                         "segments": len(parts), "total_sec": round(duration, 4)},
        "continuous": continuous,
        "spelling_hint": {"no_hint": model.transcribe(name),
                          "\u5f20\u73ca": model.transcribe(name, hotwords=["\u5f20\u73ca"])},
        "mlx_peak_bytes": mx.get_peak_memory(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
