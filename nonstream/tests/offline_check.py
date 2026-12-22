"""Run the CLI from a different directory, denying network and other engines."""
import json
from pathlib import Path
import subprocess
import tempfile

from nonstream.resources import ROOT
from tools.evaluate import normalize_text


def main():
    blocked = [
        "assets/model/cpu",
        "solution/asr-engine", "safetensors-demo", "assets/model/context",
    ]
    denied = " ".join(f"(subpath {json.dumps(str(ROOT / p), ensure_ascii=False)})" for p in blocked)
    profile = f"(version 1)(allow default)(deny network*)(deny file-read* {denied})"
    command = ["/usr/bin/sandbox-exec", "-p", profile, ROOT / "nonstream/asr-nonstream"]
    cases = json.loads((ROOT / "assets/samples/cases.json").read_text())["cases"]
    inputs = [ROOT / case["pcm"] for case in cases]
    expected = [normalize_text(json.loads((ROOT / case["expected"]).read_text())) for case in cases]
    with tempfile.TemporaryDirectory() as folder:
        data = subprocess.check_output([*command, *inputs], cwd=folder, text=True, timeout=60)
        lines = [normalize_text(line) for line in data.splitlines()]
        if lines != expected:
            raise ValueError(f"Unexpected CLI output: {lines}")
        pcm = inputs[0].read_bytes() + bytes(25 * 32000) + inputs[1].read_bytes()
        data = subprocess.check_output([*command, "--jsonl", "-"], cwd=folder, input=pcm, timeout=60)
        parts = [json.loads(line) for line in data.splitlines()]
        if (len(parts) != 2 or parts[0]["start_sample"] != 0 or
                parts[0]["end_sample"] != parts[1]["start_sample"] or
                parts[1]["end_sample"] != len(pcm) // 2 or
                [normalize_text(p["text"]) for p in parts] != expected[:2]):
            raise ValueError(f"Invalid segment output: {parts}")
    print(f"Passed {len(cases)} examples and a long pause with network and other engines denied.")


if __name__ == "__main__":
    main()
