"""Stage the PCM and UTF-8 transcripts used by the native Apple checks."""
import json
from pathlib import Path
import shutil
import sys


def prepare(folder):
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "assets/samples/cases.json").read_text())["cases"]
    folder.mkdir(parents=True, exist_ok=True)
    for case in cases:
        pcm = root / case["pcm"]
        text = json.loads((root / case["expected"]).read_text(encoding="utf-8"))
        shutil.copyfile(pcm, folder / pcm.name)
        (folder / (pcm.stem + ".expected.txt")).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
