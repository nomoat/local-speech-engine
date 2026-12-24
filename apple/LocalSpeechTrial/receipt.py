#!/usr/bin/env python3
"""Record what an SDK folder was built from."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["solution/src", "vad/native", "apple/LocalSpeechTrial", "infra/impo-rewind-trial-models/files.json"]


def output(*command):
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


out = Path(sys.argv[1])
version = re.search(r'return "(LocalSpeechTrial/[^"]+)"', (ROOT / "apple/LocalSpeechTrial/manifest.c").read_text())[1]
record = {
    "version": version,
    "commit": output("git", "rev-parse", "HEAD"),
    "cleanSources": not output("git", "status", "--porcelain", "--", *SOURCES),
    "xcode": output("xcodebuild", "-version").replace("\n", " "),
    "externalDataOnly": True,
    "files": {str(path.relative_to(out)): digest(path) for path in sorted(out.glob("iphone*/*"))},
    "data": json.loads((ROOT / SOURCES[-1]).read_text()),
}
(out / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({key: record[key] for key in ("version", "commit", "cleanSources")}))
