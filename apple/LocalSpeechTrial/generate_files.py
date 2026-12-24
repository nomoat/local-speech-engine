#!/usr/bin/env python3
"""Turn files.json into the constant table that manifest.c includes."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def header(manifest):
    quote = json.dumps
    origin = os.environ.get("TRIAL_MODEL_ORIGIN", manifest["origin"]).rstrip("/")
    if not origin.startswith("https://"):
        raise ValueError("TRIAL_MODEL_ORIGIN must use HTTPS")
    rows = ",\n".join(
        f'    {{{quote(f["name"])}, {quote(f["path"])}, {quote(f["sha256"])}, {f["bytes"]}}}' for f in manifest["files"])
    return (f'#define LST_DATA_VERSION {quote(manifest["version"])}\n'
            f'#define LST_DATA_ORIGIN {quote(origin)}\n'
            f'static const LSTFile kFiles[] = {{\n{rows},\n}};\n')


if __name__ == "__main__":
    source = ROOT / "infra/impo-rewind-trial-models/files.json"
    Path(sys.argv[1]).write_text(header(json.loads(source.read_text())))
