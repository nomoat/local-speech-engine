#!/usr/bin/env python3
"""Upload the three prepared small files to the private trial bucket.

Never touches voiceime-models. Each file is checked against files.json first.
"""
import os
from pathlib import Path
import subprocess
import sys

from prepare import entries, matches

BUCKET = "impo-rewind-trial-data"

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: publish.py <folder made by prepare.py>")
    folder = Path(sys.argv[1])
    for entry in entries("TRIAL"):
        if not matches((folder / entry["name"]).read_bytes(), entry):
            raise SystemExit(f"Unexpected content: {entry['name']}")
    for entry in entries("TRIAL"):
        subprocess.run(["wrangler", "r2", "object", "put", f"{BUCKET}/{entry['path']}", "--remote",
                        "--content-type", "application/octet-stream", "--file", str(folder / entry["name"])],
                       check=True, env={**os.environ, "WRANGLER_SEND_METRICS": "false"})
