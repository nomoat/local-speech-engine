#!/usr/bin/env python3
"""Upload only the pinned CPU weights to the existing private R2 bucket."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'voiceime-models/v1.0.0'
EXPECTED = {f'cpu/0_0_0_0_{i}.static' for i in range(5)}


def publish():
    records = json.loads((ROOT / "manifest.json").read_text())["files"]
    shards = {e["hub_path"]: e for e in records if e.get("hub_path", "").startswith("cpu/")}
    if set(shards) != EXPECTED:
        raise SystemExit("Unexpected CPU model layout")
    for name, entry in sorted(shards.items()):
        path = ROOT / entry["path"]
        if path.stat().st_size != (64 << 20) or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise SystemExit(f"Incorrect model shard: {name}")
    for name, entry in sorted(shards.items()):
        print(f"Uploading {name}", flush=True)
        subprocess.run(["wrangler", "r2", "object", "put", f"{PREFIX}/{name}", "--remote",
                        "--content-type", "application/octet-stream", "--file", str(ROOT / entry["path"])],
                       check=True, env={**os.environ, "WRANGLER_SEND_METRICS": "false"})


if __name__ == "__main__":
    publish()
