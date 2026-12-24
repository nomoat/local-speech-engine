#!/usr/bin/env python3
"""Create this trial's own download code and give the Worker only its SHA-256.

The code never appears in arguments, the environment or the output. It is
separate from the VoiceIME code. To revoke it: wrangler secret delete
ACCESS_SHA256 --config <this folder>/wrangler.toml
"""
import hashlib
import os
from pathlib import Path
import re
import secrets
import subprocess

FOLDER = Path.home() / ".config" / "impo-rewind-trial-models"


def load_or_create(folder=FOLDER):
    path = folder / "download-code"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists() and not path.is_symlink():
        with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as file:
            file.write(secrets.token_urlsafe(32))
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise SystemExit("The download code must be an owner-only file.")
    code = path.read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", code):
        raise SystemExit("Invalid download code format")
    return code


if __name__ == "__main__":
    digest = hashlib.sha256(load_or_create().encode()).hexdigest()
    subprocess.run(["wrangler", "secret", "put", "ACCESS_SHA256", "--config",
                    str(Path(__file__).with_name("wrangler.toml"))],
                   check=True, input=digest, text=True, env={**os.environ, "WRANGLER_SEND_METRICS": "false"})
