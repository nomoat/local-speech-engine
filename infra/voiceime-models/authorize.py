#!/usr/bin/env python3
"""Provision read-only model access without putting credentials in source or argv."""
import hashlib
import os
from pathlib import Path
import re
import secrets
import subprocess

folder = Path.home() / ".config" / "voiceime-models"
path = folder / "download-code"
folder.mkdir(mode=0o700, parents=True, exist_ok=True)
if not path.exists():
    with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as file:
        file.write(secrets.token_urlsafe(24) + "\n")
if path.is_symlink() or path.stat().st_mode & 0o077:
    raise SystemExit("Model access code must be an owner-only file.")
code = path.read_text().strip()
if not re.fullmatch(r"[A-Za-z0-9_-]{32,96}", code):
    raise SystemExit("Invalid access code format")
digest = hashlib.sha256(code.encode()).hexdigest()
subprocess.run(["wrangler", "secret", "put", "ACCESS_SHA256", "--config",
                str(Path(__file__).with_name("wrangler.toml"))],
               check=True, input=digest, text=True,
               env={**os.environ, "WRANGLER_SEND_METRICS": "false"})
