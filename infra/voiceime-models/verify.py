#!/usr/bin/env python3
"""Verify the restricted public route, every object, and authorization on cache hits."""
import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = os.environ["VOICE_MODEL_ORIGIN"].rstrip("/") + "/"
if not ORIGIN.startswith("https://"):
    raise SystemExit("VOICE_MODEL_ORIGIN must use HTTPS")
PATH = 'v1.0.0/'
CODE = (Path.home() / '.config/voiceime-models/download-code').read_text().strip()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def check(path, code, expected, method="GET"):
    req = Request(ORIGIN + path, method=method, headers={"User-Agent": "VoiceIME/1.0"})
    if code:
        req.add_unredirected_header('Authorization', 'Bearer ' + code)
    try:
        response = build_opener(NoRedirect()).open(req, timeout=90)
    except HTTPError as exc:
        response = exc
    if response.status != expected:
        response.close()
        raise SystemExit(f"{path} expected {expected}, got {response.status}")
    if expected == 200:
        if 'no-store' not in response.headers.get("Cache-Control", ""):
            raise SystemExit("Unsafe external cache policy")
        return response
    response.close()


files = json.loads((ROOT / "manifest.json").read_text())["files"]
shards = sorted((f["hub_path"], f["sha256"]) for f in files if f.get("hub_path", "").startswith("cpu/"))
if len(shards) != 5:
    raise SystemExit("Unexpected model manifest")
first = PATH + shards[0][0]
check(first, None, 401)
check(first, "x" * 32, 401)
check("_edge/" + first, CODE, 404)
check(first, CODE, 405, "POST")
check(first + "?x=1", CODE, 404)
check(PATH + "cpu/0_0_0_0_5.static", CODE, 404)
for name, expected in shards:
    path = PATH + name
    sha, total = hashlib.sha256(), 0
    with check(path, CODE, 200) as stream:
        while block := stream.read(1 << 20):
            sha.update(block)
            total += len(block)
    if total != 64 << 20 or sha.hexdigest() != expected:
        raise SystemExit("Model mismatch: " + path)
    check(path, None, 401)
    print(path, "64 MiB, SHA-256 OK, unauthenticated read blocked", flush=True)
