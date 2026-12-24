#!/usr/bin/env python3
"""Check the deployed Worker: refusals first, then the hash of all eight files."""
import hashlib
import os
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from authorize import load_or_create
from prepare import MANIFEST


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def check(path, code, expected, method="GET"):
    origin = os.environ["TRIAL_MODEL_ORIGIN"].rstrip("/")
    if not origin.startswith("https://"):
        raise ValueError("TRIAL_MODEL_ORIGIN must use HTTPS")
    request = Request(f"{origin}/{path}", method=method, headers={"User-Agent": "ImpoTrial/1.0"})
    if code:
        request.add_unredirected_header("Authorization", "Bearer " + code)
    try:
        response = build_opener(NoRedirect()).open(request, timeout=90)
    except HTTPError as error:
        response = error
    if response.status != expected:
        response.close()
        raise SystemExit(f"{method} {path}: expected {expected}, got {response.status}")
    if "no-store" not in response.headers.get("Cache-Control", ""):
        raise SystemExit(f"{path}: unsafe cache policy")
    return response


if __name__ == "__main__":
    code = load_or_create()
    first = MANIFEST["files"][0]["path"]
    for path, key, status, method in [(first, None, 401, "GET"), (first, "x" * 43, 401, "GET"),
                                      (first, code, 405, "POST"), (first + "?x=1", code, 404, "GET"),
                                      ("v1/other.bin", code, 404, "GET")]:
        check(path, key, status, method).close()
    for entry in MANIFEST["files"]:
        digest, total = hashlib.sha256(), 0
        with check(entry["path"], code, 200) as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
                total += len(block)
        if total != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise SystemExit(f"Content mismatch: {entry['path']}")
        check(entry["path"], None, 401).close()
        print(f"{entry['path']}: {total} bytes, SHA-256 OK, unauthenticated read refused", flush=True)
