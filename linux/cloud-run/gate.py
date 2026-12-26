"""Front door with its own keys for the private Cloud Run service. Runs on a Google Cloud machine.

usage: gate.py <port> <Cloud Run URL> <key file>

It listens on 127.0.0.1 only. A Cloudflare Tunnel gives it a public name (see gate-setup.sh). A client sends
"Authorization: Bearer <key>". The key file has one line per person: a name and the SHA-256 of the key. A
removed line stops the next connection. The identity token for Cloud Run comes from the machine's own service
account, which needs the Invoker role on that one service. Nothing that passes through is stored or logged.
"""

import hashlib, hmac, logging, sys, threading, time, urllib.parse, urllib.request
from http import HTTPStatus
from pathlib import Path

from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect
from websockets.sync.server import serve

port, service, keys = int(sys.argv[1]), sys.argv[2].removeprefix("https://").rstrip("/"), Path(sys.argv[3])
busy = threading.Lock()
logging.getLogger("websockets").setLevel(logging.CRITICAL)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def owner(header):
    """The name for a key, or None."""
    digest = hashlib.sha256(header.removeprefix("Bearer ").encode()).hexdigest()
    found = None
    for line in keys.read_text().splitlines():
        name, _, want = line.partition(" ")
        if hmac.compare_digest(digest, want.strip()):
            found = name
    return found


def check(connection, request):
    values = request.headers.get_all("Authorization")
    connection.person = owner(values[0]) if len(values) == 1 else None
    if not connection.person:
        return connection.respond(HTTPStatus.UNAUTHORIZED, "a key is required\n")
    if request.path != "/":
        return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")


def identity():
    q = urllib.parse.urlencode({"audience": "https://" + service})
    url = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity?" + q
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"Metadata-Flavor": "Google"}), timeout=10
    ) as r:
        return r.read().decode()


def copy(source, target):
    try:
        for message in source:
            target.send(message)
    except ConnectionClosed:
        pass
    target.close()


def client(ws):
    if not busy.acquire(timeout=15):  # The last connection of the same person may still be closing.
        log(ws.person, "refused, busy")
        return ws.close(1013, "busy")
    began = time.monotonic()
    try:
        with connect(
            f"wss://{service}/",
            additional_headers={"Authorization": "Bearer " + identity()},
            compression=None,
            open_timeout=300,
            close_timeout=2,
            max_size=None,
        ) as remote:
            log(ws.person, f"connected in {time.monotonic() - began:.2f} s")
            back = threading.Thread(target=copy, args=(remote, ws), daemon=True)
            back.start()
            copy(ws, remote)
            back.join()
    except (OSError, WebSocketException) as e:
        log(
            ws.person,
            "no service,",
            type(e).__name__,
            getattr(getattr(e, "response", None), "status_code", ""),
        )
        ws.close(1013, "service not available")
    finally:
        busy.release()
        log(ws.person, f"left after {time.monotonic() - began:.0f} s")


with serve(
    client,
    "127.0.0.1",
    port,
    process_request=check,
    compression=None,
    close_timeout=2,
    max_size=5_000_000,
    server_header=None,
) as server:
    log("listening on 127.0.0.1", port)
    server.serve_forever()
