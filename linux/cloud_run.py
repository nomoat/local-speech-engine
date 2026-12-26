"""Speech server for Cloud Run: the frames of session.py as the binary messages of one WebSocket.

It has no login of its own. Cloud Run must require the Invoker role (IAM) and keep one request per instance.
The port opens after both models are loaded, so an instance is never ready without them.
"""

import logging, os, signal, sys, threading
from http import HTTPStatus
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linux import session
from linux.session import log
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

busy = threading.Lock()
# Cloud Run opens and closes the port once to see that it listens. The library would log that as an error.
logging.getLogger("websockets").setLevel(logging.CRITICAL)


def check(connection, request):
    """GET /ready is the startup probe. Everything else must be a WebSocket on /."""
    if request.path == "/ready":
        if session.streaming.ready.is_set() and session.second.ready.is_set():
            return connection.respond(HTTPStatus.OK, "streaming and second pass loaded\n")
        return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "loading\n")
    if request.path != "/":
        return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")


def reader(ws):
    """read(n) over the messages. Their borders have no meaning."""
    rest = bytearray()

    def read(n):
        while len(rest) < n:
            try:
                message = ws.recv(decode=False)
            except ConnectionClosed:
                return b""
            rest.extend(message)
        data = bytes(rest[:n])
        del rest[:n]
        return data

    return read


def client(ws):
    if not busy.acquire(timeout=15):  # The last client may still be closing.
        return ws.close(1013, "busy")

    def send(data):
        try:
            ws.send(data)
        except ConnectionClosed:
            pass

    try:
        session.serve(session.frames(reader(ws)), send, lambda: ws.close(1011, "recognizer restarted"))
    except Exception as e:
        log("client error", type(e).__name__)  # Never the message: it could hold text.
    finally:
        busy.release()


signal.signal(signal.SIGTERM, lambda *_: session.leave())
session.load()
session.streaming.ready.wait()
session.second.ready.wait()
port = int(os.environ.get("PORT", "8080"))
with serve(
    client, "0.0.0.0", port, process_request=check, compression=None, max_size=5_000_000, server_header=None
) as server:
    log("both recognizers loaded, listening on", port)
    server.serve_forever()
