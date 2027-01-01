#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["websockets==15.0.1"]
# ///
"""Recognize speech with the private Cloud Run service. The voice detector and the pause rules run here.

  ffmpeg -loglevel error -re -i recording.m4a -ac 1 -ar 16000 -f s16le - | linux/cloud-run/listen.py
  linux/cloud-run/listen.py -- <command that writes 16 kHz mono s16le audio>

The command starts only when both models are loaded, so a cold start does not lose its first words.
Events are JSON lines on stdout, as in asr-remote. service.json holds the address, and either the file with the
key for gate.py, or the Google account that may call Cloud Run directly.
"""

import argparse, hmac, json, os, secrets, socket, struct, subprocess, sys, threading, time
from pathlib import Path

from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
from websockets.sync.client import connect

here = Path(__file__).resolve().parent
root = here.parents[1]


def note(*a):
    print("listen:", *a, file=sys.stderr, flush=True)


def identity(account):
    """A new token for each connection. It is never printed or stored."""
    p = subprocess.run(
        ["gcloud", "auth", "print-identity-token", *(["--account", account] if account else [])],
        capture_output=True,
        text=True,
    )
    if p.returncode:
        sys.exit(f"listen: no Google login for {account or 'gcloud'}. Run: gcloud auth login {account or ''}")
    return p.stdout.strip()


def secret(service):
    if "key" in service:
        return Path(service["key"]).expanduser().read_text().strip()
    return identity(service.get("account"))


def dial(service, patience):
    """Connects and waits for the first line. The server sends it when both models are ready for this client."""
    ws = connect(
        service["url"].replace("http", "ws", 1) + "/",  # http only for a forwarded port of this machine
        additional_headers={"Authorization": "Bearer " + secret(service)},
        compression=None,
        open_timeout=patience,
        close_timeout=2,
        max_size=None,
        user_agent_header="asr-listen",
    )
    try:
        return ws, ws.recv(patience)
    except BaseException:
        ws.close()
        raise


def relay(local, ws, greeting):
    """Copies bytes in both directions until one side closes."""

    def up():
        try:
            while data := local.recv(65536):
                ws.send(data)
        except (OSError, ConnectionClosed):
            pass
        ws.close()

    thread = threading.Thread(target=up, daemon=True)
    thread.start()
    try:
        local.sendall(greeting)
        for message in ws:
            local.sendall(message if isinstance(message, bytes) else message.encode())
    except (OSError, ConnectionClosed):
        pass
    try:
        local.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    thread.join()
    local.close()


def admitted(local, token):
    """The first frame of asr-remote holds the token of this run. Other local programs do not have it."""
    local.settimeout(5)
    data = b""
    while len(data) < 5 + len(token) and (part := local.recv(5 + len(token) - len(data))):
        data += part
    local.settimeout(None)
    return hmac.compare_digest(data, b"H" + struct.pack("<I", len(token)) + token)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--service", type=Path, default=here / "service.json", help="written by deploy.sh")
    parser.add_argument("--hotword", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=60, help="seconds to wait for the second pass")
    parser.add_argument("command", nargs="*", help="a command that writes the audio, after --")
    args = parser.parse_args()
    service = json.loads(args.service.read_text())

    note("waiting for the service")
    began = time.monotonic()
    try:
        first = [dial(service, 300)]
    except InvalidStatus as e:
        sys.exit(f"listen: the service refused the connection, HTTP {e.response.status_code}")
    except (OSError, WebSocketException) as e:
        sys.exit(f"listen: no connection, {type(e).__name__}")
    note(f"both models are loaded, {time.monotonic() - began:.1f} s")

    token = secrets.token_hex(32).encode()
    door = socket.create_server(("127.0.0.1", 0))
    receive, give = os.pipe()  # asr-remote reads the token from this pipe. No file holds it.
    os.write(give, token + b"\n")
    os.close(give)
    source = subprocess.Popen(args.command, stdout=subprocess.PIPE) if args.command else None
    client = subprocess.Popen(
        [str(root / "linux/client/asr-remote"), "--port", str(door.getsockname()[1])]
        + ["--token-file", f"/dev/fd/{receive}", "--vad", str(root / "vad/weights/model.safetensors")]
        + ["--timeout", str(args.timeout), *(x for w in args.hotword for x in ("--hotword", w))],
        stdin=source.stdout if source else None,
        pass_fds=[receive],
    )
    os.close(receive)
    if source:
        source.stdout.close()

    def answer():
        while True:
            local, _ = door.accept()
            local.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                if not admitted(local, token):
                    local.close()
                    continue
                ws, greeting = first.pop() if first else dial(service, 60)
            except (OSError, WebSocketException) as e:
                note("no connection,", type(e).__name__)
                local.close()  # asr-remote keeps the audio and tries again.
                continue
            relay(local, ws, greeting)

    threading.Thread(target=answer, daemon=True).start()
    try:
        code = client.wait()
    except KeyboardInterrupt:  # The source gets the signal too. Its end lets the last sentence finish.
        code = client.wait()
    if source and source.poll() is None:
        source.terminate()
    os._exit(code)


main()
