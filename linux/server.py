"""Speech server for linux/client over SSH. Listens on 127.0.0.1 only and serves one authenticated client at a time.

The first frame must be H with the shared token. See session.py for the others.
"""

import hmac, socket, sys, threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linux import session
from linux.session import log

port = int(sys.argv[1])
token = sys.stdin.readline().strip().encode()  # The token arrives on stdin and is never stored.
assert len(token) >= 32, "no token"


def serve(c):
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send(data):
        try:
            c.sendall(data)
        except OSError:
            pass

    def close():
        try:
            c.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    c.settimeout(5)
    frames = session.frames(c.makefile("rb").read)
    kind, body = next(frames, (b"", b""))
    if kind != b"H" or not hmac.compare_digest(body, token):
        log("refused a client without the token")
        return
    c.settimeout(None)
    session.serve(frames, send, close)


def watch():  # The SSH session that started the server ended.
    while sys.stdin.readline():
        pass
    session.leave()


session.load()
threading.Thread(target=watch, daemon=True).start()
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", port))
s.listen(2)
log("listening on 127.0.0.1", port)
while True:
    c, _ = s.accept()
    try:
        serve(c)
    except Exception as e:
        log("client error", type(e).__name__)
    finally:
        c.close()
