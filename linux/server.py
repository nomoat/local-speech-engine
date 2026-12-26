"""Speech server for linux/client. Listens on 127.0.0.1 only and serves one authenticated client at a time.

The first frame must be H with the shared token. Later frames are one type byte, a little-endian
uint32 length and a payload: P R T F go to the streaming worker (see stream_worker.cpp),
S {"id", "hotwords"} opens the second pass on the audio since the last start, F also ends it,
K replaces a stuck second pass, N returns its payload to measure the round trip.
No audio or text is written to disk or to the log.
"""

import hmac, json, os, queue, socket, struct, subprocess, sys, threading, time
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
port = int(sys.argv[1])
token = sys.stdin.readline().strip().encode()  # The token arrives on stdin and is never stored.
assert len(token) >= 32, "no token"
env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG")} | {
    "ASR_THREADS": os.environ.get("ASR_THREADS", "4"),
    "NS_THREADS": os.environ.get("NS_THREADS", "8"),
    "GOMP_SPINCOUNT": "200000",
}


def log(*a):
    try:
        print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)
    except OSError:
        pass  # The SSH session is gone.


def frame(kind, body=b""):
    return kind + struct.pack("<I", len(body)) + body


def writer(p):
    """Frames wait here, so a process that does not read never blocks the client or the other process."""
    q = queue.SimpleQueue()

    def run():
        try:
            while (data := q.get()) is not None:
                p.stdin.write(data)
                p.stdin.flush()
            p.stdin.close()
        except (OSError, ValueError):
            pass

    threading.Thread(target=run, daemon=True).start()
    return q


class Second:
    """The loaded second pass. Restarts after a failure and never blocks the streaming text."""

    def __init__(self):
        self.sink = None
        self.session = 0
        self.start()

    def start(self):
        self.ready = False
        self.p = subprocess.Popen(
            [sys.executable, str(here / "second_pass.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env | {"OMP_PLACES": "{0}:%s" % env["NS_THREADS"], "OMP_PROC_BIND": "true"},
        )
        self.queue = writer(self.p)
        threading.Thread(target=self.read, args=(self.p,), daemon=True).start()

    def read(self, p):
        for line in p.stdout:
            m = json.loads(line)
            if m.get("ready"):
                self.ready = True
                log("second pass ready")
                continue
            session, m["id"] = divmod(m["id"], 1000000)
            sink = self.sink
            log("second", m.get("ms"), m.pop("detail", ""))
            if sink and session == self.session:
                sink(m)
        if self.p is p:
            log("second pass ended, restarting")
            self.sink and self.sink({"second": "down"})
            self.start()

    def send(self, data):
        self.queue.put(data)


second = Second()


def serve(c):
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    f = c.makefile("rb")
    lock = threading.Lock()

    def frames():
        while len(h := f.read(5)) == 5:
            kind, size = struct.unpack("<cI", h)
            if size > 4_000_000:
                return
            body = f.read(size)
            if len(body) < size:
                return
            yield kind, body

    def say(m):
        data = m if isinstance(m, bytes) else json.dumps(m, ensure_ascii=False).encode() + b"\n"
        try:
            with lock:
                c.sendall(data)
        except OSError:
            pass

    c.settimeout(5)
    it = frames()
    kind, body = next(it, (b"", b""))
    if kind != b"H" or not hmac.compare_digest(body, token):
        log("refused a client without the token")
        return
    c.settimeout(None)
    w = subprocess.Popen(
        [str(here / "stream-worker"), str(root / "assets/model")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env
        | {"OMP_PLACES": "{%s}:%s" % (env["NS_THREADS"], env["ASR_THREADS"]), "OMP_PROC_BIND": "true"},
    )
    w.stdout.readline()
    audio = writer(w)
    second.session += 1
    second.sink = say
    base = second.session * 1000000
    threading.Thread(target=lambda: [say(l) for l in w.stdout], daemon=True).start()
    say({"ready": True, "second": second.ready})
    log("client connected")
    spoken = bytearray()
    polishing = False
    try:
        for kind, body in it:
            if kind in b"PRTF":
                audio.put(frame(kind, body))
                if kind == b"P":
                    spoken += body
                    if polishing and second.p is worker:
                        second.send(frame(b"A", body))
                elif kind == b"F":
                    if polishing:
                        if second.p is not worker:
                            second.send(
                                opening + frame(b"A", bytes(spoken))
                            )  # A new process gets the whole sentence.
                        second.send(frame(b"E"))
                    polishing = False
                    spoken.clear()
                else:
                    keep = 2 * struct.unpack("<I", body)[0]
                    del spoken[: max(0, len(spoken) - keep)]
            elif kind == b"S":
                q = json.loads(body)
                q["id"] += base
                opening = frame(b"S", json.dumps(q).encode())
                worker = second.p
                polishing = True
                second.send(opening + frame(b"A", bytes(spoken)))
            elif kind == b"K":
                second.p.kill()
            elif kind == b"N":
                say({"pong": int(body)})
    except (OSError, ValueError, StopIteration):
        pass
    finally:
        if polishing:
            second.send(frame(b"C"))
        second.sink = None
        w.kill()
        w.wait()
        log("client left")


def leave():  # The SSH session that started the server ended.
    while sys.stdin.readline():
        pass
    second.p.kill()
    os.killpg(0, 9)


if os.getpgrp() != os.getpid():
    os.setpgrp()
threading.Thread(target=leave, daemon=True).start()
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
