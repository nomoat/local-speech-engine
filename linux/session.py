"""The two loaded recognizers and one client session. Shared by server.py (SSH) and cloud_run.py (Cloud Run).

Frames are one type byte, a little-endian uint32 length and a payload:
P R T F go to the streaming worker (see stream_worker.cpp), S {"id", "hotwords"} opens the second pass
on the audio since the last start, F also ends it, K replaces a stuck second pass, N returns its payload
to measure the round trip. Answers are JSON lines.
No audio or text is written to disk or to the log.
"""

import json, os, queue, struct, subprocess, sys, threading, time
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
kept = ("PATH", "HOME", "LANG", "OPENBLAS_NUM_THREADS", "LD_LIBRARY_PATH", "NS_DEVICE")
env = {k: v for k, v in os.environ.items() if k in kept or k.startswith(("NVIDIA_", "CUDA_"))} | {
    "ASR_THREADS": os.environ.get("ASR_THREADS", "4"),
    "NS_THREADS": os.environ.get("NS_THREADS", "8"),
    "GOMP_SPINCOUNT": os.environ.get("GOMP_SPINCOUNT", "200000"),
}


def build():
    """The build for this processor: one of the two in linux/bin, or the single one that linux/build.sh leaves here."""
    if not (here / "bin").is_dir():
        return here
    flags = set()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("flags"):
            flags = set(line.split())
            break
    wide = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl", "avx512_vnni"} <= flags
    return here / "bin" / ("avx512" if wide else "avx2")


def places(first, count):
    """Separate cores for each recognizer. ASR_PIN=0 leaves the choice to the system, for few cores."""
    if os.environ.get("ASR_PIN", "1") == "0":
        return {}
    return {"OMP_PLACES": "{%d}:%s" % (first, count), "OMP_PROC_BIND": "true"}


env["ASR_BUILD"] = str(build())


def log(*a):
    try:
        print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)
    except OSError:
        pass  # The SSH session is gone.


def frame(kind, body=b""):
    return kind + struct.pack("<I", len(body)) + body


def frames(read):
    """Complete frames from read(n), which returns fewer than n bytes only at the end."""
    while len(h := read(5)) == 5:
        kind, size = struct.unpack("<cI", h)
        if size > 4_000_000:
            return
        body = read(size)
        if len(body) < size:
            return
        yield kind, body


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


class Worker:
    """A recognizer process that stays loaded. A new one takes its place when it ends."""

    def __init__(self, name, command, extra):
        self.name, self.command, self.env = name, command, env | extra
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.start()

    def start(self):
        self.ready.clear()
        self.p = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=self.env)
        self.queue = writer(self.p)
        threading.Thread(target=self.read, args=(self.p,), daemon=True).start()

    def replace(self, p):
        with self.lock:
            if self.p is not p:
                return False
            self.queue.put(None)
            self.start()
        p.kill()
        return True

    def read(self, p):
        for line in p.stdout:
            m = json.loads(line)
            if m.get("ready"):
                self.ready.set()
                log(self.name, "loaded")
            elif self.p is p:
                self.receive(m, line)
        p.wait()
        if self.p is p and not self.ready.is_set():
            log(self.name, "could not load, code", p.returncode)
            leave(1)
        if self.replace(p):
            log(self.name, "ended, restarting")
            self.lost()

    def send(self, data):
        self.queue.put(data)


class Streaming(Worker):
    """The streaming text. `client` is the pair of functions that answers and closes the current client."""

    def __init__(self):
        self.client = self.next = None
        self.fresh = threading.Event()
        super().__init__(
            "streaming",
            [env["ASR_BUILD"] + "/stream-worker", str(root / "assets/model")],
            places(int(env["NS_THREADS"]), env["ASR_THREADS"]),
        )

    def open(self, say, close):
        """Starts again for a new client. What was left of the last one never reaches it."""
        for patience in (10, 60):
            p = self.p
            self.next = say, close
            self.fresh.clear()
            self.send(frame(b"Z"))
            if self.fresh.wait(patience):
                return True
            self.replace(p)
        return False

    def receive(self, m, line):
        if m.get("stream") == "fresh":
            self.client = self.next
            self.fresh.set()
        elif self.client:
            self.client[0](line)

    def lost(self):
        if self.client:
            self.client[1]()  # The client connects again and repeats the audio.


class Second(Worker):
    """The second pass. It gives way to the streaming text and never blocks it."""

    def __init__(self):
        self.sink = None
        self.session = 0
        super().__init__(
            "second pass",
            # On a GPU it needs little of the processor, but at once.
            [*(("nice", "-n", "5") if "NS_DEVICE" not in env else ()), sys.executable, str(here / "second_pass.py")],
            places(0, env["NS_THREADS"]),
        )

    def receive(self, m, line):
        session, m["id"] = divmod(m["id"], 1000000)
        log("second", m.get("ms"), m.pop("detail", ""))
        if self.sink and session == self.session:
            self.sink(m)

    def lost(self):
        if self.sink:
            self.sink({"second": "down"})


def leave(code=0):
    for w in (streaming, second):
        if w:
            w.p.kill()
    os._exit(code)


def serve(frames, send, close):
    """Runs one client. send(bytes) and close() may be called from any thread."""
    lock = threading.Lock()

    def say(m):
        data = m if isinstance(m, bytes) else json.dumps(m, ensure_ascii=False).encode() + b"\n"
        with lock:
            send(data)

    if not streaming.open(say, close):
        log("the streaming worker does not answer")
        return
    second.session += 1
    second.sink = say
    base = second.session * 1000000
    say({"ready": True, "second": second.ready.is_set()})
    log("client connected")
    spoken = bytearray()
    polishing = False
    worker = opening = None  # The process that got the current sentence, and how it began.
    try:
        for kind, body in frames:
            if kind in b"PRTF":
                streaming.send(frame(kind, body))
                if kind == b"P":
                    spoken += body
                    if polishing and second.p is worker:
                        second.send(frame(b"A", body))
                elif kind == b"F":
                    if polishing:
                        if second.p is not worker:  # A new process gets the whole sentence.
                            second.send(opening + frame(b"A", bytes(spoken)))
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
                if second.ready.is_set():  # One that still loads is not stuck.
                    second.p.kill()
            elif kind == b"N":
                say({"pong": int(body)})
    except (OSError, ValueError, StopIteration):
        pass
    finally:
        if polishing:
            second.send(frame(b"C"))
        second.sink = streaming.client = None
        log("client left")


streaming = second = None


def load():
    """Starts both recognizers. A process that cannot load its model ends the server."""
    global streaming, second
    log("processor build", Path(env["ASR_BUILD"]).name, "threads", env["ASR_THREADS"], env["NS_THREADS"])
    streaming = Streaming()
    second = Second()
