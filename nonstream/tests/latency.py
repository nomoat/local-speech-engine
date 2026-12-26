"""Time the second (non-streaming) recognition pass for one sentence at a time.

Run from the repository root:
    PYTHONPATH=$PWD HF_HUB_OFFLINE=1 nonstream/.venv/bin/python -P nonstream/tests/latency.py
"""
import json
import os, resource, statistics, sys, time
from pathlib import Path
import numpy as np

t0 = time.perf_counter()
import mlx.core as mx
from nonstream.recognizer import Recognizer
from nonstream import network as netmod
t_import = time.perf_counter() - t0
t0 = time.perf_counter()
model = Recognizer()
t_load = time.perf_counter() - t0
net = model.network
EOS = netmod.EOS

samples = [Path(f"assets/samples/public_0{i}.pcm").read_bytes() for i in (1, 2, 3)]
expected = [json.loads(Path(f"assets/samples/public_0{i}.expected.json").read_text()).strip() for i in (1, 2, 3)]
gap = b"\0" * (int(0.25 * 16000) * 2)
cases = [[2], [0], [0, 1], [0, 1, 2], [0, 1, 2, 0], [0, 1, 2, 0, 1]]
names = ["\u5f20\u73ca", "\u674e\u601d\u9f50", "\u738b\u6893\u6db5", "\u8d75\u4e00\u9e23", "\u9648\u53ef\u6b23", "\u5e94\u8bfa", "\u676d\u5dde", "\u82cf\u5dde\u5de5\u4e1a\u56ed", "\u5bd2\u6b66\u7eaa", "\u98de\u6868"]
many = []
while len("\u3001".join(many + [names[len(many) % len(names)] + str(len(many))])) <= 200:
    many.append(names[len(many) % len(names)] + str(len(many)))
hot = {"no hotwords": [], "10 hotwords": names, "200 chars of hotwords": many}

def bare(text):
    return "".join(c for c in text if c not in "\uff0c\u3002\uff01\uff1f\u3001,.!? ")

def staged(pcm, words):
    prefix, suffix = model._prompt(words)
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    t = time.perf_counter()
    audio = net.encode(x)
    mx.eval(audio)
    enc = time.perf_counter() - t
    table = net.linear["logit"]
    inputs = mx.concatenate((table.rows(prefix), audio, table.rows(suffix)))
    context = inputs.shape[0]
    history, out, first = [], [], None
    t = time.perf_counter()
    for _ in range(256):
        token = int(mx.argmax(net._decode_step(inputs, history)).item())
        if first is None:
            first = time.perf_counter() - t
        if token == EOS:
            break
        out.append(token)
        inputs = table.rows([token])
    dec = time.perf_counter() - t
    return enc, first, dec, len(out), context, len(prefix) + len(suffix)

print(f"load average {os.getloadavg()[0]:.1f} | import {t_import:.2f} s | load weights {t_load:.2f} s")
first_pcm = samples[0]
t = time.perf_counter()
text = model.transcribe(first_pcm)
print(f"first sentence after start (4.1 s audio): {time.perf_counter() - t:.2f} s -> {text}")

print("\naudio  | hotwords               | median  min   max  (s) | x real time | chars")
rows = []
for order in cases:
    pcm = gap.join(samples[i] for i in order)
    seconds = len(pcm) / 32000
    want = "".join(expected[i] for i in order)
    for label, words in hot.items():
        if label != "no hotwords" and len(order) not in (1, 3, 5):
            continue
        model.transcribe(pcm, hotwords=words)
        times = []
        for _ in range(5):
            t = time.perf_counter()
            text = model.transcribe(pcm, hotwords=words)
            times.append(time.perf_counter() - t)
        plain = bare(text)
        ok = "ok" if plain == bare(want) else "DIFF"
        med = statistics.median(times)
        rows.append((seconds, label, med))
        print(f"{seconds:5.1f}s | {label:22s} | {med:5.2f} {min(times):5.2f} {max(times):5.2f}     | {seconds / med:6.1f}x     | {len(plain):3d} {ok}")
        if ok != "ok":
            print("   got:", text)

print("\nstages for one sentence (seconds): encode | prefill + first token | all tokens | tokens | context length (prompt part)")
for order in ([0], [0, 1, 2], [0, 1, 2, 0, 1]):
    pcm = gap.join(samples[i] for i in order)
    for label in ("no hotwords", "200 chars of hotwords"):
        staged(pcm, hot[label])
        enc, first, dec, n, context, prompt = staged(pcm, hot[label])
        per = (dec - first) / max(n, 1) * 1000
        print(f"{len(pcm) / 32000:5.1f}s {label:22s} | {enc:5.3f} | {first:5.3f} | {dec:5.3f} | {n:3d} ({per:4.1f} ms each) | {context} ({prompt})")

peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
active = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
print(f"\nGPU memory: active {active() / 2**20:.0f} MiB, peak {peak() / 2**20:.0f} MiB | process peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MiB")
print(f"load average at end {os.getloadavg()[0]:.1f}")
