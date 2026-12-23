#!/usr/bin/env python3
"""Standalone NumPy inference for the VAD v4 network.

Input is mono 16 kHz signed 16-bit PCM. Each frame passes through an
84-band filterbank, convolution, max pooling, three recurrent layers and
a sigmoid head. Each stream retains its own recurrent state.
"""
from __future__ import annotations
import argparse
import json
import struct
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

# Model dimensions from weights/config.json
BANDS = 84
WIN = 320
HOP = 160
NFFT = 512
HIDDEN = 64
LAYERS = 3
FEPS = np.float32(1e-12)


def load_safetensors(path: Path):
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("not a safetensors file")
    hlen = struct.unpack_from("<Q", data, 0)[0]
    header = json.loads(data[8:8 + hlen])
    payload = data[8 + hlen:]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = payload[a:b]
        dt = np.dtype("<f4") if info["dtype"] == "F32" else np.dtype("<i8")
        tensors[name] = np.frombuffer(raw, dtype=dt).reshape(info["shape"]).copy()
    return tensors


def mel_filterbank(n_mels=BANDS, fmin=0.0, fmax=8000.0, nfft=NFFT, sr=16000):
    def mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    def imel(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = np.linspace(mel(fmin), mel(fmax), n_mels + 2)
    hz = imel(pts)
    bins = np.clip(np.floor((nfft + 1) * hz / sr).astype(int), 0, nfft // 2)
    w = np.zeros((n_mels, nfft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        l, c, r = bins[m], bins[m + 1], bins[m + 2]
        if l < c:
            for k in range(l, c):
                w[m, k] = (k - l) / (c - l)
        if c < r:
            for k in range(c, r):
                w[m, k] = (r - k) / (r - c)
        if l == c or c == r:
            if c < w.shape[1]:
                w[m, c] = 1.0
    return w


def features(pcm: np.ndarray, *, preemph=0.97, remove_mean=True, fmax=8000.0):
    """Compute 84-band log-mel features, one frame per 10 ms (hop 160)."""
    x = np.asarray(pcm, dtype=np.float64)
    if len(x) < WIN:
        return np.zeros((0, BANDS), dtype=np.float32)
    n = np.arange(WIN)
    window = ((0.5 - 0.5 * np.cos(2 * np.pi * n / (WIN - 1))) ** 0.85).astype(np.float64)
    bank = mel_filterbank(fmax=fmax)
    out = []
    for start in range(0, len(x) - WIN + 1, HOP):
        fr = x[start:start + WIN]
        if remove_mean:
            fr = fr - fr.mean()
        if preemph:
            fr = fr - preemph * np.concatenate([fr[:1], fr[:-1]])
        spec = np.fft.rfft(fr * window, n=NFFT)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float64)
        e = bank @ power
        out.append(np.log(np.maximum(e, 1e-12)))
    return np.asarray(out, dtype=np.float32)


class VadV4:
    def __init__(self, weights_dir: Path | None = None):
        w = load_safetensors((weights_dir or HERE / "weights") / "model.safetensors")
        self.conv_w = w["141"][:, 0, :, 0].astype(np.float32)  # [64,13]
        self.conv_b = w["142"].astype(np.float32)             # [64]
        self.bn1 = (w["1.batch_norm.weight"].astype(np.float32),
                    w["1.batch_norm.bias"].astype(np.float32),
                    w["1.batch_norm.running_mean"].astype(np.float32),
                    w["1.batch_norm.running_var"].astype(np.float32))
        self.bn2 = (w["2.batch_norm.weight"].astype(np.float32),
                    w["2.batch_norm.bias"].astype(np.float32),
                    w["2.batch_norm.running_mean"].astype(np.float32),
                    w["2.batch_norm.running_var"].astype(np.float32))
        self.fc_w = w["2.fc.weight"].astype(np.float32)
        self.fc_b = w["2.fc.bias"].astype(np.float32)
        self.lin_w = w["2.linear.weight"].astype(np.float32)
        self.lin_b = w["2.linear.bias"].astype(np.float32)
        self.lstm = []
        for base in (160, 180, 200):
            wih = w[str(base)].reshape(4 * HIDDEN, -1).astype(np.float32)
            whh = w[str(base + 1)].reshape(4 * HIDDEN, HIDDEN).astype(np.float32)
            b = w[str(base + 2)].reshape(-1).astype(np.float32)
            self.lstm.append((wih, whh, b[:4 * HIDDEN], b[4 * HIDDEN:]))
        self.reset()

    def reset(self):
        self.h = [np.zeros(HIDDEN, dtype=np.float32) for _ in range(LAYERS)]
        self.c = [np.zeros(HIDDEN, dtype=np.float32) for _ in range(LAYERS)]

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def step(self, feat: np.ndarray) -> float:
        # feat: [84], float32. Conv1 (13 freq taps) -> ReLU -> MaxPool(6,6)
        f = np.asarray(feat, dtype=np.float32).reshape(BANDS)
        windows = np.lib.stride_tricks.sliding_window_view(f, 13)
        y = self.conv_w @ windows.T + self.conv_b[:, None]  # [64,72]
        y = np.maximum(y, 0.0)
        y = y.reshape(64, 12, 6).max(axis=2).reshape(-1)    # [768]
        x = y
        for layer in range(LAYERS):
            wih, whh, b_ih, b_hh = self.lstm[layer]
            gates = x @ wih.T + self.h[layer] @ whh.T + b_ih + b_hh
            q = gates.reshape(4, HIDDEN)
            i, o, fgate, g = self._sigmoid(q[0]), self._sigmoid(q[1]), self._sigmoid(q[2]), np.tanh(q[3])
            self.c[layer] = fgate * self.c[layer] + i * g
            self.h[layer] = o * np.tanh(self.c[layer])
            x = self.h[layer]
        # BN1 -> Gemm(fc) -> BN2 -> ReLU -> Gemm(linear) -> Sigmoid
        w, b, m, v = self.bn1
        z = (x - m) * (w / np.sqrt(v + 1e-3)) + b
        z = z @ self.fc_w.T + self.fc_b
        w, b, m, v = self.bn2
        z = (z - m) * (w / np.sqrt(v + 1e-3)) + b
        z = np.maximum(z, 0.0)
        z = z @ self.lin_w.T + self.lin_b
        return float(self._sigmoid(z[0]))


def probabilities(pcm: np.ndarray, **feature_options) -> np.ndarray:
    model = VadV4()
    feats = features(pcm, **feature_options)
    return np.asarray([model.step(f) for f in feats], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pcm", help="16 kHz mono s16le raw PCM")
    ap.add_argument("--events", action="store_true", help="apply tools/vad_v4_scores.py smoothing")
    ap.add_argument("--weights", type=Path, default=None, help="directory containing model.safetensors")
    args = ap.parse_args()
    pcm = np.fromfile(args.pcm, dtype="<i2").astype(np.float32)
    if args.weights:
        model = VadV4(args.weights)
        feats = features(pcm)
        probs = np.asarray([model.step(f) for f in feats], dtype=np.float32)
    else:
        probs = probabilities(pcm)
    if args.events:
        sys.path.insert(0, str(HERE.parent / "tools"))
        from vad_v4_scores import Decisions, MAIN, TAIL
        dec = Decisions(MAIN)
        for p in probs:
            st = dec.push(float(p))
            if st:
                print(json.dumps({"scores_read": dec.count, "event": st}))
        if dec.active:
            print(json.dumps({"scores_read": dec.count, "event": "eof"}))
    else:
        for p in probs:
            print(f"{float(p):.6f}")


if __name__ == "__main__":
    main()
