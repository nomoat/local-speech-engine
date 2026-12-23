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

# Network and audio dimensions
BANDS = 84
WIN = 320
HOP = 160
NFFT = 512
HIDDEN = 64
LAYERS = 3
RATE = 16000

# Empirical calibration for the audio front end, not model metadata.
# Keep one absolute reference across chunks, including silence and quiet speech.
WINDOW = np.kaiser(WIN, beta=4.0)
REFERENCE_POWER = 10.0
POWER_FLOOR = 1e-7
DB_SCALE = 0.6
STATIONARY_FRAMES = 6
STATIONARY_RANGE = 0.075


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


def mel_filterbank(n_mels=BANDS, fmin=0.0, fmax=8000.0, nfft=NFFT, sr=RATE):
    """Area-normalized Slaney triangles evaluated at the actual FFT frequencies."""
    fmax = min(fmax, sr / 2)
    if not 0 <= fmin < fmax:
        raise ValueError("Expected 0 <= fmin < min(fmax, Nyquist)")

    def mel(hz):
        if hz < 1000:
            return hz * 0.015
        return 15 + 27 * np.log(hz / 1000) / np.log(6.4)

    points = np.linspace(mel(fmin), mel(fmax), n_mels + 2)
    hz = np.where(points < 15, points / 0.015, 1000 * 6.4 ** ((points - 15) / 27))
    # Do not round band edges to bin indices. Several low-frequency bands
    # are only slightly wider than one FFT bin on either side of the peak.
    delta = np.fft.rfftfreq(nfft, 1 / sr)[None, :] - hz[:, None]
    widths = np.diff(hz)
    up = delta[:-2] / widths[:-1, None]
    down = -delta[2:] / widths[1:, None]
    weights = np.maximum(0, np.minimum(up, down))
    weights *= (2 / (hz[2:] - hz[:-2]))[:, None]
    return weights.astype(np.float32)


DEFAULT_BANK = mel_filterbank()


class _Frontend:
    def __init__(self):
        self.pending = np.empty(0, dtype=np.int16)
        self.history = np.zeros((STATIONARY_FRAMES - 1, BANDS))

    def _suppress_stationary(self, energy):
        """Attenuate near-constant spectra, including tones with harmonics."""
        powers = np.concatenate((self.history, energy))
        self.history[:] = powers[-len(self.history):]
        recent = np.lib.stride_tricks.sliding_window_view(powers, STATIONARY_FRAMES, axis=0)
        # Compare the envelopes across all bands. A narrow but changing vowel
        # should pass through. Only the current and preceding frames are used.
        low = recent.min(axis=2).sum(axis=1)
        high = recent.max(axis=2).sum(axis=1)
        change = 1 - low / np.maximum(high, POWER_FLOOR)
        gain = np.clip(change / STATIONARY_RANGE - 1, 0, 1)
        return energy * gain[:, None]

    def process(self, pcm, *, preemph=0.0, remove_mean=False, fmax=8000.0):
        x = np.asarray(pcm)
        if x.ndim != 1:
            raise ValueError("Expected mono PCM as a one-dimensional array")
        if self.pending.size:
            x = np.concatenate((self.pending, x))
        if len(x) < WIN:
            self.pending = x.copy()
            return np.empty((0, BANDS), dtype=np.float32)
        bank = DEFAULT_BANK if fmax == RATE / 2 else mel_filterbank(fmax=fmax)
        frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]
        out = np.empty((len(frames), BANDS), dtype=np.float32)
        # Limit FFT scratch space for long recordings. No operation depends on
        # later frames or on the peak level of a whole recording.
        batch_size = 256
        for start in range(0, len(frames), batch_size):
            batch = slice(start, start + batch_size)
            fr = frames[batch].astype(np.float64) / 32768.0
            if remove_mean:
                fr -= fr.mean(axis=1, keepdims=True)
            if preemph:
                fr -= preemph * np.concatenate([fr[:, :1], fr[:, :-1]], axis=1)
            spectrum = np.fft.rfft(fr * WINDOW, n=NFFT)
            power = spectrum.real ** 2 + spectrum.imag ** 2
            energy = (power @ bank.T) / REFERENCE_POWER
            energy = self._suppress_stationary(energy)
            out[batch] = DB_SCALE * 10 * np.log10(np.maximum(energy, POWER_FLOOR))
        self.pending = x[len(frames) * HOP:].copy()
        return out


def features(pcm: np.ndarray, *, preemph=0.0, remove_mean=False, fmax=8000.0):
    """16 kHz mono samples in signed 16-bit units → one 84-band frame per hop."""
    return _Frontend().process(pcm, preemph=preemph, remove_mean=remove_mean, fmax=fmax)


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
        self._frontend = _Frontend()

    def process(self, pcm: np.ndarray, **feature_options) -> np.ndarray:
        """Score complete frames, retaining overlap and LSTM state for the next chunk."""
        frames = self._frontend.process(pcm, **feature_options)
        return np.fromiter((self.step(f) for f in frames), dtype=np.float32, count=len(frames))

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
    """Score an independent recording. For live audio, reuse VadV4.process()."""
    return VadV4().process(pcm, **feature_options)


def file_scores(path, weights_dir):
    model = VadV4(weights_dir)
    with open(path, "rb") as source:
        while chunk := source.read(2 * HOP * 32):
            yield from model.process(np.frombuffer(chunk, dtype="<i2"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pcm", help="16 kHz mono s16le raw PCM")
    ap.add_argument("--events", action="store_true", help="apply tools/vad_v4_scores.py smoothing")
    ap.add_argument("--weights", type=Path, default=None, help="directory containing model.safetensors")
    args = ap.parse_args()
    probs = file_scores(args.pcm, args.weights)
    if args.events:
        sys.path.insert(0, str(HERE.parent / "tools"))
        from vad_v4_scores import events
        for event in events(probs):
            print(json.dumps(event), flush=True)
    else:
        for p in probs:
            print(f"{float(p):.6f}")


if __name__ == "__main__":
    main()
