"""Takes the place of nonstream/network.py on x86-64 Linux.

The features are a copy, because that module needs MLX to load. Keep both equal.
"""

import ctypes, math, os
from functools import lru_cache
from pathlib import Path
import numpy as np
from nonstream.resources import calibration

FRAME, HOP = 400, 160


@lru_cache(maxsize=1)
def _filters():
    values = np.fromfile(calibration(), dtype="<f4", count=160).astype(np.float64)
    low = math.log1p(20 / 700)
    step = (math.log1p(8000 / 700) - low) / 81
    centers = (np.log1p(np.arange(257) * 16000 / (512 * 700)) - low) / step
    filters = np.maximum(0, 1 - np.abs(centers[:, None] - np.arange(1, 81)))
    return np.hanning(FRAME) ** 0.85, filters, values[:80], values[80:]


def features(samples):
    window, bank, mean, invstd = _filters()
    frames = max(1, (len(samples) - FRAME) // HOP + 1)
    count = ((frames + 15) // 16) * 16
    samples = np.pad(samples.astype(np.float32), (0, count * HOP + FRAME - len(samples)))
    x = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP][:count]
    x = x - x.mean(axis=1, keepdims=True)
    x = np.concatenate((x[:, :1] * 0.03, x[:, 1:] - 0.97 * x[:, :-1]), axis=1)
    power = np.abs(np.fft.rfft(x * window, n=512)) ** 2
    fbank = np.log(np.maximum(power @ bank, np.finfo(np.float32).eps))
    return ((fbank - mean) * invstd).astype(np.float32)


C = ctypes
P = C.c_void_p
lib = C.CDLL(os.environ.get("ASR_BUILD", str(Path(__file__).parent)) + "/libnet.so")
lib.net_new.restype = P
lib.net_linear.argtypes = [P, C.c_char_p, C.c_int, C.c_int, P, P, P]
lib.net_array.argtypes = [P, C.c_char_p, P, C.c_size_t]
lib.net_generate.argtypes = [P, P, C.c_int, P, C.c_int, P, C.c_int, C.c_int, P]
lib.net_stats.argtypes = [P, P, P]


class Network:
    def __init__(self, weights):
        self.net = lib.net_new(int(os.environ.get("NS_THREADS", "8")))
        for k, v in weights.arrays.items():
            a = np.ascontiguousarray(v, dtype=np.float32)
            lib.net_array(self.net, k.encode(), a.ctypes.data, a.size)
        for k, p in weights.layers.items():
            t = np.ascontiguousarray(p.tiles)
            s = np.ascontiguousarray(p.scales.astype(np.float16), np.float32)
            b = np.ascontiguousarray(p.bias, np.float32)
            lib.net_linear(
                self.net,
                k.encode(),
                t.size * 2 // b.size,
                b.size,
                t.ctypes.data,
                s.ctypes.data,
                b.ctypes.data,
            )
        self.log = []

    def generate(self, samples, prefix, suffix, limit=256):
        f = np.ascontiguousarray(features(samples))
        p, s = np.array(prefix, np.int32), np.array(suffix, np.int32)
        out = np.zeros(limit, np.int32)
        n = lib.net_generate(
            self.net,
            f.ctypes.data,
            len(f),
            p.ctypes.data,
            len(p),
            s.ctypes.data,
            len(s),
            limit,
            out.ctypes.data,
        )
        if n == -2:
            raise ValueError("The hints and the audio exceed the decoder context")
        if n < 0:
            raise OverflowError("No end-of-sentence token within the model's decode limit")
        t, c = np.zeros(4), np.zeros(3, np.int32)
        lib.net_stats(self.net, t.ctypes.data, c.ctypes.data)
        self.log.append(
            {
                "audio": round(len(samples) / 16000, 2),
                "encode": round(float(t[0]), 1),
                "instruction": round(float(t[1]), 1),
                "prefill": round(float(t[2]), 1),
                "decode": round(float(t[3]), 1),
                "tokens": int(c[1]),
            }
        )
        return out[:n].tolist()
