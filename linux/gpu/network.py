"""Takes the place of nonstream/network.py on an NVIDIA GPU. NS_DEVICE=cuda selects it.

The same 4-bit weights. The encoder and the first decoder step run in PyTorch with the weights unpacked to
16-bit float. decoder.cu does one token at a time on the packed weights. There is no fallback to the processor:
without the GPU this module does not load, and an error ends the request.
"""

import ctypes, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nonstream.resources import calibration
from nonstream.weights import ACOUSTIC_LAYERS, CHANNELS, HIDDEN, LAYERS

FRAME, HOP, CAP = 400, 160, 4096
BLOCK = 96  # Encoder steps. Each block sees itself and the blocks before it.
GPU = torch.device(os.environ.get("NS_DEVICE", "cuda"))


class Features:
    """features() of nonstream/network.py."""

    def __init__(self, device):
        values = np.fromfile(calibration(), dtype="<f4", count=160).astype(np.float64)
        low = math.log1p(20 / 700)
        step = (math.log1p(8000 / 700) - low) / 81
        centers = (np.log1p(np.arange(257) * 16000 / (512 * 700)) - low) / step
        filters = np.maximum(0, 1 - np.abs(centers[:, None] - np.arange(1, 81)))
        put = lambda a: torch.from_numpy(a).to(device)
        self.device, self.window, self.bank = device, put(np.hanning(FRAME) ** 0.85), put(filters)
        self.mean, self.invstd = put(values[:80].copy()), put(values[80:].copy())

    def __call__(self, samples):
        frames = max(1, (len(samples) - FRAME) // HOP + 1)
        count = ((frames + 15) // 16) * 16
        x = torch.from_numpy(np.array(samples, np.float32)).to(self.device)
        x = F.pad(x, (0, count * HOP + FRAME - len(samples))).unfold(0, FRAME, HOP)[:count]
        x = x - x.mean(dim=1, keepdim=True)
        x = torch.cat((x[:, :1] * 0.03, x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        power = torch.fft.rfft(x * self.window, n=512).abs() ** 2
        fbank = torch.log((power @ self.bank).clamp_min(float(np.finfo(np.float32).eps)))
        return ((fbank - self.mean) * self.invstd).float()


class Linear:
    """Packed: [out][in / 2] bytes, the first input in the low half. Dense: 16-bit float."""

    def __init__(self, p, packed, dense):
        out = p.bias.size
        t = torch.from_numpy(np.array(p.tiles)).to(GPU)
        t = t.permute(0, 2, 1, 3).reshape(out, -1)
        t = (t >> 4) | (t << 4)
        self.scale = torch.from_numpy(p.scales.astype(np.float16).astype(np.float32)).to(GPU)
        self.bias = torch.from_numpy(p.bias.astype(np.float32)).to(GPU)
        self.dense = (self.unpack(t) * self.scale[:, None]).half() if dense else None
        self.packed = t.contiguous() if packed else None

    @staticmethod
    def unpack(t):
        return torch.stack((t & 15, t >> 4), dim=-1).flatten(-2).float() - 8

    def __call__(self, x):
        return F.linear(x.half(), self.dense).float() + self.bias

    def rows(self, ids):
        return self.unpack(self.packed[ids]) * self.scale[ids][:, None]


def rotate(z, cos, sin):
    a, b = z.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Network:
    def __init__(self, weights):
        if GPU.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")
        with torch.inference_mode():
            self.a = {k: torch.from_numpy(np.array(v, np.float32)).to(GPU) for k, v in weights.arrays.items()}
            for k in ("conv1", "conv2"):
                self.a[k + ".weight"] = self.a[k + ".weight"].permute(0, 3, 1, 2).half().contiguous()
                self.a[k + ".bias"] = self.a[k + ".bias"].half()
            self.l = {
                k: Linear(p, packed=k.startswith("dec.") or k == "logit", dense=k != "logit")
                for k, p in weights.layers.items()
            }
            self.keys = torch.zeros(LAYERS, 2, CAP, 128, device=GPU)
            self.values = torch.zeros_like(self.keys)
            self.features = Features(GPU if GPU.type == "cuda" else torch.device("cpu"))
        self.prefix = None
        self.log = []
        self.decoder = self._decoder() if GPU.type == "cuda" else None

    def _decoder(self):
        self.lib = lib = ctypes.CDLL(str(Path(__file__).parent / "libdecoder.so"))
        lib.decoder_new.restype = ctypes.c_void_p
        lib.decoder_run.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 2
        three = lambda k: [self.l[k].packed, self.l[k].scale, self.l[k].bias]
        t = []
        for i in range(LAYERS):
            p = f"dec.{i}."
            t += [self.a[p + n + ".weight"] for n in ("ln1", "qn", "kn", "ln2")]
            t += [x for n in ("qkv", "o", "up", "down") for x in three(p + n)]
        t += [self.a["final.weight"], *three("logit"), self.a["dec.cos"], self.a["dec.sin"], self.keys, self.values]
        assert all(x.is_contiguous() for x in t)
        decoder = lib.decoder_new((ctypes.c_void_p * len(t))(*(x.data_ptr() for x in t)))
        if not decoder:
            raise RuntimeError("the CUDA decoder could not start")
        return decoder

    def _norm(self, key, x):
        return F.layer_norm(x, x.shape[-1:], self.a[key + ".weight"], self.a[key + ".bias"], 1e-5)

    def encode(self, samples):
        x = self.features(samples).to(GPU)[None, None].half()
        for k in ("conv1", "conv2"):
            x = F.conv2d(x, self.a[k + ".weight"], self.a[k + ".bias"], stride=2, padding=1).relu()
        x = self.l["cin"](x.permute(0, 2, 1, 3).reshape(-1, 256 * 20))
        n = len(x)
        cos, sin = self.a["enc.cos"][:n], self.a["enc.sin"][:n]
        mask = None
        if n > BLOCK:
            b = torch.arange(n, device=GPU) // BLOCK
            mask = b[:, None] >= b[None, :]
        gelu = lambda v: F.gelu(v, approximate="tanh")
        for i in range(ACOUSTIC_LAYERS):
            p = f"enc.{i}."
            x = x + self.l[p + "ff2"](gelu(self.l[p + "ff1"](self._norm(p + "n1", x))))
            q, k, v = self.l[p + "qkv"](self._norm(p + "n2", x)).view(n, 3, 8, 128).permute(1, 2, 0, 3)
            y = F.scaled_dot_product_attention(
                rotate(q, cos, sin)[None], rotate(k, cos, sin)[None], v[None], attn_mask=mask
            )[0]
            x = x + self.l[p + "o"](y.transpose(0, 1).reshape(n, CHANNELS))
            y = F.glu(self.l[p + "gate"](self._norm(p + "n3", x)), dim=-1)
            taps = self.a[p + "dw.weight"].t()[:, None]
            y = F.conv1d(y.t()[None], taps, self.a[p + "dw.bias"], padding=2, groups=CHANNELS)[0].t()
            x = x + self.l[p + "out"](gelu(self._norm(p + "nn", y)))
            x = x + self.l[p + "ff4"](gelu(self.l[p + "ff3"](self._norm(p + "n4", x))))
            x = self._norm(p + "n5", x)
        return self.l["proj"](self._norm("enc.final", x).reshape(-1, 4 * CHANNELS))

    def _rms(self, key, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.a[key + ".weight"]

    def step(self, x, at):
        """Reads the rows of x from position `at` on. Returns the output of the last layer for the last row."""
        n = len(x)
        cos, sin = self.a["dec.cos"][at : at + n], self.a["dec.sin"][at : at + n]
        mask = torch.ones(n, at + n, dtype=torch.bool, device=GPU).tril(at)
        for i in range(LAYERS):
            p = f"dec.{i}."
            q, k, v = self.l[p + "qkv"](self._rms(p + "ln1", x)).split((HIDDEN, 256, 256), dim=-1)
            q = rotate(self._rms(p + "qn", q.view(n, 12, 128).transpose(0, 1)), cos, sin)
            k = rotate(self._rms(p + "kn", k.view(n, 2, 128).transpose(0, 1)), cos, sin)
            self.keys[i, :, at : at + n] = k
            self.values[i, :, at : at + n] = v.view(n, 2, 128).transpose(0, 1)
            k, v = (z[i, :, None, : at + n].expand(-1, 6, -1, -1) for z in (self.keys, self.values))
            y = F.scaled_dot_product_attention(q.view(2, 6, n, 128), k, v, attn_mask=mask)
            x = x + self.l[p + "o"](y.reshape(12, n, 128).transpose(0, 1).reshape(n, HIDDEN))
            g, u = self.l[p + "up"](self._rms(p + "ln2", x)).chunk(2, dim=-1)
            x = x + self.l[p + "down"](torch.sigmoid(g) * g * u)
        return x[-1]

    def warm(self):
        """The first use of each audio length is slow. Pay for it before the first client."""
        noise = np.random.default_rng(0)
        for seconds in (1, 2, 4, 6, 8, 10, 12, 15, 18.5):
            try:
                self.generate(noise.normal(0, 300, int(seconds * 16000)), [1] * 24, [1] * 8, 8)
            except OverflowError:
                pass

    @torch.inference_mode()
    def generate(self, samples, prefix, suffix, limit=256):
        began = time.perf_counter()
        mark = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        mark[0].record()
        audio = self.encode(samples)
        mark[1].record()
        table, at = self.l["logit"], len(prefix)
        # Keys and values of the fixed instruction do not depend on the audio. Keep them between sentences.
        if self.prefix != prefix:
            self.prefix = None
            self.step(table.rows(torch.tensor(prefix, device=GPU)), 0)
            self.prefix = list(prefix)
        x = torch.cat((audio, table.rows(torch.tensor(suffix, device=GPU))))
        if at + len(x) + limit >= CAP:
            raise ValueError("The hints and the audio exceed the decoder context")
        last = self.step(x, at).contiguous()
        mark[2].record()
        launched = time.perf_counter()
        out, first = np.zeros(limit, np.int32), ctypes.c_double()
        n = self.lib.decoder_run(
            self.decoder, last.data_ptr(), at + len(x), limit, out.ctypes.data, ctypes.addressof(first)
        )
        ended = time.perf_counter()
        if n == -2:
            raise RuntimeError("CUDA error in the decoder")
        ms = lambda s: round(s * 1000, 1)
        self.log.append(
            {
                "audio": round(len(samples) / 16000, 2),
                "encode": round(mark[0].elapsed_time(mark[1]), 1),
                "prefill": round(mark[1].elapsed_time(mark[2]), 1),
                "first": ms(launched - began + first.value / 1000),
                "decode": ms(ended - launched - first.value / 1000),
                "tokens": n,
                "device": "cuda",
            }
        )
        if n < 0:
            raise OverflowError("No end-of-sentence token within the model's decode limit")
        return out[:n].tolist()


def describe():
    """One line for the log: the hardware and the libraries that do the work."""
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return (
        f"{p.name}, {p.total_memory / 2**30:.1f} GiB, compute capability {p.major}.{p.minor}, PyTorch"
        f" {torch.__version__}, CUDA {torch.version.cuda}, {(total - free) / 2**30:.1f} GiB in use"
    )
