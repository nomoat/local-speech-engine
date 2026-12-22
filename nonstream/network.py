"""Local second-pass speech inference. No streaming recognizer calls."""
from functools import lru_cache
import math

import mlx.core as mx
import numpy as np

from .resources import calibration
from .weights import ACOUSTIC_LAYERS, CHANNELS, HIDDEN, LAYERS, Projection, Weights

FRAME = 400
HOP = 160
ENCODER_BLOCK = 384 // 4
GROUP = 128
EOS = 2


@lru_cache(maxsize=1)
def _filters():
    # Both recognizers share the first 160 calibration values.
    values = np.fromfile(calibration(), dtype="<f4", count=160).astype(np.float64)
    low = math.log1p(20 / 700)
    step = (math.log1p(8000 / 700) - low) / 81
    centers = (np.log1p(np.arange(257) * 16000 / (512 * 700)) - low) / step
    filters = np.maximum(0, 1 - np.abs(centers[:, None] - np.arange(1, 81)))
    return np.hanning(FRAME) ** .85, filters, values[:80], values[80:]


def features(samples):
    window, bank, mean, invstd = _filters()
    frames = max(1, (len(samples) - FRAME) // HOP + 1)
    # One audio embedding covers 16 feature frames. No 960 ms streaming drain.
    count = ((frames + 15) // 16) * 16
    samples = np.pad(samples.astype(np.float32), (0, count * HOP + FRAME - len(samples)))
    x = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP][:count]
    x = x - x.mean(axis=1, keepdims=True)
    x = np.concatenate((x[:, :1] * .03, x[:, 1:] - .97 * x[:, :-1]), axis=1)
    power = np.abs(np.fft.rfft(x * window, n=512)) ** 2
    fbank = np.log(np.maximum(power @ bank, np.finfo(np.float32).eps))
    return mx.array(((fbank - mean) * invstd).astype(np.float32))


class Linear:
    """Operate on 4-bit codes throughout. Only gather requested embedding rows."""

    def __init__(self, projection: Projection):
        # A uint16 holds four inputs of one output lane. Transpose the
        # 4 × 4 tiles on device, then swap the two nibbles of every byte.
        # Neither operation changes the quantized values.
        outputs = projection.bias.size
        tiles = mx.array(projection.tiles.view("<u2").reshape(outputs // 4, -1, 4))
        packed = mx.contiguous(tiles.transpose(0, 2, 1)).view(mx.uint32).reshape(outputs, -1)
        mask = 0x0f0f0f0f
        self.weight = ((packed >> 4) & mask) | ((packed & mask) << 4)
        scale = mx.array(projection.scales.astype(np.float16))[:, None]
        groups = self.weight.shape[1] * 8 // GROUP
        self.scale = mx.broadcast_to(scale, (scale.shape[0], groups))
        self.zero = -8 * self.scale
        self.bias = mx.array(projection.bias) if projection.bias.any() else None

    def __call__(self, x):
        out = mx.quantized_matmul(x.astype(mx.float16), self.weight, self.scale, self.zero,
                                  transpose=True, group_size=GROUP, bits=4)
        return out if self.bias is None else out + self.bias

    def rows(self, ids):
        idx = mx.array(ids, dtype=mx.int32)
        return mx.dequantize(self.weight[idx], self.scale[idx], self.zero[idx],
                             group_size=GROUP, bits=4).astype(mx.float32)


def gelu(x):
    return x * .5 * (1 + mx.tanh(.79788456 * (x + .044715 * x * x * x)))


def _rotate(z, cos, sin):
    a, b = mx.split(z, 2, axis=-1)
    return mx.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


class Network:
    def __init__(self, weights: Weights):
        self.arrays = {k: mx.array(np.ascontiguousarray(v)) for k, v in weights.arrays.items()}
        # Materialize by batches so lazy operations do not retain a second
        # full copy of the 4-bit model during startup.
        self.linear = {}
        batch = []
        size = 0
        for key, layer in weights.layers.items():
            self.linear[key] = Linear(layer)
            batch.append(self.linear[key].weight)
            size += layer.tiles.nbytes
            if size >= 64 << 20:
                mx.async_eval(batch)
                batch, size = [], 0
        mx.eval([layer.weight for layer in self.linear.values()])

    def _norm(self, key, x):
        return mx.fast.layer_norm(x.astype(mx.float32), self.arrays[key + ".weight"],
                                  self.arrays[key + ".bias"], 1e-5).astype(mx.float16)

    def _attention(self, key, x, cos, sin, mask):
        length = len(x)

        qkv = self.linear[key + "qkv"](x)
        q, k, v = [z.reshape(1, length, 8, 128).transpose(0, 2, 1, 3)
                   for z in mx.split(qkv, 3, axis=-1)]
        result = mx.fast.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v,
                                                     scale=128 ** -.5, mask=mask)
        return self.linear[key + "o"](result.transpose(0, 2, 1, 3).reshape(length, CHANNELS))

    def _convolve(self, key, x):
        a, b = mx.split(self.linear[key + "gate"](x), 2, axis=-1)
        padded = mx.pad(a * mx.sigmoid(b), [(2, 2), (0, 0)])
        taps = self.arrays[key + "dw.weight"]
        filtered = sum(padded[t:t + len(x)] * taps[t] for t in range(5))
        normalized = self._norm(key + "nn", filtered + self.arrays[key + "dw.bias"])
        return self.linear[key + "out"](gelu(normalized))

    def encode(self, samples):
        """Return one sequence of audio embeddings for a complete utterance."""
        x = features(samples).reshape(1, -1, 80, 1)
        for key in ("conv1", "conv2"):
            x = mx.conv2d(x.astype(mx.float16), self.arrays[key + ".weight"], stride=2, padding=1)
            x = mx.maximum(x + self.arrays[key + ".bias"], 0)
        x = self.linear["cin"](x.transpose(0, 1, 3, 2).reshape(-1, 256 * 20))
        cos, sin = self.arrays["enc.cos"][:len(x)], self.arrays["enc.sin"][:len(x)]
        mask = None
        if len(x) > ENCODER_BLOCK:
            block = mx.arange(len(x)) // ENCODER_BLOCK
            mask = block[:, None] >= block[None, :]

        for i in range(ACOUSTIC_LAYERS):
            p = f"enc.{i}."
            x = x + self.linear[p + "ff2"](gelu(self.linear[p + "ff1"](self._norm(p + "n1", x))))
            x = x + self._attention(p, self._norm(p + "n2", x), cos, sin, mask)
            x = x + self._convolve(p, self._norm(p + "n3", x))
            x = x + self.linear[p + "ff4"](gelu(self.linear[p + "ff3"](self._norm(p + "n4", x))))
            x = self._norm(p + "n5", x)
        x = self._norm("enc.final", x).reshape(-1, 4 * CHANNELS)
        return self.linear["proj"](x).astype(mx.float32)

    def _rms(self, key, x):
        return mx.fast.rms_norm(x.astype(mx.float32), self.arrays[key + ".weight"],
                                1e-6).astype(mx.float16)

    def _decode_step(self, inputs, history):
        """Prefill once, then append one token to each layer's key/value cache."""
        length = inputs.shape[0]
        x = inputs.reshape(1, length, HIDDEN)
        offset = history[0][0].shape[-2] if history else 0

        cos = self.arrays["dec.cos"][offset:offset + length]
        sin = self.arrays["dec.sin"][offset:offset + length]

        for i in range(LAYERS):
            p = f"dec.{i}."
            # 12 attention heads share two groups of keys and values.
            qkv = self.linear[p + "qkv"](self._rms(p + "ln1", x))
            q, k, v = [z.reshape(1, length, -1, 128).transpose(0, 2, 1, 3)
                       for z in mx.split(qkv, [HIDDEN, HIDDEN + 256], axis=-1)]
            q = _rotate(self._rms(p + "qn", q), cos, sin)
            k = _rotate(self._rms(p + "kn", k), cos, sin)
            if offset:
                prev_k, prev_v = history[i]
                k = mx.concatenate((prev_k, k), axis=-2)
                v = mx.concatenate((prev_v, v), axis=-2)
                history[i] = (k, v)
            else:
                history.append((k, v))
            attention = mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -.5,
                                                            mask="causal")
            out = attention.transpose(0, 2, 1, 3).reshape(1, length, HIDDEN)
            x = x + self.linear[p + "o"](out).astype(mx.float32)
            up = self.linear[p + "up"](self._rms(p + "ln2", x))
            gate, values = mx.split(up, 2, axis=-1)
            x = x + self.linear[p + "down"](mx.sigmoid(gate) * gate * values).astype(mx.float32)
        return self.linear["logit"](self._rms("final", x[:, -1]))

    def generate(self, samples, prefix, suffix, limit=256):
        audio = self.encode(samples)
        table = self.linear["logit"]
        inputs = mx.concatenate((table.rows(prefix), audio, table.rows(suffix)))
        history, result = [], []
        for _ in range(limit):
            token = int(mx.argmax(self._decode_step(inputs, history)).item())
            if token == EOS:
                return result
            result.append(token)
            inputs = table.rows([token])
        raise OverflowError("No end-of-sentence token within the model's decode limit")
