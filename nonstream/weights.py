"""Map the second-pass Metal shards by tensor allocation order."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .resources import WEIGHTS, verify_weights

LAYERS = 29
ACOUSTIC_LAYERS = 24
HIDDEN = 1536
CHANNELS = 1024
VOCAB = 155136
# Last byte used by named tensors, exclusive. The remaining space in shard
# 14 includes a 96 × 96 attention mask for a different execution mode.
ENDS = (67108704, 67108608, 67108512, 67108160, 67108416, 67108512,
        67108864, 67108864, 67107328, 67108864, 67107328, 67108416,
        67108448, 67108416, 57671904, 119144448)


@dataclass(frozen=True)
class Projection:
    """4-bit weights in groups of four output channels by four inputs."""
    tiles: np.ndarray
    scales: np.ndarray
    bias: np.ndarray


class Weights:
    def __init__(self, directory: Path = WEIGHTS):
        paths = verify_weights(directory)
        self.shards = [np.memmap(p, dtype=np.uint8, mode="r") for p in paths]
        self.ends = [0] * len(paths)
        self.locations = {}
        self.layers = {}
        self.arrays = {}
        self._decoder()
        self._encoder()
        self._linear("logit", HIDDEN, VOCAB)
        self._positions("enc", 8192)
        if tuple(self.ends) != ENDS:
            raise ValueError("Metal tensor allocation does not match the supported cache")

    def _take(self, name, count, dtype="<f4"):
        """Allocate in the smallest free space that fits, with 32-byte alignment."""
        size = count * np.dtype(dtype).itemsize
        aligned = (size + 31) & ~31
        free = [len(d) - end for d, end in zip(self.shards, self.ends)]
        options = [(room, i) for i, room in enumerate(free) if room >= aligned]
        if not options or name in self.locations:
            raise ValueError(f"Invalid Metal allocation at {name}")
        _, i = min(options)
        start = self.ends[i]
        self.ends[i] += aligned
        self.locations[name] = i, start, size
        return self.shards[i][start:start + size].view(dtype)

    def _norm(self, name, width):
        for suffix in (".weight", ".bias"):
            self.arrays[name + suffix] = self._take(name + suffix, width)

    def _positions(self, name, rows):
        for suffix in (".cos", ".sin"):
            key = name + suffix
            self.arrays[key] = self._take(key, rows * 64, "<f2").reshape(rows, 64)

    def _linear(self, name, inputs, outputs):
        bias = self._take(name + ".bias", outputs, "<f2")
        q = self._take(name + ".weight", inputs * outputs // 2, "u1")
        # Every output group stores 4 half scales followed by 4 half zero
        # offsets. A shared float coefficient follows the last group.
        raw = self._take(name + ".scale", 4 * outputs + 4, "u1")
        pairs = raw[:-4].view("<f2").reshape(-1, 8)
        coefficient = raw[-4:].view("<f4")[0]
        if (not np.isfinite(coefficient) or coefficient <= 0 or
                pairs[:, :4].max() != 1000 or pairs[:, :4].min() <= 0 or
                pairs[:, 4:].any() or not np.isfinite(bias).all()):
            raise ValueError(f"Inconsistent projection at {name}")
        scales = pairs[:, :4].reshape(-1).astype(np.float32) / coefficient
        tiles = q.reshape(outputs // 4, inputs // 4, 4, 2)
        self.layers[name] = Projection(tiles, scales, bias)

    def _decoder(self):
        for i in range(LAYERS):
            p = f"dec.{i}."
            self._norm(p + "ln1", HIDDEN)
            self._linear(p + "qkv", HIDDEN, 2048)
            self._norm(p + "qn", 128)
            self._norm(p + "kn", 128)
            self._linear(p + "o", HIDDEN, HIDDEN)
            self._norm(p + "ln2", HIDDEN)
            self._linear(p + "up", HIDDEN, 2 * 8960)
            self._linear(p + "down", 8960, HIDDEN)
        self._norm("final", HIDDEN)

    def _encoder(self):
        for i, inputs in ((1, 4), (2, 256)):
            p = f"conv{i}."
            self.arrays[p + "bias"] = self._take(p + "bias", 256, "<f2")
            raw = self._take(p + "weight", 256 * inputs * 9, "<f2")
            # OC4, IC4, height, width, output lane, input lane -> OHWI.
            w = raw.reshape(64, inputs // 4, 3, 3, 4, 4).transpose(0, 4, 2, 3, 1, 5)
            self.arrays[p + "weight"] = w.reshape(256, 3, 3, inputs)[..., :1 if i == 1 else inputs]
        self._linear("cin", 256 * 20, CHANNELS)
        # The allocation order interleaves the two networks. The longer
        # rotary table is used by the text decoder.
        self._positions("dec", 40960)

        for i in range(ACOUSTIC_LAYERS):
            p = f"enc.{i}."
            self._norm(p + "n1", CHANNELS)
            self._linear(p + "ff1", CHANNELS, 4096)
            self._linear(p + "ff2", 4096, CHANNELS)
            self._norm(p + "n2", CHANNELS)
            self._linear(p + "qkv", CHANNELS, 3 * CHANNELS)
            self._linear(p + "o", CHANNELS, CHANNELS)
            self._norm(p + "n3", CHANNELS)
            self._linear(p + "gate", CHANNELS, 2 * CHANNELS)
            self.arrays[p + "dw.bias"] = self._take(p + "dw.bias", CHANNELS, "<f2")
            kernel = self._take(p + "dw.weight", 5 * CHANNELS, "<f2")
            self.arrays[p + "dw.weight"] = kernel.reshape(-1, 5, 4).transpose(1, 0, 2).reshape(5, CHANNELS)
            self._norm(p + "nn", CHANNELS)
            self._linear(p + "out", CHANNELS, CHANNELS)
            self._norm(p + "n4", CHANNELS)
            self._linear(p + "ff3", CHANNELS, 4096)
            self._linear(p + "ff4", 4096, CHANNELS)
            self._norm(p + "n5", CHANNELS)
        self._norm("enc.final", CHANNELS)
        self._linear("proj", 4 * CHANNELS, HIDDEN)
