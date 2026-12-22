"""Export named FP32 tensors for the streaming ASR graph.
Run setup first to install the CPU shards, calibration and vocabulary.
"""
import argparse
import base64
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

CACHE = "cpu"
END = [67106944, 67106688, 67107712, 67106496, 66935744]


def constants(path, name):
    body = re.search(r"\b" + name + r"\b[^;]*?=([^;]+);", path.read_text()).group(1)
    return np.array([float(x) for x in re.findall(r"([-+0-9.eE]+)f\b", body)], dtype="<f4")


def save_safetensors(path, tensors):
    """Write the standard little-endian Safetensors format using a contiguous data section."""
    header = {"__metadata__": {"format": "pt", "model_type": "streaming_asr", "dtype": "float32"}}
    offset = 0
    for key, data in tensors.items():
        if key in header or data.dtype != np.dtype("<f4") or not data.flags.c_contiguous:
            raise ValueError(key)
        header[key] = {"dtype": "F32", "shape": list(data.shape),
                       "data_offsets": [offset, offset + data.nbytes]}
        offset += data.nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-(len(encoded) + 8) % 64)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for data in tensors.values():
            f.write(memoryview(data).cast("B"))


class Exporter:
    def __init__(self, root):
        solution = root / "solution"
        folder = root / "assets/model" / CACHE
        expected = re.findall(r'"([a-f0-9]{64})"', (solution / "src/model.cpp").read_text())
        self.pages = [np.memmap(folder / f"0_0_0_0_{i}.static", dtype="u1", mode="r") for i in range(5)]
        if [hashlib.sha256(page).hexdigest() for page in self.pages] != expected:
            raise ValueError("CPU shard mismatch")
        self.cursors = [0] * 5
        self.out = {}
        self.steps = {}
        self.peak_error = 0.0
        self.nmatrix = self.nrows = 0
        self.scales = solution / "src/scales.h"
        for n in ("mean","invstd"):
            self.put("frontend." + n, constants(solution / "src/cmvn.h", n))
        with (solution / "vocab.bin").open("rb") as f:
            self.vocab = []
            for _ in range(64000):
                size, = struct.unpack("<H", f.read(2))
                data = f.read(size)
                if len(data) != size:
                    raise ValueError("Truncated token")
                self.vocab.append(base64.b64encode(data).decode("ascii"))
            if f.read(1):
                raise ValueError("Trailing vocabulary bytes")

    def take(self, n):
        for i, pos in enumerate(self.cursors):
            if pos + n <= len(self.pages[i]):
                self.cursors[i] += n
                return self.pages[i][pos:pos+n]
        raise ValueError("Weight allocation overrun")

    def floats(self, n):
        return self.take(4 * n).view("<f4")

    def put(self, name, x):
        if name in self.out:
            raise ValueError(name)
        self.out[name] = np.ascontiguousarray(x, dtype="<f4")

    def norm(self, name, d):
        self.put(name + ".weight", self.floats(d))
        self.put(name + ".bias", self.floats(d))

    def linear(self, name, dim, width, step, bits=4, kind="linear"):
        # Restore the true output rows and their signed or biased coefficients.
        padded = (width + 31) // 32 * 32
        bias = self.floats(width)
        sums = self.floats(padded)[:width]
        block = self.take(padded * (dim * bits // 8 + 8)).reshape(padded // 32, -1)
        dst = np.empty((width, dim), "<f4")
        # Bound temporary space even for the 64,000-row embedding.
        for b in range(0, len(block), 64):
            tile = block[b:b+64]
            values = tile[:, :-256].reshape(-1, dim//4, 32, bits//2)
            values = values.transpose(0, 2, 1, 3).reshape(-1, dim*bits//8)
            scale, offset = tile[:, -256:].view("<f4").reshape(-1, 2, 32).transpose(1,0,2)
            if bits == 4:
                q = np.empty((len(values), dim), dtype="u1")
                q[:,::2] = values & 15
                q[:,1::2] = values >> 4
            else:
                q = values.view("i1")
            n = min(width - 32*b, len(q))
            dst[b*32:b*32+n] = q[:n] * scale.reshape(-1,1)[:n] + offset.reshape(-1,1)[:n]
        err = np.abs(dst.sum(axis=1, dtype=np.float64)-sums).max()
        if not err < 0.001:
            raise ValueError((name,err))
        self.peak_error = max(self.peak_error, float(err))
        self.nmatrix += 1
        self.nrows += width
        if kind == "conv1" or kind == "conv2":
            channels = 1 if kind == "conv1" else 256
            dst = dst.reshape(width,3,3,-1)[:,:,:,:channels].transpose(0,3,1,2)
        elif kind == "enc_qkv":
            # Ignore the physical padding in rotary half-heads, V and downstream input.
            ids = np.arange(3072).reshape(3,8,128)
            qk = ids[:2].reshape(2,8,2,64)[:,:,:,:55].reshape(-1)
            keep = np.concatenate((qk, ids[2,:,:110].reshape(-1)))
            padding = np.setdiff1d(ids.ravel(), keep)
            if np.any(dst[padding]) or np.any(bias[padding]):
                raise ValueError(f"Nonzero padding at {name}")
            dst, bias = dst[keep], bias[keep]
        elif kind == "enc_out":
            dst = dst.reshape(width,8,128)[:,:,:110].reshape(width,880)
        self.put(name+".weight", dst)
        self.put(name+".bias", bias)
        self.steps[name] = float(step)

    def export(self, target):
        read = lambda name: constants(self.scales, name)
        indices = self.take(2048*1024).view("i1").reshape(2048,1024)
        self.take(32)
        scale, shift = self.floats(2048), self.floats(2048)
        self.put("decoder.position.weight", indices*scale[:,None]+shift[:,None])
        self.take(64)
        for i, steps in enumerate(read("kDecoderScale").reshape(12,4)):
            n = f"decoder.layers.{i}."
            self.norm(n+"norm1",1024)
            self.linear(n+"attn.qkv",1024,3072,steps[0])
            self.linear(n+"attn.out",1024,1024,steps[1])
            self.norm(n+"norm2",1024)
            self.linear(n+"ff.up",1024,4096,steps[2])
            self.linear(n+"ff.down",4096,1024,steps[3])
        self.norm("decoder.norm",1024)
        for _ in range(19):
            self.take(32)
        self.put("encoder.rotary",self.floats(2*8192*55).reshape(2,8192,55))
        self.linear("frontend.conv1",36,256,0,8,"conv1")
        self.linear("frontend.conv2",2304,256,0,8,"conv2")
        self.linear("frontend.out",5120,880,read("kFrontScale")[0],8)
        for i, steps in enumerate(read("kAcousticScale").reshape(24,8)):
            n = f"encoder.layers.{i}."
            self.norm(n+"norm1",880)
            self.linear(n+"ff1.up",880,3072,steps[0])
            self.linear(n+"ff1.down",3072,880,steps[1])
            self.norm(n+"norm2",880)
            self.linear(n+"attn.qkv",880,3072,steps[2],kind="enc_qkv")
            self.linear(n+"attn.out",1024,880,steps[3],kind="enc_out")
            self.norm(n+"norm3",880)
            self.linear(n+"conv.gate",880,1760,steps[4])
            dw = self.floats(880*5).reshape(220,5,4).transpose(0,2,1)
            self.put(n+"conv.depthwise.weight",dw.reshape(880,1,5))
            self.put(n+"conv.depthwise.bias",self.floats(880))
            self.norm(n+"norm4",880)
            self.linear(n+"conv.point",880,880,steps[5])
            self.norm(n+"norm5",880)
            self.linear(n+"ff2.up",880,3072,steps[6])
            self.linear(n+"ff2.down",3072,880,steps[7])
            self.norm(n+"norm6",880)
        self.norm("encoder.norm",880)
        self.linear("audio",3520,1024,read("kAudioScale")[0],8)
        self.linear("decoder.tokens",1024,64000,0)
        if self.cursors != END:
            raise ValueError(self.cursors)
        target.mkdir(exist_ok=False)
        save_safetensors(target/"model.safetensors",self.out)
        config = dict(sample_rate=16000, mel_bins=80, encoder_layers=24, encoder_heads=8,
                      decoder_layers=12,decoder_heads=16,chunk_frames=16,blank_id=64,
                      vocab_size=64000, tied_embeddings=True, activation_steps=self.steps)
        (target/"config.json").write_text(json.dumps(config,indent=2)+"\n")
        (target/"vocab.json").write_text(json.dumps(self.vocab,separators=(",",":"))+"\n")
        print("Tensors",len(self.out),"elements",sum(x.size for x in self.out.values()),
              "size", (target/"model.safetensors").stat().st_size)
        print("Checked matrices",self.nmatrix,"rows",self.nrows,"max sum deviation",self.peak_error)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("target",type=Path)
    args=p.parse_args()
    Exporter(args.root).export(args.target)
