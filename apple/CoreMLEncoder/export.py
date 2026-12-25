#!/usr/bin/env python3
"""Export the streaming encoder as 25 Core ML packages.

usage: export.py <folder with the eight verified data files> <new output folder>

Reads the same files as the engine. Checks their SHA-256, the layout end and
every stored weight row sum before writing anything. The packages contain
private weights: keep the output outside any repository.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Record

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "infra/impo-rewind-trial-models/files.json"
SEGMENTS = 25
WIDTH, HIDDEN, EXPANDED, ROWS = 880, 1024, 3072, 4
SHARD = 64 << 20
END = [67106944, 67106688, 67107712, 67106496, 66935744]


def new_output(path):
    """An absolute path that does not exist yet, outside any repository.

    Only the parent is resolved. Resolving the last part would follow a link to
    a file that does not exist, and create that file.
    """
    if path.name in ("", ".."):
        raise SystemExit("Choose a named output")
    output = path.parent.resolve() / path.name
    if os.path.lexists(output):
        raise SystemExit("The output already exists, or is a link")
    if any((parent / ".git").exists() for parent in output.parents):
        raise SystemExit("Choose an output outside any repository")
    return output


@dataclass(frozen=True)
class Position:
    """Bytes of one tensor in a shard. Not to be confused with a weight offset."""
    shard: int
    start: int
    size: int

    def __post_init__(self):
        if any(type(value) is not int for value in (self.shard, self.start, self.size)):
            raise TypeError("A position needs plain integers")
        if not (0 <= self.shard < len(END) and self.size > 0 and 0 <= self.start <= SHARD - self.size):
            raise ValueError("A position is outside its shard")


class Layout:
    """The tensor order of Model::bind in solution/src/model.cpp."""

    def __init__(self, folder):
        self.sources = {}
        data = {}
        for entry in json.loads(FILES.read_text())["files"]:
            content = np.memmap(folder / entry["name"], np.uint8, "r")
            digest = hashlib.sha256(content).hexdigest()
            if content.size != entry["bytes"] or digest != entry["sha256"]:
                raise SystemExit(f"Wrong data file: {entry['name']}")
            data[entry["name"]] = content
            self.sources[entry["name"]] = digest
        self.shards = [data[f"0_0_0_0_{i}.static"] for i in range(5)]
        self.cursor = [0] * 5
        self.matrices = 0
        parameters = np.frombuffer(data["parameters.bin"].tobytes(), "<f4")
        # mean, inverse deviation, 12 x 4 decoder steps, two 8-bit steps, 24 x 8 encoder steps.
        self.steps = parameters[80 + 80 + 48 + 2:].reshape(24, 8)
        self.read()

    def reserve(self, size):
        for i, used in enumerate(self.cursor):
            if SHARD - used >= size:
                self.cursor[i] += size
                return Position(i, used, size)
        raise SystemExit("Invalid weight layout")

    def bytes_at(self, position):
        return self.shards[position.shard][position.start:position.start + position.size]

    def take(self, size):
        return self.bytes_at(self.reserve(size))

    def floats(self, count):
        return np.frombuffer(self.take(4 * count).tobytes(), "<f4")

    def norm(self, width):
        return Record(gain=self.floats(width), shift=self.floats(width))

    def skip(self, inputs, outputs, bits):
        padded = (outputs + 31) // 32 * 32
        self.floats(outputs), self.floats(padded)
        self.take(padded * (inputs * bits // 8 + 8))

    def linear(self, inputs, outputs, step):
        tiles = (outputs + 31) // 32
        bias, sums = self.floats(outputs), self.floats(tiles * 32)
        position = self.reserve(tiles * 32 * (inputs // 2 + 8))
        raw = self.bytes_at(position).reshape(tiles, -1)
        packed = raw[:, :16 * inputs].reshape(tiles, inputs // 4, 32, 2)
        # Low nibble first. The stored code is the coefficient plus eight.
        codes = np.stack([packed & 15, packed >> 4], axis=-1).reshape(tiles, inputs // 4, 32, 4)
        codes = codes.transpose(0, 2, 1, 3).reshape(tiles * 32, inputs)[:outputs].astype(np.int8) - np.int8(8)
        trailer = np.frombuffer(raw[:, 16 * inputs:].tobytes(), "<f4").reshape(tiles, 2, 32)
        scale, code_offset = trailer[:, 0].reshape(-1)[:outputs], trailer[:, 1].reshape(-1)[:outputs]
        if not np.allclose(code_offset, -8 * scale, rtol=1e-6, atol=0):
            raise SystemExit("Unexpected weight offset")
        error = np.abs(codes.sum(axis=1, dtype=np.int64) * scale.astype(np.float64) - sums[:outputs])
        if not error.max() < 1e-3:
            raise SystemExit("Weight row sum mismatch")
        self.matrices += 1
        return Record(codes=codes, scale=scale, bias=bias, step=float(step), position=position)

    def read(self):
        self.take(2048 * HIDDEN), self.take(32), self.floats(2048), self.floats(2048), self.take(64)
        for _ in range(12):
            self.norm(HIDDEN)
            self.skip(HIDDEN, 3 * HIDDEN, 4), self.skip(HIDDEN, HIDDEN, 4)
            self.norm(HIDDEN)
            self.skip(HIDDEN, 4096, 4), self.skip(4096, HIDDEN, 4)
        self.norm(HIDDEN)
        for _ in range(19):
            self.take(32)
        self.floats(2 * 8192 * 55)
        self.skip(36, 256, 8), self.skip(2304, 256, 8), self.skip(5120, WIDTH, 8)
        self.blocks = []
        for step in self.steps:
            b = Record()
            b.before_ff = self.norm(WIDTH)
            b.up = self.linear(WIDTH, EXPANDED, step[0])
            b.down = self.linear(EXPANDED, WIDTH, step[1])
            b.before_attention = self.norm(WIDTH)
            b.qkv = self.linear(WIDTH, 3 * HIDDEN, step[2])
            b.attention_out = self.linear(HIDDEN, WIDTH, step[3])
            b.before_conv = self.norm(WIDTH)
            b.gate = self.linear(WIDTH, 2 * WIDTH, step[4])
            # Stored as [channel / 4][tap][channel % 4].
            b.kernel = self.floats(5 * WIDTH).reshape(WIDTH // 4, 5, 4).transpose(0, 2, 1).reshape(WIDTH, 5)
            b.kernel_bias = self.floats(WIDTH)
            b.after_depthwise = self.norm(WIDTH)
            b.pointwise = self.linear(WIDTH, WIDTH, step[5])
            b.before_ff2 = self.norm(WIDTH)
            b.up2 = self.linear(WIDTH, EXPANDED, step[6])
            b.down2 = self.linear(EXPANDED, WIDTH, step[7])
            b.final = self.norm(WIDTH)
            self.blocks.append(b)
        self.encoder_norm = self.norm(WIDTH)
        self.skip(4 * WIDTH, HIDDEN, 8), self.skip(HIDDEN, 64000, 4)
        if self.cursor != END or self.matrices != 24 * 8:
            raise SystemExit("Inconsistent weight layout")
        self.check_positions()

    def check_positions(self):
        """pack.py sends these positions, so check them all here."""
        matrices = [value for block in self.blocks for value in vars(block).values() if hasattr(value, "codes")]
        for matrix in matrices:
            outputs, inputs = matrix.codes.shape
            if matrix.position.size != (outputs + 31) // 32 * (16 * inputs + 256):
                raise SystemExit("A matrix position has the wrong size")
        positions = sorted((m.position for m in matrices), key=lambda p: (p.shard, p.start))
        if len(positions) != self.matrices or any(
                a.shard == b.shard and a.start + a.size > b.start for a, b in zip(positions, positions[1:])):
            raise SystemExit("Matrix positions are missing or overlap")


class Graph:
    """MIL for one segment. Tensors are [1, channels, 1, time step] in Float16.

    `output` is empty, or name="..." for a model output. The MIL builder chooses
    a name only when the argument is absent. It rejects name=None.
    """

    def __init__(self, options):
        import coremltools as ct
        from coremltools.converters.mil import Builder
        from coremltools.converters.mil.mil import types

        self.ct, self.mb, self.types, self.options = ct, Builder, types, options

    @staticmethod
    def half(values):
        result = np.asarray(values, np.float16)
        if not np.isfinite(result).all():
            raise SystemExit("A value does not fit in Float16")
        return result

    def channels(self, values):
        return self.half(values).reshape(1, -1, 1, 1)

    def norm(self, x, norm, **output):
        mb = self.mb
        if self.options.norm == "layer_norm":
            return mb.layer_norm(x=x, axes=[1], gamma=self.half(norm.gain), beta=self.half(norm.shift),
                                 epsilon=np.float16(1e-5), **output)
        centered = mb.sub(x=x, y=mb.reduce_mean(x=x, axes=[1], keep_dims=True))
        variance = mb.reduce_mean(x=mb.mul(x=centered, y=centered), axes=[1], keep_dims=True)
        unit = mb.mul(x=centered, y=mb.rsqrt(x=variance, epsilon=np.float16(1e-5)))
        return mb.add(x=mb.mul(x=unit, y=self.channels(norm.gain)), y=self.channels(norm.shift), **output)

    def linear(self, x, layer, **output):
        mb = self.mb
        if self.options.activations == "int8":
            # The original calibration: round to a step and keep -127...127.
            step = np.float16(layer.step)
            limit = np.float16(127 * float(step))
            x = mb.clip(x=x, alpha=-limit, beta=limit)
            x = mb.dequantize(input=mb.quantize(input=x, scale=step, output_dtype="int8"), scale=step)
        outputs, inputs = layer.codes.shape
        if self.options.weights == "int4":
            weight = mb.constexpr_blockwise_shift_scale(
                data=layer.codes.astype(self.types.nptype_from_builtin(self.types.int4)).reshape(outputs, inputs, 1, 1),
                scale=self.half(layer.scale).reshape(outputs, 1, 1, 1))
        else:
            weight = self.half(layer.codes * layer.scale[:, None]).reshape(outputs, inputs, 1, 1)
        return mb.conv(x=x, weight=weight, bias=self.half(layer.bias), pad_type="valid", **output)

    def gelu(self, x):
        return self.mb.gelu(x=x, mode="TANH_APPROXIMATION")

    def feed_forward(self, x, norm, up, down, **output):
        return self.mb.add(x=x, y=self.linear(self.gelu(self.linear(self.norm(x, norm), up)), down), **output)

    def finish_block(self, x, attention, b):
        mb = self.mb
        x = mb.add(x=x, y=self.linear(attention, b.attention_out))
        values, gate = mb.split(x=self.linear(self.norm(x, b.before_conv), b.gate), split_sizes=[WIDTH, WIDTH], axis=1)
        y = mb.mul(x=values, y=mb.sigmoid(x=gate))
        # Zero padding is exact here, because the engine resets this
        # convolution at each group of four rows.
        y = mb.conv(x=y, weight=self.half(b.kernel).reshape(WIDTH, 1, 1, 5), bias=self.half(b.kernel_bias),
                    groups=WIDTH, pad_type="custom", pad=[0, 0, 2, 2])
        x = mb.add(x=x, y=self.linear(self.gelu(self.norm(y, b.after_depthwise)), b.pointwise))
        x = self.feed_forward(x, b.before_ff2, b.up2, b.down2)
        return self.norm(x, b.final)

    def body(self, layout, index, x, attention):
        if index:
            x = self.finish_block(x, attention, layout.blocks[index - 1])
        if index == SEGMENTS - 1:
            return self.norm(x, layout.encoder_norm, name="x_out")
        b = layout.blocks[index]
        x = self.feed_forward(x, b.before_ff, b.up, b.down, name="x_out")
        return x, self.linear(self.norm(x, b.before_attention), b.qkv, name="qkv")

    def convert(self, layout, index):
        ct, mb = self.ct, self.mb
        spec = lambda width: mb.TensorSpec(shape=(1, width, 1, ROWS), dtype=self.types.fp16)
        if index:
            @mb.program(input_specs=[spec(WIDTH), spec(HIDDEN)], opset_version=ct.target.iOS18)
            def program(x, attention):
                return self.body(layout, index, x, attention)
        else:
            @mb.program(input_specs=[spec(WIDTH)], opset_version=ct.target.iOS18)
            def program(x):
                return self.body(layout, index, x, None)
        # The graph is already Float16. Skip the optional passes, so that they
        # cannot replace the normalization under test.
        return ct.convert(program, source="milinternal", convert_to="mlprogram",
                          minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT32,
                          pass_pipeline=ct.PassPipeline.EMPTY, skip_model_load=True)


def operations(model):
    function = model.get_spec().mlProgram.functions["main"]
    counts = {}
    for operation in function.block_specializations[function.opset].operations:
        if operation.type != "const":
            counts[operation.type] = counts.get(operation.type, 0) + 1
    return counts


def check_interface(model, index):
    description = model.get_spec().description
    inputs = [feature.name for feature in description.input]
    outputs = [feature.name for feature in description.output]
    if inputs != ["x", "attention"][:2 if index else 1] or outputs != ["x_out", "qkv"][:2 if index < SEGMENTS - 1 else 1]:
        raise SystemExit(f"Unexpected interface in segment {index}: {inputs} -> {outputs}")


def expected_convolutions(index):
    # attention_out, gate, depthwise, pointwise, up2, down2, then up, down, qkv.
    return (6 if index else 0) + (3 if index < SEGMENTS - 1 else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", choices=["int4", "float16"], default="int4",
                        help="int4 keeps the stored codes. float16 expands them.")
    parser.add_argument("--activations", choices=["int8", "float16"], default="int8",
                        help="int8 keeps the original calibration steps. float16 leaves activations unrounded.")
    parser.add_argument("--norm", choices=["composed", "layer_norm"], default="composed")
    parser.add_argument("--check-only", action="store_true", help="verify the weights and stop")
    options = parser.parse_args()
    output = None if options.check_only else new_output(options.output)
    layout = Layout(options.data)
    print(f"Verified {len(layout.sources)} files and {layout.matrices} encoder matrices")
    if options.check_only:
        return
    output.mkdir(parents=True, mode=0o700)
    graph = Graph(options)
    counts = []
    for index in range(SEGMENTS):
        model = graph.convert(layout, index)
        check_interface(model, index)
        found = operations(model)
        if found.get("ios18.conv", found.get("conv")) != expected_convolutions(index):
            raise SystemExit(f"Unexpected operations in segment {index}: {found}")
        model.short_description = "Private experimental encoder segment"
        model.save(str(output / f"segment_{index:02d}.mlpackage"))
        counts.append(found)
        print(f"segment {index:02d}: {sum(found.values())} operations", flush=True)
    manifest = {
        "schema": 1,
        "segments": SEGMENTS,
        "settings": {"weights": options.weights, "activations": options.activations, "norm": options.norm,
                     "deployment": "iOS18"},
        "sources": layout.sources,
        "coremltools": graph.ct.__version__,
        "bytes": sum(f.stat().st_size for f in output.rglob("*") if f.is_file()),
        "operations": counts,
    }
    # Written last. The runner rejects a folder without it.
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
