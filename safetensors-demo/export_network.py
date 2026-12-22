"""Build the streaming recognizer as an ONNX ModelProto in protobuf JSON.

Only the Python standard library is needed for JSON. The optional binary export
uses the official onnx Python package. No weight payload is copied.
"""
import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = "weights/model.safetensors"
# ONNX TensorProto.DataType codes (elemType and dataType are int32 fields).
FLOAT, INT16, INT64, BOOL = 1, 5, 7, 9


def entries(**items):
    return [{"key": k, "value": str(v)} for k, v in items.items()]


@dataclass(frozen=True)
class Value:
    name: str
    shape: tuple
    dtype: int = FLOAT

    def info(self):
        dims = [{"dimValue": str(d)} if isinstance(d, int) else {"dimParam": d}
                for d in self.shape]
        return {"name": self.name, "type": {"tensorType": {
            "elemType": self.dtype, "shape": {"dim": dims}}}}


def attribute(key, value):
    if isinstance(value, Graph):
        data = dict(type="GRAPH", g=value.proto())
    elif isinstance(value, int):
        data = dict(type="INT", i=str(value))
    elif isinstance(value, float):
        data = dict(type="FLOAT", f=value)
    else:
        data = dict(type="INTS", ints=list(map(str, value)))
    return dict(name=key, **data)


class Graph:
    """Keep explicit tensor types for intermediate edges, including loop edges."""

    def __init__(self, name, doc, prefix=""):
        self.name, self.doc, self.prefix = name, doc, prefix
        self.inputs, self.outputs, self.nodes, self.initializers = [], [], [], []
        self.values, self.constants = {}, {}

    def input(self, name, shape, dtype=FLOAT):
        v = Value(self.prefix + name, shape, dtype)
        self.inputs.append(v)
        return v

    def const(self, items, dtype=INT64, shape=None, name=None):
        if shape is None:
            shape = (len(items),) if isinstance(items, (list, tuple)) else ()
        if not isinstance(items, (list, tuple)):
            items = [items]
        if math.prod(shape) != len(items):
            raise ValueError((shape, items[:2]))
        key = dtype, shape, tuple(items)
        if name is None and key in self.constants:
            return self.constants[key]
        name = self.prefix + (name or f"constant.{len(self.constants)}")
        data = {"name": name, "dims": list(map(str, shape)), "dataType": dtype}
        if items:
            if dtype == INT64:
                data["int64Data"] = list(map(str, items))
            elif dtype == FLOAT:
                data["floatData"] = list(items)
            elif dtype == BOOL:
                data["int32Data"] = list(map(int, items))
            else:
                raise ValueError(dtype)
        self.initializers.append(data)
        v = Value(name, shape, dtype)
        self.constants[key] = v
        return v

    def f(self, x):
        return self.const(x, FLOAT)

    def emit(self, op, name, inputs, outputs, **attrs):
        for v in outputs:
            if v.name in self.values:
                raise ValueError(f"Duplicate value {v.name}")
            self.values[v.name] = v
        node = dict(name=self.prefix + name, opType=op,
                    input=[v.name for v in inputs], output=[v.name for v in outputs])
        if attrs:
            node["attribute"] = [attribute(k, v) for k, v in attrs.items()]
        self.nodes.append(node)
        return outputs

    def op(self, op, name, *args, shape=None, dtype=None, **attrs):
        v = Value(self.prefix + name, args[0].shape if shape is None else shape,
                  args[0].dtype if dtype is None else dtype)
        return self.emit(op, name, args, [v], **attrs)[0]

    def reshape(self, name, x, shape):
        dims = [d if isinstance(d, int) else -1 for d in shape]
        if dims.count(-1) > 1:
            raise ValueError(shape)
        return self.op("Reshape", name, x, self.const(dims), shape=shape)

    def transpose(self, name, x, *perm):
        return self.op("Transpose", name, x, perm=perm,
                       shape=tuple(x.shape[i] for i in perm))

    def split(self, name, x, axis, labels):
        shape = list(x.shape)
        if shape[axis] % len(labels):
            raise ValueError(x.shape)
        shape[axis] //= len(labels)
        return self.emit("Split", name, [x], [
            Value(self.prefix + name + "." + label, tuple(shape), x.dtype)
            for label in labels], axis=axis)

    def gather(self, name, x, index, axis=0):
        shape = x.shape[:axis] + index.shape + x.shape[axis+1:]
        return self.op("Gather", name, x, index, shape=shape, axis=axis)

    def length(self, name, x):
        dim = self.op("Shape", name + ".vector", x, start=0, end=1,
                      shape=(1,), dtype=INT64)
        return self.gather(name, dim, self.const(0))

    def proto(self):
        out = {v.name for v in self.outputs}
        return dict(name=self.name, docString=self.doc,
                    input=[v.info() for v in self.inputs],
                    output=[v.info() for v in self.outputs],
                    initializer=self.initializers, node=self.nodes,
                    valueInfo=[v.info() for v in self.values.values() if v.name not in out])


def bind_weights(graph, path):
    """Safetensors offsets start at the payload. ONNX offsets start at byte 0."""
    with path.open("rb") as f:
        header_size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
    header.pop("__metadata__", None)
    offset = 0
    weights = {}
    for name, item in sorted(header.items(), key=lambda it: it[1]["data_offsets"][0]):
        shape = tuple(item["shape"])
        a, b = item["data_offsets"]
        if item["dtype"] != "F32" or a != offset or b - a != 4 * math.prod(shape):
            raise ValueError(f"Invalid tensor {name}")
        weights[name] = Value(name, shape)
        graph.initializers.append(dict(
            name=name, dataType=FLOAT, dims=list(map(str, shape)), dataLocation="EXTERNAL",
            externalData=entries(location=WEIGHTS, offset=8+header_size+a, length=b-a)))
        offset = b
    if len(weights) != 882 or path.stat().st_size != 8 + header_size + offset:
        raise ValueError("Unexpected Safetensors layout")
    return weights


def features(g, w, pcm):
    """Per-utterance fbank. S samples -> F frames, including the model's tail."""
    op, c = g.op, g.const
    samples = g.length("frontend.samples", pcm)
    valid = op("Max", "frontend.valid", op("Sub", "frontend.span", samples, c(240)), c(0))
    count = op("Div", "frontend.frame_count", valid, c(160))
    blocks = op("Div", "frontend.blocks", op("Add", "frontend.tail", count, c(96)), c(16))
    frames = op("Mul", "frontend.frames", blocks, c(16))
    starts = op("Range", "frontend.frame_ids", c(0), frames, c(1), shape=("F",))
    starts = op("Mul", "frontend.starts", starts, c(160))
    indices = op("Add", "frontend.frame_indices", g.reshape("frontend.start_column", starts, ("F", 1)),
                 c(list(range(400))), shape=("F", 400))
    x = op("Cast", "frontend.float", pcm, to=FLOAT, dtype=FLOAT)
    x = op("Pad", "frontend.zero_tail", x, c([0, 16000]), shape=("S+16000",))
    x = g.gather("frontend.framed", x, indices)
    mean = op("ReduceMean", "frontend.mean_dc", x, axes=[1], keepdims=1, shape=("F", 1))
    x = op("Sub", "frontend.centered", x, mean)

    def columns(name, begin, end):
        return op("Slice", "frontend." + name, x, c([begin]), c([end]), c([1]),
                  shape=("F", end-begin))

    first = op("Mul", "frontend.first", columns("x0", 0, 1), g.f(.03))
    prev = op("Mul", "frontend.previous", columns("lag", 0, 399), g.f(.97))
    rest = op("Sub", "frontend.diff", columns("current", 1, 400), prev)
    x = op("Concat", "frontend.preemphasis", first, rest, axis=1, shape=("F", 400))
    window = [(.5 - .5 * math.cos(2 * math.pi * i / 399)) ** .85 for i in range(400)]
    x = op("Mul", "frontend.windowed", x, c(window, FLOAT, name="frontend.povey"))
    x = g.reshape("frontend.real_input", x, ("F", 400, 1))
    x = op("DFT", "frontend.rfft", x, c(512), axis=1, onesided=1, shape=("F", 257, 2))
    power = op("ReduceSum", "frontend.power", op("Mul", "frontend.squared", x, x),
               c([2]), keepdims=0, shape=("F", 257))
    low = math.log1p(20 / 700)
    step = (math.log1p(8000 / 700) - low) / 81
    freq = [(math.log1p(k * 16000 / 512 / 700) - low) / step for k in range(257)]
    bank = [max(0., 1 - abs(k - i)) for k in freq for i in range(1, 81)]
    bank = c(bank, FLOAT, (257, 80), "frontend.mel_bank")
    mel = op("MatMul", "frontend.mel", power, bank, shape=("F", 80))
    logmel = op("Log", "frontend.logmel", op("Max", "frontend.floor", mel, g.f(2.**-23)))
    x = op("Sub", "frontend.shift", logmel, w["frontend.mean"])
    return op("Mul", "frontend.cmvn", x, w["frontend.invstd"])


def rescale(g, x, name, fixed_step):
    op = g.op
    if fixed_step:
        step = g.f(fixed_step)
    else:
        peak = op("ReduceMax", name+".peak", op("Abs", name+".abs", x), axes=[-1],
                  keepdims=1, shape=x.shape[:-1]+(1,))
        step = op("Max", name+".step", op("Div", name+".scale", peak, g.f(127.)), g.f(1e-10))
    q = op("Round", name+".round", op("Div", name+".scaled", x, step))
    q = op("Clip", name+".clip", q, g.f(-127.), g.f(127.))
    return op("Mul", name+".rescaled", q, step)


def gelu(g, x, name):
    op = g.op
    a = op("Mul", name+".b", x, g.f(.044715))
    a = op("Add", name+".poly", op("Mul", name+".quadratic", a, x), g.f(1.))
    a = op("Mul", name+".inner", op("Mul", name+".a", x, g.f(.7978845608)), a)
    a = op("Add", name+".plus_one", op("Tanh", name+".tanh", a), g.f(1.))
    return op("Mul", name, op("Mul", name+".half", x, g.f(.5)), a)


class Network:
    def __init__(self, graph, directory):
        cfg = json.loads((directory / "weights/config.json").read_text())
        self.steps = cfg.pop("activation_steps")
        if cfg != dict(sample_rate=16000, mel_bins=80, encoder_layers=24, encoder_heads=8,
                       decoder_layers=12, decoder_heads=16, chunk_frames=16, blank_id=64,
                       vocab_size=64000, tied_embeddings=True):
            raise ValueError("Unsupported model configuration")
        self.cfg = cfg
        self.w = bind_weights(graph, directory / WEIGHTS)
        self.used_steps = set()

    def step(self, name):
        self.used_steps.add(name)
        return self.steps[name]

    def params(self, name, shape):
        w, b = self.w[name+".weight"], self.w[name+".bias"]
        if w.shape != shape or b.shape != shape[:1]:
            raise ValueError((name, shape, w.shape, b.shape))
        return w, b

    def norm(self, g, x, name):
        return g.op("LayerNormalization", name, x, *self.params(name, x.shape[-1:]),
                    axis=-1, epsilon=1e-5)

    def linear(self, g, x, name, width):
        w, b = self.params(name, (width, x.shape[-1]))
        step = self.step(name)
        if len(x.shape) != 2 or not step > 0:
            raise ValueError(name)
        x = rescale(g, x, name, step)
        return g.op("Gemm", name, x, w, b, transB=1, shape=(x.shape[0], width))

    def conv2d(self, g, x, name, height):
        # Form HWC patches explicitly: each 3x3 receptive field has its own scale.
        op, c = g.op, g.const
        h, width, channels = x.shape
        w, b = self.params(name, (256, channels, 3, 3))
        if self.step(name) != 0:
            raise ValueError(name)
        n = g.length(name+".height", x)
        ids = op("Range", name+".rows", c(0), n, c(2), shape=(height,))
        rows = op("Add", name+".row_indices", g.reshape(name+".row_col", ids, (height, 1)),
                  c([0, 1, 2]), shape=(height, 3))
        cols = c([i+j for i in range(0, width, 2) for j in range(3)], shape=(width//2, 3))
        pad = op("Pad", name+".pad", x, c([1, 1, 0, 1, 1, 0]),
                 shape=(h+"+2", width+2, channels))
        p = g.gather(name+".strips", pad, rows)
        p = g.gather(name+".windows", p, cols, axis=2)
        p = g.transpose(name+".hwc", p, 0, 2, 1, 3, 4)
        p = g.reshape(name+".patches", p, (f"{height}*{width//2}", 9*channels))
        p = rescale(g, p, name, 0)
        k = g.transpose(name+".ohwi", w, 0, 2, 3, 1)
        k = g.reshape(name+".kernel", k, (256, 9*channels))
        y = op("Gemm", name+".projection", p, k, b, transB=1, shape=(p.shape[0], 256))
        y = op("Relu", name+".relu", y)
        return g.reshape(name, y, (height, width//2, 256))

    def ff(self, g, x, norm, name, width):
        y = self.linear(g, self.norm(g, x, norm), name+".up", width)
        y = self.linear(g, gelu(g, y, name+".gelu"), name+".down", x.shape[-1])
        return g.op("Add", name+".residual", x, y)

    def encode(self, g, pcm):
        op, c = g.op, g.const
        x = features(g, self.w, pcm)
        x = g.reshape("frontend.channel", x, ("F", 80, 1))
        x = self.conv2d(g, x, "frontend.conv1", "F/2")
        x = self.conv2d(g, x, "frontend.conv2", "T")
        x = g.transpose("frontend.channels_first", x, 0, 2, 1)
        x = self.linear(g, g.reshape("frontend.flatten", x, ("T", 5120)), "frontend.out", 880)
        t = g.length("encoder.length", x)
        steps = op("Range", "encoder.time", c(0), t, c(1), shape=("T",))
        groups = op("Div", "encoder.groups", steps, c(4))
        column = g.reshape("encoder.query_groups", groups, ("T", 1))
        mask = op("GreaterOrEqual", "encoder.chunk_mask", column, groups, dtype=BOOL,
                  shape=("T", "T"))
        end = g.reshape("encoder.slice_end", t, (1,))
        rot = op("Slice", "encoder.rope", self.w["encoder.rotary"], c([0]), end, c([1]),
                 shape=(2, "T", 55))
        cos = g.reshape("encoder.cos", g.gather("encoder.cos_table", rot, c(0)), ("T", 1, 55))
        sin = g.reshape("encoder.sin", g.gather("encoder.sin_table", rot, c(1)), ("T", 1, 55))

        def rotate(z, name):
            z = g.reshape(name+".heads", z, ("T", 8, 110))
            a, b = g.split(name+".halves", z, 2, ("a", "b"))
            left = op("Sub", name+".left", op("Mul", name+".ac", a, cos),
                      op("Mul", name+".bs", b, sin))
            right = op("Add", name+".right", op("Mul", name+".bc", b, cos),
                       op("Mul", name+".as", a, sin))
            z = op("Concat", name+".rotated", left, right, axis=2, shape=("T", 8, 110))
            return g.transpose(name, z, 1, 0, 2)

        for i in range(self.cfg["encoder_layers"]):
            n = f"encoder.layers.{i}."
            x = self.ff(g, x, n+"norm1", n+"ff1", 3072)
            y = self.linear(g, self.norm(g, x, n+"norm2"), n+"attn.qkv", 2640)
            q, k, v = g.split(n+"attn.split", y, 1, ("q", "k", "v"))
            q, k = rotate(q, n+"attn.q"), rotate(k, n+"attn.k")
            v = g.reshape(n+"attn.v.heads", v, ("T", 8, 110))
            v = g.transpose(n+"attn.v", v, 1, 0, 2)
            kt = g.transpose(n+"attn.kt", k, 0, 2, 1)
            scores = op("MatMul", n+"attn.qk", q, kt, shape=(8, "T", "T"))
            scores = op("Div", n+"attn.scaled_scores", scores, g.f(math.sqrt(110)))
            scores = op("Where", n+"attn.masked", mask, scores, g.f(-1e9),
                        shape=scores.shape, dtype=FLOAT)
            probs = op("Softmax", n+"attn.probabilities", scores, axis=-1)
            y = op("MatMul", n+"attn.context", probs, v, shape=(8, "T", 110))
            y = g.transpose(n+"attn.time_first", y, 1, 0, 2)
            y = g.reshape(n+"attn.merged", y, ("T", 880))
            x = op("Add", n+"attn.residual", x, self.linear(g, y, n+"attn.out", 880))

            y = self.linear(g, self.norm(g, x, n+"norm3"), n+"conv.gate", 1760)
            a, b = g.split(n+"conv.split", y, 1, ("a", "b"))
            y = op("Mul", n+"conv.glu", a, op("Sigmoid", n+"conv.sigmoid", b))
            # Each group of four rows is its own batch element. No cross-group padding.
            y = g.reshape(n+"conv.groups", y, ("A", 4, 880))
            y = g.transpose(n+"conv.channels", y, 0, 2, 1)
            y = op("Conv", n+"conv.depthwise", y,
                   *self.params(n+"conv.depthwise", (880, 1, 5)),
                   kernel_shape=[5], pads=[2, 2], strides=[1], group=880)
            y = g.transpose(n+"conv.time_first", y, 0, 2, 1)
            y = g.reshape(n+"conv.flatten", y, ("T", 880))
            y = gelu(g, self.norm(g, y, n+"norm4"), n+"conv.gelu")
            x = op("Add", n+"conv.residual", x, self.linear(g, y, n+"conv.point", 880))
            x = self.ff(g, x, n+"norm5", n+"ff2", 3072)
            x = self.norm(g, x, n+"norm6")
        x = self.norm(g, x, "encoder.norm")
        x = g.reshape("audio.groups", x, ("A", 3520))
        return self.linear(g, x, "audio", 1024)

    def head(self, x):
        """Skip the tied vocabulary projection for cache-only steps."""
        g = Graph("predict", "Project one decoder state onto the shared vocabulary.", "head.")
        op = g.op
        if self.step("decoder.tokens") != 0:
            raise ValueError("Expected dynamic output quantization")
        y = self.norm(g, x, "decoder.norm")
        lo = op("ReduceMin", "decoder.minimum", y, keepdims=0, shape=())
        hi = op("ReduceMax", "decoder.maximum", y, keepdims=0, shape=())
        lo = op("Min", "decoder.lo", lo, g.f(0.))
        hi = op("Max", "decoder.hi", hi, g.f(0.))
        span = op("Sub", "decoder.range", hi, lo)
        s = op("Max", "decoder.step", op("Div", "decoder.scale", span, g.f(255.)), g.f(1e-12))
        z = op("Sub", "decoder.center", g.f(127.), op("Div", "decoder.hi_scaled", hi, s))
        z = op("Clip", "decoder.zero", op("Round", "decoder.zround", z), g.f(-127.), g.f(127.))
        q = op("Round", "decoder.round", op("Div", "decoder.scaled", y, s))
        q = op("Clip", "decoder.clip", op("Add", "decoder.shift", q, z), g.f(-127.), g.f(127.))
        y = op("Mul", "decoder.rescaled", op("Sub", "decoder.unshift", q, z), s)
        scores = op("Gemm", "decoder.tokens", y, *self.params("decoder.tokens", (64000, 1024)),
                    transB=1, shape=(1, 64000))
        top = op("ArgMax", "decoder.argmax", scores, axis=1, keepdims=0, shape=(1,), dtype=INT64)
        g.outputs = [g.reshape("decoder.prediction", top, ())]
        return g

    def decode(self, outer, audio):
        """One Loop iteration consumes one embedding and appends one KV row per layer."""
        total = outer.length("audio.count", audio)
        g = Graph("decoder_step", "Carry the audio index, feedback ID, decision count and "
                  "12 pairs of key/value caches. P is the previous cache length.", "step.")
        c, op = g.const, g.op
        pos = g.input("position", (), INT64)
        g.input("continue_in", (), BOOL)
        frame = g.input("frame", (), INT64)
        token = g.input("feedback", (), INT64)
        count = g.input("decisions", (), INT64)
        blank = c(self.cfg["blank_id"])
        use_audio = op("Less", "is_audio", token, c(0), dtype=BOOL)
        a = g.gather("audio_embedding", audio, frame)
        embedding = g.gather("token_embedding", self.w["decoder.tokens.weight"],
                             op("Max", "token_index", token, c(0)))
        x = op("Where", "embedding", use_audio, a, embedding, dtype=FLOAT, shape=(1024,))
        p = g.gather("position_embedding", self.w["decoder.position.weight"], pos)
        x = g.reshape("input", op("Add", "positioned", x, p), (1, 1024))

        present = []
        for i in range(self.cfg["decoder_layers"]):
            n = f"decoder.layers.{i}."
            y = self.linear(g, self.norm(g, x, n+"norm1"), n+"attn.qkv", 3072)
            y = g.reshape(n+"attn.heads", y, (3, 16, 64))
            q, k, v = g.split(n+"attn.split", y, 0, ("q", "k", "v"))
            for label, cur in (("key", k), ("value", v)):
                old = g.input(n+"past."+label, ("P", 16, 64))
                present.append(op("Concat", n+"present."+label, old, cur,
                                  axis=0, shape=("P+1", 16, 64)))
            k, v = present[-2:]
            scores = op("Mul", n+"attn.products", q, k, shape=k.shape)
            scores = op("ReduceSum", n+"attn.dot", scores, c([2]), keepdims=1,
                        shape=("P+1", 16, 1))
            scores = op("Div", n+"attn.scores", scores, g.f(8.))
            probs = op("Softmax", n+"attn.probabilities", scores, axis=0)
            y = op("Mul", n+"attn.weighted", probs, v, shape=v.shape)
            y = op("ReduceSum", n+"attn.context", y, c([0]), keepdims=0, shape=(16, 64))
            y = g.reshape(n+"attn.merged", y, (1, 1024))
            x = op("Add", n+"attn.residual", x, self.linear(g, y, n+"attn.out", 1024))
            x = self.ff(g, x, n+"norm2", n+"ff", 4096)

        # The final emitted token also enters history, even at the five-decision limit.
        flush = op("Equal", "is_blank_input", token, blank, dtype=BOOL)
        limit = op("GreaterOrEqual", "limit", count, c(5), dtype=BOOL)
        skip = op("Or", "cache_only", flush, limit)
        cache = Graph("cache_only", "Update history without printing a token.")
        cache.outputs = [cache.op("Identity", "decoder.no_prediction", blank)]
        pred = op("If", "prediction", skip, dtype=INT64, then_branch=cache, else_branch=self.head(x))
        following = op("Add", "following_frame", frame, c(1))
        end = op("LessOrEqual", "end", pred, c(2), dtype=BOOL)
        no_more = op("GreaterOrEqual", "last_frame", following, total, dtype=BOOL)
        is_blank = op("Equal", "is_blank", pred, blank, dtype=BOOL)
        last_blank = op("And", "last_blank", no_more, is_blank)
        advance = op("Or", "advance", skip, op("Or", "stop", end, last_blank))
        index = op("Where", "next_frame", advance, following, frame, dtype=INT64)
        feedback = op("Where", "next_feedback", advance, c(-1), pred, dtype=INT64)
        inc = op("Add", "increment", count, c(1))
        decisions = op("Where", "next_count", advance, c(0), inc, dtype=INT64)
        more = op("Less", "continue_out", index, total, dtype=BOOL)
        g.outputs = [more, index, feedback, decisions, *present, pred]

        init = outer.const
        empty = init([], FLOAT, (0, 16, 64), "decoder.empty_cache")
        args = [init(2048), init(True, BOOL), init(0), init(-1), init(0)] + [empty]*len(present)
        states = [Value("decoder.final."+label, (), INT64) for label in ("frame", "feedback", "count")]
        states += [Value(v.name.replace("step.", "final.", 1), ("D", 16, 64)) for v in present]
        scan = Value("decoder.decisions", ("D",), INT64)
        outer.emit("Loop", "decoder", args, [*states, scan], body=g)

        op = outer.op
        low = op("GreaterOrEqual", "tokens.ge7", scan, init(7), dtype=BOOL)
        high = op("Less", "tokens.lt30", scan, init(30), dtype=BOOL)
        special = op("And", "tokens.printable_low", low, high)
        normal = op("GreaterOrEqual", "tokens.ge512", scan, init(512), dtype=BOOL)
        mask = op("Or", "tokens.printable", special, normal)
        return op("Compress", "token_ids", scan, mask, axis=0, shape=("U",))


def validate(graph, weights):
    """Check scope, ordering, edge types, loop state ordering and tensor reuse."""
    scopes = set()
    used = []
    counts = {}

    def walk(gr, parent):
        available = parent.copy()
        local = {v["name"]: v for v in gr["input"]}
        meta = {v["name"] for k in ("output", "valueInfo") for v in gr[k]}
        names = [*local, *(v["name"] for v in gr["initializer"])]
        if len(names) != len(set(names)) or available.intersection(names):
            raise ValueError(f"Reused name in {gr['name']}")
        available.update(names)
        for node in gr["node"]:
            name, op = node["name"], node["opType"]
            if name in scopes:
                raise ValueError(f"Duplicate node {name}")
            scopes.add(name)
            counts[op] = counts.get(op, 0) + 1
            if set(node["input"]) - available:
                raise ValueError(f"Unknown input to {name}")
            used.extend(node["input"])
            for attr in node.get("attribute", []):
                if attr["type"] == "GRAPH":
                    child = attr["g"]
                    walk(child, available)
                    if op == "Loop":
                        if (len(child["input"]) != len(node["input"]) or
                                len(child["output"]) != len(node["output"]) + 1):
                            raise ValueError("Incorrect Loop signature")
                        for i, v in enumerate(child["input"][5:]):
                            if v["name"].replace(".past.", ".present.") != child["output"][i+4]["name"]:
                                raise ValueError("Mismatched cache pair")
            for result in node["output"]:
                if result in available or result not in meta:
                    raise ValueError(f"Ambiguous output or missing shape for {result}")
                available.add(result)
                meta.remove(result)
        if meta:
            raise ValueError(f"Missing producers in {gr['name']}: {meta}")

    walk(graph, set())
    if set(weights) - set(used) or used.count("decoder.tokens.weight") != 2:
        raise ValueError("Missing tensor or incorrect weight sharing")
    if counts.get("Gemm") != 245 or counts.get("Conv") != 24:
        raise ValueError("Projection or convolution count mismatch")
    return counts


def build(directory):
    g = Graph("streaming_asr", "One contiguous 16 kHz mono int16 utterance. "
              "F = 16 * floor((max(0, floor((S-400)/160)+1)+96)/16). "
              "T = F/4, A = T/4, D = decoder steps, U = visible token count. "
              "Join the decoded bytes of weights/vocab.json at token_ids in order.")
    model = Network(g, directory)
    pcm = g.input("pcm", ("S",), INT16)
    audio = model.encode(g, pcm)
    g.outputs = [model.decode(g, audio)]
    if model.used_steps != set(model.steps) or len(model.steps) != 245:
        raise ValueError("Activation steps do not match the graph")
    graph = g.proto()
    counts = validate(graph, model.w)
    meta = entries(sample_rate=16000, input_format="mono s16le", max_segment_samples=296000,
                   encoder_layers=24, encoder_heads=8, decoder_layers=12, decoder_heads=16,
                   chunk_frames=16, blank_id=64, vocabulary="weights/vocab.json",
                   shared_embedding="decoder.tokens.weight", weight_tensors=len(model.w))
    result = dict(irVersion="8", opsetImport=[dict(domain="", version="17")],
                  producerName="local-asr-engine", producerVersion="1",
                  docString="Streaming ASR, one utterance per invocation. Segment externally. "
                            "The graph uses standard ONNX operators and external FP32 tensors.",
                  metadataProps=meta, graph=graph)
    print(f"{sum(counts.values())} nodes including subgraphs, {len(counts)} operator types, "
          f"{len(model.w)} external tensors, {len(model.steps)} activation scales")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Compare against the existing export")
    p.add_argument("--binary", action="store_true", help="Also generate or check network.onnx (needs onnx)")
    args = p.parse_args()
    result = build(ROOT)
    path = ROOT / "network.onnx.json"
    encoded = (json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if args.check:
        if path.read_bytes() != encoded:
            raise SystemExit(f"{path.name} is out of date")
    else:
        path.write_bytes(encoded)
    if args.binary:
        from google.protobuf.json_format import Parse
        import onnx
        model = Parse(encoded.decode(), onnx.ModelProto())
        if args.check:
            if model != onnx.load(path.with_suffix(""), load_external_data=False):
                raise SystemExit("JSON and binary differ")
        else:
            path.with_suffix("").write_bytes(model.SerializeToString())
        onnx.checker.check_model(str(path.with_suffix("")))


if __name__ == "__main__":
    main()
