#!/usr/bin/env python3
"""Export encoder blocks, attention included, as one stateful Core ML package.

usage: export_state.py <folder with the eight verified data files> <new output folder>

One prediction covers one 160 ms group. The keys and values of all earlier rows
stay in Core ML state. With --cache append they are inputs that the caller owns,
and the model returns only the new rows. Weights are the stored int4 codes with the original
activation steps and the built-in layer normalization, as in the preferred
segmented export. The package contains private weights: keep it outside any
repository.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Record

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export import HIDDEN, ROWS, WIDTH, Graph, Layout, new_output, operations

HEADS, HEAD, PAIRS = 8, 128, 55  # 55 + 9 + 55 + 9 values in a stored head.
BLOCKS, MAX_ROWS = 24, 1280  # AcousticState::kRows
HIDE = -32768  # Added to the score of a row that must not be seen.


def query_order():
    """Rows of the stored projection in the order that the graph wants.

    First the two halves of each rotated pair, for queries and then for keys,
    without the padding that the engine sets to zero. Then all values.
    """
    order = []
    for part in (0, 1):
        for half in (0, 64):
            order += [part * HIDDEN + head * HEAD + half + i for head in range(HEADS) for i in range(PAIRS)]
    return np.array(order + list(range(2 * HIDDEN, 3 * HIDDEN)))


class StateGraph(Graph):
    def __init__(self, rows, cache):
        super().__init__(Record(weights="int4", activations="int8", norm="layer_norm"))
        self.rows, self.cache, self.order = rows, cache, query_order()
        self.new_keys, self.new_values = [], []  # Of each block, only with append.

    def remember(self, state, new, at):
        """Adds four rows to a state [1, heads, width, rows] and returns all of it."""
        mb = self.mb
        old = mb.read_state(input=state)
        if self.cache == "slice":
            rest = [True, True, True, False]
            value = mb.slice_update(x=old, update=new, begin=at["begin"], end=at["end"], begin_mask=rest, end_mask=rest)
        else:
            kept = mb.slice_by_index(x=old, begin=[0, 0, 0, ROWS], end=list(old.shape), end_mask=[True] * 4)
            value = mb.concat(values=[kept, new], axis=3)
        return mb.coreml_update_state(state=state, value=value)

    def turn(self, a, b, at):
        """Rotary positions. Returns [1, heads, 110, 4]."""
        mb = self.mb
        a, b = (mb.reshape(x=x, shape=[1, HEADS, PAIRS, ROWS]) for x in (a, b))
        first = mb.sub(x=mb.mul(x=a, y=at["cosines"]), y=mb.mul(x=b, y=at["sines"]))
        second = mb.add(x=mb.mul(x=b, y=at["cosines"]), y=mb.mul(x=a, y=at["sines"]))
        return mb.concat(values=[first, second], axis=2)

    def attention(self, x, b, keys, values, at):
        mb, q = self.mb, b.qkv
        chosen = Record(codes=q.codes[self.order], scale=q.scale[self.order], bias=q.bias[self.order], step=q.step)
        half = HEADS * PAIRS
        qa, qb, ka, kb, v = mb.split(x=self.linear(self.norm(x, b.before_attention), chosen),
                                     split_sizes=[half] * 4 + [HIDDEN], axis=1)
        # Scale before the product, to stay well inside Float16.
        query = mb.mul(x=self.turn(qa, qb, at), y=np.float16(1 / np.sqrt(2 * PAIRS)))
        if self.cache == "append":
            return self.attend_apart(query, keys, values, self.turn(ka, kb, at),
                                     mb.reshape(x=v, shape=[1, HEADS, HEAD, ROWS]), at)
        keys = self.remember(keys, self.turn(ka, kb, at), at)
        values = self.remember(values, mb.reshape(x=v, shape=[1, HEADS, HEAD, ROWS]), at)
        # All four rows of a group see each other, so one mask row is enough.
        scores = mb.add(x=mb.matmul(x=query, y=keys, transpose_x=True), y=at["mask"])
        joined = mb.matmul(x=values, y=mb.softmax(x=scores, axis=-1), transpose_y=True)
        return mb.reshape(x=joined, shape=[1, HIDDEN, 1, ROWS])

    def attend_apart(self, query, keys, values, new_keys, new_values, at):
        """Attention over a history that is an input, and over the four new rows.

        The history has row i of the utterance at place i and is not changed.
        The mask must hide every place from this group on. The caller adds the
        new rows afterwards. One softmax covers both parts, so the result is the
        attention over all rows.
        """
        mb = self.mb
        old = mb.add(x=mb.matmul(x=query, y=keys, transpose_x=True), y=at["mask"])
        new = mb.matmul(x=query, y=new_keys, transpose_x=True)
        share = mb.softmax(x=mb.concat(values=[old, new], axis=3), axis=-1)
        old, new = mb.split(x=share, split_sizes=[self.rows, ROWS], axis=3)
        joined = mb.add(x=mb.matmul(x=values, y=old, transpose_y=True), y=mb.matmul(x=new_values, y=new, transpose_y=True))
        self.new_keys.append(new_keys)
        self.new_values.append(new_values)
        return mb.reshape(x=joined, shape=[1, HIDDEN, 1, ROWS])

    def body(self, layout, blocks, inputs):
        x = inputs["x"]
        for i in range(blocks):
            b = layout.blocks[i]
            x = self.feed_forward(x, b.before_ff, b.up, b.down)
            x = self.finish_block(x, self.attention(x, b, inputs[f"keys_{i:02d}"], inputs[f"values_{i:02d}"], inputs), b)
        if blocks == BLOCKS:
            x = self.norm(x, layout.encoder_norm)
        return self.mb.identity(x=x, name="x_out")

    def outputs(self, layout, blocks, inputs):
        self.new_keys, self.new_values = [], []
        result = [self.body(layout, blocks, inputs)]
        if self.cache == "append":
            # Block i has places 4 i to 4 i + 3. A single block still needs a named operation.
            for name, rows in ("new_keys", self.new_keys), ("new_values", self.new_values):
                result.append(self.mb.concat(values=rows, axis=3, name=name) if blocks > 1 else self.mb.identity(x=rows[0], name=name))
        return result

    def interface(self, blocks):
        mb, types = self.mb, self.types
        tensor = lambda *shape: mb.TensorSpec(shape=shape, dtype=types.fp16)
        inputs = {"x": tensor(1, WIDTH, 1, ROWS), "cosines": tensor(1, 1, PAIRS, ROWS), "sines": tensor(1, 1, PAIRS, ROWS),
                  "mask": tensor(1, 1, 1, self.rows)}
        if self.cache == "slice":
            inputs |= {name: mb.TensorSpec(shape=(4,), dtype=types.int32) for name in ("begin", "end")}
        states = {}
        for i in range(blocks):
            for name, width in ("keys", 2 * PAIRS), ("values", HEAD):
                if self.cache == "append":
                    inputs[f"{name}_{i:02d}"] = tensor(1, HEADS, width, self.rows)
                else:
                    states[f"{name}_{i:02d}"] = mb.StateTensorSpec(shape=(1, HEADS, width, self.rows), dtype=types.fp16)
        return inputs, states

    def output_names(self):
        return ["x_out"] + (["new_keys", "new_values"] if self.cache == "append" else [])

    def convert(self, layout, blocks):
        from coremltools.converters.mil.mil import Function, Program

        ct = self.ct
        inputs, states = self.interface(blocks)
        with Function({**inputs, **states}, opset_version=ct.target.iOS18) as function:
            function.set_outputs(self.outputs(layout, blocks, function.inputs))
        program = Program()
        program.add_function("main", function)
        # As in export.py: already Float16, and no optional passes.
        model = ct.convert(program, source="milinternal", convert_to="mlprogram",
                           minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT32,
                           pass_pipeline=ct.PassPipeline.EMPTY, skip_model_load=True)
        description = model.get_spec().description
        names = [[feature.name for feature in group] for group in (description.input, description.state, description.output)]
        if [sorted(group) for group in names] != [sorted(inputs), sorted(states), sorted(self.output_names())]:
            raise SystemExit(f"Unexpected interface: {names}")
        return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks", type=int, default=BLOCKS,
                        help="export only the first blocks, for a pilot. The CPU engine runs the others.")
    parser.add_argument("--rows", type=int, default=MAX_ROWS,
                        help="history length, 25 rows a second. Only the default holds the longest utterance.")
    parser.add_argument("--cache", choices=["slice", "shift", "append"], default="slice",
                        help="slice writes four rows at a moving position. shift moves the whole history, with fixed positions. "
                             "append leaves the history to the caller, as inputs, and returns the new rows.")
    options = parser.parse_args()
    if not 1 <= options.blocks <= BLOCKS:
        raise SystemExit(f"--blocks must be 1 to {BLOCKS}")
    if not 64 <= options.rows <= MAX_ROWS or options.rows % 32:
        raise SystemExit(f"--rows must be a multiple of 32, from 64 to {MAX_ROWS}")
    output = new_output(options.output)
    layout = Layout(options.data)
    graph = StateGraph(options.rows, options.cache)
    model = graph.convert(layout, options.blocks)
    counts = operations(model)
    expected = {"conv": 9 * options.blocks, "write_state": 2 * options.blocks, "softmax": options.blocks,
                "constexpr_blockwise_shift_scale": 8 * options.blocks}
    if options.cache == "append":
        expected |= {"write_state": 0, "read_state": 0}  # No state at all.
    found = {name: sum(count for kind, count in counts.items() if kind.split(".")[-1] == name) for name in expected}
    if found != expected:
        raise SystemExit(f"Unexpected operations: {counts}")
    output.mkdir(parents=True, mode=0o700)
    model.short_description = "Private experimental stateful encoder"
    model.save(str(output / "encoder.mlpackage"))
    manifest = {
        "schema": 1,
        "kind": "state",
        "segments": 1,
        "blocks": options.blocks,
        "rows": options.rows,
        "settings": {"weights": "int4", "activations": "int8", "norm": "layer_norm", "deployment": "iOS18",
                     "blocks": str(options.blocks), "rows": str(options.rows), "cache": options.cache},
        "sources": layout.sources,
        "coremltools": graph.ct.__version__,
        "bytes": sum(f.stat().st_size for f in output.rglob("*") if f.is_file()),
        # With append the same amount is in the inputs of the caller, and there is no state.
        "stateBytes": 0 if options.cache == "append" else options.blocks * HEADS * (2 * PAIRS + HEAD) * options.rows * 2,
        "historyBytes": options.blocks * HEADS * (2 * PAIRS + HEAD) * options.rows * 2,
        "operations": counts,
    }
    # Written last. The runner rejects a folder without it.
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: manifest[key] for key in ("settings", "bytes", "stateBytes", "operations")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
