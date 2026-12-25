#!/usr/bin/env python3
"""Research only: the recommended stateful encoder with each attention head on its own.

usage: export_heads.py <folder with the eight verified data files> <new output folder> <split|channels>

Apple advises to split the heads and to avoid copies for the Neural Engine:
https://machinelearning.apple.com/research/neural-engine-transformers
This asks if that lowers the Neural Engine time of one prediction. The control is
    export_state.py ... --cache shift --rows 800

Everything outside the attention products is that model: weights, states, inputs,
mask, rotary positions, scale and the order of the output. So the same tools run
it. The manifest has the layout in "attention".

split     The same products as the control, for one head at a time.
channels  Apple's [batch, channels, 1, time] layout with its einsum and a softmax
          over the channels. Only the four new rows are transposed.

A complete Apple layout would keep the keys as [batch, time, 1, channels]. The
states here have time last, so that needs a transposed copy of the whole history
for each group. "channels" computes the transposed scores instead.
"""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from export_state import BLOCKS, HEAD, HEADS, PAIRS, StateGraph, write
from export import HIDDEN, ROWS, Layout, new_output

HISTORY = 800
RESTORE_LIMIT = 1 << 20  # kMaxOther in PackageRestore.mm, for model.mlmodel.


class SplitHeads(StateGraph):
    shapes = {"query": [1, 1, 2 * PAIRS, ROWS], "keys": [1, 1, 2 * PAIRS, HISTORY], "values": [1, 1, HEAD, HISTORY],
              "weights": [1, 1, ROWS, HISTORY]}

    def attend(self, query, keys, values, mask):
        mb = self.mb
        # One constant for all heads keeps the model description small.
        yes, no, last = mb.const(val=True), mb.const(val=False), mb.const(val=-1)
        joined = []
        for q, k, v in zip(*(mb.split(x=x, split_sizes=[1] * HEADS, axis=1) for x in (query, keys, values))):
            scores = mb.add(x=mb.matmul(x=q, y=k, transpose_x=yes, transpose_y=no), y=mask)
            joined.append(mb.matmul(x=v, y=mb.softmax(x=scores, axis=last), transpose_x=no, transpose_y=yes))
        return mb.reshape(x=mb.concat(values=joined, axis=1), shape=[1, HIDDEN, 1, ROWS])


class ChannelsFirst(StateGraph):
    shapes = {"query": [1, ROWS, 1, 2 * PAIRS], "keys": [1, 2 * PAIRS, 1, HISTORY], "values": [1, HEAD, 1, HISTORY],
              "weights": [1, HISTORY, 1, ROWS]}

    def attend(self, query, keys, values, mask):
        mb = self.mb
        swap, channel, product = mb.const(val=[0, 3, 2, 1]), mb.const(val=1), mb.const(val="nchw,nwhu->nchu")

        def heads(x, width, rows):
            # Heads and channels are neighbors, so this only renames dimensions.
            return mb.split(x=mb.reshape(x=x, shape=[1, HEADS * width, 1, rows]), split_sizes=[width] * HEADS, axis=1)

        joined = []
        for q, k, v in zip(heads(query, 2 * PAIRS, ROWS), heads(keys, 2 * PAIRS, HISTORY), heads(values, HEAD, HISTORY)):
            scores = mb.einsum(values=(mb.transpose(x=q, perm=swap), k), equation=product)  # [1, 4, 1, rows]
            weights = mb.softmax(x=mb.transpose(x=mb.add(x=scores, y=mask), perm=swap), axis=channel)
            joined.append(mb.einsum(values=(v, weights), equation=product))  # [1, 128, 1, 4]
        return mb.concat(values=joined, axis=1)


LAYOUTS = {"split": SplitHeads, "channels": ChannelsFirst}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("layout", choices=LAYOUTS)
    options = parser.parse_args()
    output = new_output(options.output)
    layout = Layout(options.data)
    graph = LAYOUTS[options.layout](HISTORY, "shift")
    write(graph, layout, BLOCKS, output, softmaxes=HEADS,
          attention={"layout": options.layout, "headsPerProduct": 1, "shapes": graph.shapes})
    size = (output / "encoder.mlpackage/Data/com.apple.CoreML/model.mlmodel").stat().st_size
    if size > RESTORE_LIMIT:
        print(f"Note: model.mlmodel has {size} bytes. The restore code accepts {RESTORE_LIMIT}, so compile this export directly.")


if __name__ == "__main__":
    main()
