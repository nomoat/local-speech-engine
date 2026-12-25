#!/usr/bin/env python3
"""Make a small supplement from an existing export of the stateful encoder.

usage: pack_state.py <folder with the eight verified data files> <export> <new supplement file>

The export needs all 24 blocks, --cache shift and 800 or 1280 rows. As in
pack.py, the 192 matrices are left out, because the app has their bytes in
another order. `coreml-state restore` rebuilds the export byte for byte. Each
export has new identifiers, so each one needs its own supplement. The file
contains private data: keep it outside any repository.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as Record

sys.dont_write_bytecode = True

from export_state import BLOCKS, StateGraph, query_order
from export import HIDDEN, Layout, new_output, operations
from pack import LIMIT, PACKAGE, check_tree, dense, write_private

import numpy as np

MAGIC = b"ASRSTAT1"
FILES = [f"encoder.mlpackage/{name}" for name in PACKAGE] + ["manifest.json"]


def check_model(folder, manifest, layout):
    """The model, its manifest and the data files must describe the same thing."""
    rows, settings = manifest.get("rows"), manifest.get("settings", {})
    expected = {"weights": "int4", "activations": "int8", "norm": "layer_norm", "deployment": "iOS18",
                "blocks": str(BLOCKS), "rows": str(rows), "cache": "shift"}
    if rows not in (800, 1280) or manifest.get("blocks") != BLOCKS or settings != expected:
        raise SystemExit("Only the complete encoder with --cache shift and 800 or 1280 rows can be reduced")
    if (manifest.get("schema"), manifest.get("kind"), manifest.get("segments")) != (1, "state", 1) or manifest.get("sources") != layout.sources:
        raise SystemExit("The export does not match these data files")
    graph = StateGraph(rows, "shift")
    spec = graph.ct.utils.load_spec(str(folder / "encoder.mlpackage"))
    inputs, states = graph.interface(BLOCKS)
    found = {f.name: list(f.type.multiArrayType.shape) for f in spec.description.input}
    found |= {f.name: list(f.type.stateType.arrayType.shape) for f in spec.description.state}
    if found != {name: list(value.sym_shape) for name, value in {**inputs, **states}.items()}:
        raise SystemExit("The model does not have the shapes in its manifest")
    if operations(Record(get_spec=lambda: spec)) != manifest.get("operations"):
        raise SystemExit("The model does not have the operations in its manifest")


def split(content, layout):
    """The position of each matrix, and the bytes between them."""
    order, found, end = query_order(), [], 0
    for b in layout.blocks:
        # In the order of the graph, so that each search is short.
        for matrix in (b.up, b.down, b.qkv, b.attention_out, b.gate, b.pointwise, b.up2, b.down2):
            data, query = dense(layout, matrix), matrix is b.qkv
            outputs, inputs = matrix.codes.shape
            if query:
                data = np.frombuffer(data, np.uint8).reshape(3 * HIDDEN, -1)[order].tobytes()
            at = content.find(data, end)
            if at < 0:
                raise SystemExit("A matrix is missing in the exported weights, or in another order")
            end = at + len(data)
            found.append(({"at": at, "shard": matrix.position.shard, "offset": matrix.position.start, "inputs": inputs,
                           "outputs": outputs, "order": "query" if query else "stored"}, end))
    starts = [0] + [end for _, end in found]
    ends = [entry["at"] for entry, _ in found] + [len(content)]
    return [entry for entry, _ in found], b"".join(content[a:b] for a, b in zip(starts, ends))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    output = new_output(options.output)
    if output.is_relative_to(options.export.resolve()):
        raise SystemExit("Choose an output file outside the export")
    layout = Layout(options.data)
    check_tree(options.export, FILES)
    manifest = json.loads((options.export / "manifest.json").read_text())
    check_model(options.export, manifest, layout)

    entries, payload, total = [], [], 0
    for name in FILES:
        content = (options.export / name).read_bytes()
        matrices, rest = split(content, layout) if name.endswith("weight.bin") else ([], content)
        entries.append({"path": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(), "matrices": matrices})
        payload.append(rest)
        total += len(content)
    header = json.dumps({"schema": 1, "sources": layout.sources, "settings": manifest["settings"], "files": entries},
                        sort_keys=True, separators=(",", ":")).encode()
    result = MAGIC + struct.pack("<I", len(header)) + header + b"".join(payload)
    if len(result) > LIMIT:
        raise SystemExit(f"The supplement has {len(result)} bytes, more than the limit of {LIMIT}")
    write_private(output, result)
    print(json.dumps({"kind": "pack", "settings": manifest["settings"], "supplementBytes": len(result),
                      "headerBytes": len(header), "exportBytes": total, "matrices": layout.matrices,
                      "sha256": hashlib.sha256(result).hexdigest()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
