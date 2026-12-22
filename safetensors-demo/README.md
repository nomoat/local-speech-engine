# Portable streaming model

Use the same FP32 weights with MLX or ONNX Runtime. The [network diagram](network.svg) shows the acoustic encoder and decoder. The [graph in JSON](network.onnx.json) lists intermediate shapes, operators and tensor offsets.

## Setup

From the project root, run `tools/bootstrap_assets.sh --portable` after obtaining [model access](https://huggingface.co/sonicgg/local-speech-engine). Supply raw 16 kHz mono signed 16-bit little-endian PCM. Each file starts with an empty state and returns one line of UTF-8 text.

| File | Contents |
| --- | --- |
| `weights/model.safetensors` | 882 named FP32 tensors in 2,475,295,168 bytes |
| `weights/config.json` | Layer counts, attention heads, activation steps, and control IDs |
| `weights/vocab.json` | 64,000 token byte strings stored in Base64 to preserve partial UTF-8 |
| `network.onnx` | ONNX graph with external tensor offsets into the Safetensors file |

## MLX on Apple silicon

~~~sh
uv run --no-project --with mlx==0.32.0 python safetensors-demo/infer_mlx.py assets/samples/public_01.pcm
~~~

The [MLX example](infer_mlx.py) runs on CPU. It accepts files from 0.1 to 60 seconds, supports multiple file arguments, and splits long audio into shorter segments. Use `--weights` for an alternate folder with the three weight files. MLX does not need the ONNX graph.

## ONNX Runtime on CPU

~~~sh
mkdir -p build.onnx
npm install --prefix build.onnx --no-save onnxruntime-node@1.30.0
NODE_PATH="$PWD/build.onnx/node_modules" node safetensors-demo/infer_onnx.cjs assets/samples/public_01.pcm
~~~

The [Node.js example](infer_onnx.cjs) accepts clips up to 18.5 seconds. Keep `network.onnx` next to the `weights/` folder. The graph uses IR 8 and opset 17. Each external initializer identifies the file, offset and byte count for a tensor. The script concatenates token bytes before decoding UTF-8.

## Inspect or export

The [exporter](export.py) writes matrices in output-by-input order. Convolution kernels use output channel, input channel, height and width. The decoder shares the token embeddings and output projection. Expanding 4-bit and 8-bit matrices to FP32 removes storage padding and applies per-channel scales and offsets. It cannot recover precision lost to quantization.

To create a separate set of FP32 files, select a new directory with room for about 2.48 GB.

~~~sh
tools/bootstrap_assets.sh
uv run --no-project --python 3.13 --with numpy python safetensors-demo/export.py . safetensors-demo/weights-rebuilt
~~~

[export_network.py](export_network.py) generates the JSON graph using the Python standard library. Add `--binary` to generate ONNX with the `onnx` and `protobuf` packages. The graph contains 3,474 nodes across 45 operator types. [SHA256SUMS](SHA256SUMS) covers the three portable weight files.
