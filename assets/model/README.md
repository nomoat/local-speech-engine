# Local model files

The [model files](https://huggingface.co/sonicgg/local-speech-engine/tree/main) are public. Install the Hugging Face CLI with `uv tool install huggingface_hub` and run a setup command from the root of your source checkout. Setup checks the length and SHA-256 of every selected file against the pinned [manifest](../../manifest.json). If a file fails verification, move it aside before retrying.

| Command | Model data |
| --- | --- |
| `tools/bootstrap_assets.sh` | Five CPU shards, vocabulary, calibration and voice activity detection |
| `tools/bootstrap_assets.sh --second-pass` | 16 Metal shards, tokenizer, prompt tokens and calibration |
| `tools/bootstrap_assets.sh --context` | Six entity models and a lexicon |
| `tools/bootstrap_assets.sh --portable` | ONNX graph and portable FP32 weights |
| `tools/bootstrap_assets.sh --tinyasr` | [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) for Chinese and English with its voice detector, about 90 MB. Not part of `--all`. |
| `tools/bootstrap_assets.sh --all` | All 38 model files |

Append `--offline` to require files that are already installed. To use a complete local [Hugging Face checkout](https://huggingface.co/sonicgg/local-speech-engine/tree/main), add `--from-dir ../HuggingFace`. This also works without a network connection.

| Model directory | Local path |
| --- | --- |
| `cpu/` | `assets/model/cpu/` |
| `common/` | `assets/model/common/` |
| `metal/` | `assets/model/metal/` |
| `context/` | `assets/model/context/` |
| `vad/` | `vad/weights/` |
| `weights/` and `network.onnx` | `safetensors-demo/` |

The default command also prepares the local headers and vocabulary used to build the static iOS library and export portable weights. Git ignores these generated files.

Set `ASR_MODEL` to a directory containing `common/` and `cpu/` or set `ASR_ASSETS` to a directory containing `model/`. The second pass reads `metal/` under the model directory. Use `ASR_NONSTREAM_WEIGHTS` or `ASR_NONSTREAM_TOKENIZER` to select individual locations.
