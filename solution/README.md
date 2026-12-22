# Offline Mandarin speech recognition

Build the C++ command on an Apple silicon Mac with macOS 13.3 or later, Apple Clang with C++20, and the macOS SDK. The command reads raw 16 kHz mono signed 16-bit little-endian PCM from 0.1 to 60 seconds. It writes one line of UTF-8 text to standard output and sends errors to standard error.

Request [model access](https://huggingface.co/sonicgg/local-speech-engine) and sign in with `hf auth login`. Run these commands from the repository root.

~~~sh
tools/bootstrap_assets.sh
solution/build.sh
./solution/asr-engine assets/samples/public_01.pcm
~~~

The compiled engine uses Accelerate, libc++ and libSystem. It runs offline without Python.

## Required model files

The [setup script](../tools/bootstrap_assets.py) checks the five 64 MiB CPU shards against the pinned [manifest](../manifest.json). The engine maps `cpu/0_0_0_0_0.static` through `cpu/0_0_0_0_4.static` read-only. It checks the size and SHA-256 of each shard.

The engine searches `ASR_MODEL`, then `$ASR_ASSETS/model`, then `../assets/model` relative to the executable. Build after running setup so the linker can include the local vocabulary.

## Method and limits

The C++ implementation runs the streaming model with packed 4-bit and 8-bit weights. It computes log-mel features, runs a 24-block acoustic encoder and a 12-block causal decoder, then joins the predicted token bytes. [Implementation notes](DESIGN.md) describe the layout and numerical checks.

- The loader supports this model revision and rejects missing or modified weight files.
- The engine uses energy-based segmentation and greedy decoding. It retains speech across long pauses. Segment boundaries and the final silence pad can change punctuation or the last syllable.
- There is no second-pass language model, speaker identification or context personalization. Very quiet or noisy speech can lose words. Silence may produce an empty line.
- The [sample report](../evaluation_report.json) covers the public cases. The [synthetic report](../synthetic_report.json) records separate local comparisons. These results do not measure real-world accuracy.
