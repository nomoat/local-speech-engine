# Second-pass recognition on Apple silicon

Transcribe a file directly or refine a streaming preview with a separate MLX recognizer. It adds punctuation, formats numbers, and accepts hints for names and specialist terms. It reads raw 16 kHz mono signed 16-bit little-endian PCM.

## Setup

Install uv, then run the following commands from the project root to download the [model files](https://huggingface.co/sonicgg/local-speech-engine).

~~~sh
uv tool install huggingface_hub
nonstream/setup.sh --download
~~~

Setup prepares Python 3.13, installs [the pinned libraries](requirements.txt), and downloads the second-pass data. The [manifest](../manifest.json) pins 16 Metal files, the tokenizer, prompt tokens and shared calibration. With a local model directory and cached Python dependencies, use the offline path.

~~~sh
tools/bootstrap_assets.sh --second-pass --from-dir ../HuggingFace
nonstream/setup.sh --offline
~~~

The default data directories are `assets/model/metal/` and `assets/model/common/`. Set `ASR_MODEL` to a folder containing both. You can select the Metal folder with `--weights` or `ASR_NONSTREAM_WEIGHTS` and the tokenizer with `--tokenizer` or `ASR_NONSTREAM_TOKENIZER`. The recognizer checks the file sizes and SHA-256 digests each time it loads.

## Transcribe

~~~sh
./nonstream/asr-nonstream assets/samples/public_01.pcm
./nonstream/asr-nonstream --spoken assets/samples/public_*.pcm
ffmpeg -loglevel error -i meeting.m4a -ar 16000 -ac 1 -f s16le - | ./nonstream/asr-nonstream -
./nonstream/asr-nonstream --hotword "Ada" --json meeting.pcm
./nonstream/asr-nonstream --jsonl meeting.pcm > meeting.jsonl
~~~

The default output keeps the formatted form of an annotated number. `--spoken` keeps the spoken form and the fillers marked by the model. A single process can handle multiple files. It starts each file with a new decoding state.

`--json` returns one record per file, including the joined text, raw model output and each segment's start and end sample. `--jsonl` writes each segment as it finishes. Its `input_index` starts at zero. Divide a sample index by 16,000 to get seconds. Each range includes its start and excludes its end. Segment boundaries do not identify individual word times.

Repeat `--hotword` for several spellings. To find names in local notes, run `tools/bootstrap_assets.sh --context` and pass `--context-file names.txt`. The command reads up to 4,096 characters of that file. `--context-root` selects another [entity model directory](../docs/MODEL_CAPABILITIES.md#entity-extraction).

Manual and extracted terms share a limit of **1,024 characters**. The recognizer trims whitespace, removes duplicate terms and counts one separator between terms. It rejects longer lists. The recognizer does not inspect the clipboard or active editor. A wrong hint can change a correct result.

## Python interface

~~~python
from pathlib import Path
from nonstream.recognizer import Recognizer

model = Recognizer()
print(model.transcribe(Path("assets/samples/public_01.pcm").read_bytes()))
with open("meeting.pcm", "rb") as audio:
    for segment in model.segments(audio, hotwords=["Ada"]):
        print(segment.start_sample / 16000, segment.text, flush=True)
~~~

The recognizer looks for a quiet point in the last four seconds of each 18.5-second window. Speech can cross a cut. If generation exceeds 256 tokens or returns incomplete number annotations, it retries shorter pieces. A persistent failure in a short piece raises an error.

## Pipe protocol

[serve.py](serve.py) loads once for the [live driver](../live/). It denies network access before reading model files or audio. Each request is a one-byte type, a four-byte unsigned little-endian payload length, then the payload. The maximum payload is 4,000,000 bytes.

| Type | Payload | Action |
| --- | --- | --- |
| `S` | `{"id":1,"hotwords":["Ada"]}` | Start a sentence. A new start discards an unfinished sentence. |
| `A` | PCM bytes | Append audio. |
| `E` | Empty | Finish and return the result. |
| `C` | Empty | Discard this sentence. |

Replies are newline-delimited JSON. `{"ready":true}` indicates that the model loaded. An end request returns the sentence ID and either `text` and `segments` or an `error`. Closing the input ends the process.

## Model and measurements

The acoustic encoder has 24 layers and 1,024 channels. Two convolutions reduce the frame rate. Groups of 96 rows attend to their own and earlier groups. Each four rows produce one 1,536-channel audio vector. The 29-layer text decoder uses 12 query heads and two key/value heads per layer. The model shares a 155,136-row embedding table with the output projection. The [weight reader](weights.py) keeps 311 projections in 4-bit form and expands individual embedding rows as needed.

The following historical medians cover five runs per clip on a 64 GB Apple M5 Pro with MLX 0.32.0. The model was already loaded. Input came from synthesized recordings.

| Audio | Output characters | No hints | 10 hints | 200 hint characters |
| ---: | ---: | ---: | ---: | ---: |
| 2.9 s | 13 | 0.11 s | 0.12 s | 0.15 s |
| 4.1 s | 16 | 0.17 s | 0.17 s | 0.20 s |
| 7.3 s | 28 | 0.25 s | — | — |
| 10.4 s | 41 | 0.31 s | 0.27 s | 0.29 s |
| 14.8 s | 57 | 0.34 s | — | — |
| 18.0 s | 69 | 0.43 s | 0.42 s | 0.43 s |

Loading took about 0.5 seconds. GPU memory settled near 1.06 GB and peaked at 1.76 GB. The [three sample results](evaluation.json) matched after normalization. In the [synthetic comparison](validation.json), 78 of 80 clips matched the script when punctuation and case were ignored. The combined recording had three edits in 1,367 characters. These numbers describe a particular setup and do not measure human speech in noisy environments.
