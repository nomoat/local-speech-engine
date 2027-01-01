# Local Speech Engine

Transcribe speech on an Apple silicon Mac. Dictate into a text field with **Voxt Local**, feed a live PCM stream to the command line, or process a recording offline. The recognizers run on the device.

[Mac app](macos/Voxt/) · [Command line](solution/) · [Live audio](live/) · [iOS library](apple/VoiceLocalASR/) · [Model files](https://huggingface.co/sonicgg/local-speech-engine)

## Dictate on a Mac

Download [Voxt-Local.dmg](https://github.com/nomoat/local-speech-engine/releases/latest/download/Voxt-Local.dmg), drag **Voxt Local** to Applications and open it. It needs Apple silicon and macOS 14 or later. The app recognizes Chinese and English offline with Telegram's [TinyASR](https://github.com/dkaraush/tinyasr). The Doubao model for Mandarin is an [optional download](macos/Voxt/README.md#add-the-doubao-model). Allow microphone access. Enable Accessibility for a single-key shortcut and automatic text insertion.

1. Focus a text field and tap **Fn**. Choose **Right ⌘** in Settings → Shortcut if you prefer.
2. Speak at your own pace. Live text appears in the field or the overlay. Click **中 / EN** beside the overlay to change the language. After each pause, Voxt reads the sentence again and corrects it.
3. Tap the shortcut again or press **Return** to finish. **Esc** cancels insertion. Open **History** to recover the transcript.

The [Mac guide](macos/Voxt/README.md) covers permissions, local storage, recovery, and building from source.

## Transcribe a file

Use an Apple silicon Mac with macOS 13.3 or later for the C++ command. Use Xcode Command Line Tools to build the executable. Setup uses Python 3 and the Hugging Face CLI.

```sh
git clone https://github.com/nomoat/local-speech-engine.git
cd local-speech-engine
uv tool install huggingface_hub
tools/bootstrap_assets.sh
solution/build.sh
./solution/asr-engine assets/samples/public_01.pcm
```

The sample returns one line of Mandarin text. To convert a recording, install FFmpeg and run the following commands. The file command accepts 0.1 to 60 seconds of headerless, mono, 16 kHz signed 16-bit little-endian PCM.

```sh
tools/make_pcm.sh recording.m4a recording.pcm
./solution/asr-engine recording.pcm
python3 tools/stream_pcm.py recording.pcm
```

For longer recordings, use [asr-live](live/). It reads a file or standard input, divides the audio into utterances, and prints one final line per utterance with `--text`.

```sh
live/build.sh
live/asr-live --text --no-second-pass recording.pcm
```

## Add a second pass

Follow the [setup instructions](nonstream/README.md#setup) to install the Metal weights, tokenizer, and Python environment. You can transcribe whole utterances directly or refine the live output.

```sh
./nonstream/asr-nonstream --hotword "Ada" --jsonl recording.pcm
live/asr-live --text --hotword "Ada" < recording.pcm
```

The [voice detector](vad/) decides when speech starts and ends. The [streaming engine](solution/) emits partial text while you speak. The [second pass](nonstream/) reads the same audio and can replace each completed sentence. If the second pass fails, the driver keeps the streaming text.

## Choose a model

| Use | Files | Setup |
| --- | --- | --- |
| Live text or a short file | Five CPU shards, 320 MiB | `tools/bootstrap_assets.sh` |
| Sentence boundaries | VAD weights, 1.1 MB | `tools/bootstrap_assets.sh` |
| Punctuation, numbers, and spelling hints | 16 Metal shards, 1.13 GB, and a 12 MB tokenizer | [Second pass](nonstream/README.md#setup) |
| Entity extraction | Six taggers and a lexicon, 171 MB | `tools/bootstrap_assets.sh --context` |
| MLX or ONNX Runtime | FP32 weights and graph, 2.48 GB | `tools/bootstrap_assets.sh --portable` |

[GitHub](https://github.com/nomoat/local-speech-engine) holds the source, docs, and app releases. [Hugging Face](https://huggingface.co/sonicgg/local-speech-engine) holds the model downloads. The [manifest](manifest.json) pins file sizes, checksums, and revisions. Setup checks existing files before downloading anything. Use `--offline` to check local files without downloading, or `--all` to prepare all 38 model files. If you already have a full local model directory, run `tools/bootstrap_assets.sh --all --from-dir ../HuggingFace` to use it offline.

## Developer guides

- [Model capabilities](docs/MODEL_CAPABILITIES.md) includes optional entity extraction and input limits.
- [Engine design](solution/DESIGN.md) describes the encoder, decoder, and packed arithmetic. See the [network diagram](safetensors-demo/network.svg) and [MLX and ONNX examples](safetensors-demo/).
- [Linux server](linux/) runs both recognizers on an x86-64 processor for a client on the Mac. This is an experiment.
- [VoiceLocalASR](apple/VoiceLocalASR/) provides an arm64 iOS library. [Core ML experiments](apple/CoreMLEncoder/) explore stateful encoding and [starting on the CPU during model loading](apple/CoreMLEncoder/EarlyVoice/).
- [Model files](assets/model/README.md) lists local paths and environment variables.

## Measurements and limits

The [sample report](evaluation_report.json) records three matching transcripts. In an [80-clip synthetic comparison](synthetic_report.json), character error rate was 3.71% against the spoken scripts. The recordings came from speech synthesis. These numbers do not estimate accuracy for microphones, accents, distant speakers, or noisy rooms.

The Mac app includes [Voxt components under the MIT license](macos/Voxt/LICENSE). That license covers those components only. [TinyASR](third_party/tinyasr/LICENSE) and its models are under Apache 2.0, and [Silero VAD](third_party/SileroVAD-LICENSE.txt) is under MIT.
