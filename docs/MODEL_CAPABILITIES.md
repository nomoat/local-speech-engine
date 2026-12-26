# Offline speech tools

Start with the tool that fits your input. The audio tools take headerless 16 kHz mono PCM with signed little-endian 16-bit samples. Inference runs locally. The commands below read files or standard input and leave your microphone, clipboard, and active editor alone.

| Tool | Input | Output |
| --- | --- | --- |
| [Streaming recognition](../solution/) | PCM in small blocks | A growing transcript and a final line |
| [Second pass](../nonstream/) | A recording and optional spelling hints | Text with punctuation and formatted numbers |
| [Voice activity detection](../vad/) | PCM | Speech probability every 10 ms and optional boundary events |
| [Entity extraction](../tools/context_ner.py) | UTF-8 text | Names, places, organizations, and domain terms |

## Live recognition

```sh
python3 tools/stream_pcm.py assets/samples/public_01.pcm
python3 tools/stream_pcm.py --second-pass assets/samples/public_01.pcm
./solution/asr-engine assets/samples/public_01.pcm
```

The replay tool sends 20 ms of PCM and waits for a reply before sending the next packet. Each `text` value replaces the previous preview. A final response drains pending text and resets the utterance. Use files up to 48 seconds for single-utterance streaming. The standalone file command accepts 0.1 to 60 seconds.

| Sample | Audio sent at first text | Updates before the final response |
| --- | ---: | ---: |
| public_01 | 500 ms | 9 |
| public_02 | 500 ms | 8 |
| public_03 | 660 ms | 6 |

These figures measure the position in the input. Microphone startup and UI latency are separate. With `--second-pass`, the replay tool runs a separate recognizer at the end of the file. For continuous input, [asr-live](../live/) keeps a recognizer loaded and processes each sentence as it ends.

## Whole sentences

```sh
./nonstream/asr-nonstream --hotword "Ada" recording.pcm
./nonstream/asr-nonstream --context-file names.txt recording.pcm
```

Use `--spoken` for spoken number forms and fillers. Use `--jsonl` for one record per segment, with start and end sample indices. The second pass splits long audio at a low-energy point within 18.5 seconds. Hints affect this pass only and may be ignored.

## Entity extraction

Run `tools/bootstrap_assets.sh --context` to install six entity models and a lexicon in `assets/model/context/`, or point `--root` at a folder that contains `ner_model/` and `lexicon.json.gz`. No download runs automatically.

```sh
python3 tools/context_ner.py --model general < notes.txt
python3 tools/context_ner.py --model general --segmented < segmented.txt
./solution/asr-engine assets/samples/public_01.pcm | python3 tools/context_ner.py
```

| Model | Labels | Terms |
| --- | --- | --- |
| `general` | PER, LOC, ORG, NZ | People, places, organizations, other names |
| `video` | VIDEO | Films and television |
| `car` | CAR | Vehicles |
| `digi` | DigiPro | Consumer electronics |
| `food` | FOOD | Dishes and ingredients |
| `med` | MED | Medicines |

By default, all six models process each line. The result is a JSON array of matches with the model, label, text, and a zero-based, end-exclusive range in Unicode code points. Overlaps across models are allowed. The segmenter uses a frequency dictionary and an optional local `user.txt` word list. The tagger uses a linear-chain conditional random field and Viterbi decoding. In segmented mode, offsets exclude the spaces used as separators.

## Speech boundaries

The [VAD](../vad/README.md) maintains filterbank and recurrent state across chunks. The main window marks speech when at least 24 of the last 48 scores reach 0.5 and marks silence when at least 193 of 208 scores fall below 0.5. A shorter tail rule handles brief utterances near the end of input.

For precomputed scores, [vad_v4_scores.py](../tools/vad_v4_scores.py) reads one number per line. Output positions count input scores. The windows reset on each transition. An `eof` event means input ended during speech.

```sh
python3 -c 'print("1\n"*48 + "0\n"*208, end="")' | python3 tools/vad_v4_scores.py
```

The iOS streaming library prefers a pause after 10 seconds and flushes by 30 seconds. The file command looks for quiet cuts. The live driver uses VAD and can ask a second process to refine the text.

## File sizes

The CPU shards and FP32 tensors represent the same streaming model. The FP32 file holds 618,801,008 values and a 91,136-byte header. Expanding a quantized matrix makes it easier to use across frameworks but cannot recover lost precision. The Metal files hold a separate network for the second pass.
