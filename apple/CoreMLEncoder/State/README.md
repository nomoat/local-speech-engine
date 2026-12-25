# Stateful encoder experiment

One Core ML prediction for each 160 ms group, instead of 25. Attention and the history of keys and values are inside the model, in [Core ML state](https://apple.github.io/coremltools/docs-guides/source/stateful-models.html). It answers one question: is that cheaper than the [segmented encoder](../README.md), with the same text?

**Status: measured on one Mac, not on an iPhone.** It is not in the product or the SDK. The lab app has it only in a separate build.

## Mac results at `3caed17`

One recording of 61.5 s in real time, on an M5 Pro. The routes ran forward and then backward. Other work loaded the Mac, more in the second half, so both views are shown:

| Route | CPU, forward half | CPU, mean of both | Group p50 | Process peak + neural memory |
|---|---|---|---|---|
| Product CPU engine | 7.85 s | 8.78 s | – | 163 MiB + 0 |
| 25 segments, `ane` | 4.21 s | 4.74 s | 8.0 ms | 173 + 196 MiB |
| `shift`, 1280 rows, masked | 2.64 s | 2.83 s | 11.4 ms | 165 + 196 MiB |
| **`shift`, 800 rows, masked** | **2.66 s** | **2.69 s** | **7.5 ms** | **123 + 193 MiB** |

- **CPU:** 800 rows used about 37% less than 25 segments and 66% less than the product engine in the forward half. The means say 43% and 69%, but load in the second half exaggerates them.
- **Neural Engine:** a trace had one interval for each of 81 predictions. Each group kept it busy for 6.4 ms, against 2.6 ms for the 25 segments. **So less CPU time does not show less energy.** Energy was not measured.
- **Text:** on 122 segments, 19 of 1,125 character errors in Chinese and 214 of 1,730 word errors in English. The product engine had 19 and 217, the segments 18 and 218. 800 and 1280 rows gave the same text.
- **`slice`:** the plan kept 1,975 of its operations on the CPU, because the Neural Engine does not support its writes. It is correct but not worth more work.

An iPhone can place, prepare and run the model differently. None of these numbers predict it.

## What stays the same

- The stored int4 weights, the int8 activation steps and the built-in `layer_norm`, as in the preferred segmented export.
- Groups of four rows, the complete history of an utterance, and the native rotary table.
- The six groups that `finish` adds. Voice detection, features, the audio projection and the decoder stay on the CPU engine.
- The CPU engine does not allocate its own encoder history here.

Everything is behind `ASR_STATE_EXPERIMENT`, which only this folder sets.

## Design

| Input | Shape | Use |
|---|---|---|
| `x` | 1 × 880 × 1 × 4 | one group from the native front end |
| `cosines`, `sines` | 1 × 1 × 55 × 4 | rows of the native rotary table for this position |
| `mask` | 1 × 1 × 1 × rows | 0 for a visible row, −32768 for a hidden one |
| `begin`, `end` | 4, Int32 | where to write. Only with `--cache slice` |

Each block has two states: keys, 1 × 8 × 110 × rows, and values, 1 × 8 × 128 × rows. Keys omit the padding that is always zero. The output is `x_out`, 1 × 880 × 1 × 4.

**Length.** The default of 1280 rows holds 51.2 s: the 48 s limit and the final padding. All 24 blocks then need 112 MiB of state, for any utterance length. `--rows 800` holds 32 s and 70 MiB. That is enough for the 30 s limit of the Impo voice detection and the final padding, and only for input with such a limit. A longer utterance then fails with an error. History is never cut.

**Two ways to add rows.** `slice` writes four rows at a moving position. `shift` drops the oldest four places and appends, so that every position in the graph is fixed. `shift` rewrites the complete state, which is about 700 MiB for each second of audio at full size. In both, attention reads all places, also the hidden ones. Only `shift` runs on the Neural Engine.

**Reset.** `fresh` takes a new state of zeros for each utterance. `masked` keeps the memory and hides every old row until it is overwritten. Both must give the same result. After any error, the next utterance gets a new state. A group that does not continue the history in the state is an error.

**Pilot.** `--blocks N` puts only the first N blocks in Core ML. The CPU engine runs the others, so the text is still complete.

## Run

Needs an Apple Silicon Mac with macOS 15 or later, and the Python environment from [the main experiment](../README.md#run). `OUT` is a new folder outside any repository. The packages contain private weights.

```sh
cd apple/CoreMLEncoder/State
./build.sh "$OUT/bin"
python export_state.py "$DATA" "$OUT/one" --blocks 1     # then without --blocks
"$OUT/bin/coreml-state" compile "$OUT/one" "$OUT/one-compiled"
"$OUT/bin/coreml-state" plan "$OUT/one-compiled" ane > "$OUT/one-plan.json"
"$OUT/bin/coreml-state" compare "$DATA" "$OUT/one-compiled" cpu "$PCM" 20 fresh
"$OUT/bin/coreml-state" run "$DATA" ane "$OUT/one-compiled" "$PCM" realtime 1 fresh > "$OUT/one-ane.json"
"$OUT/bin/coreml-state" run "$DATA" native - "$PCM" realtime 1 > "$OUT/native.json"
python3 ../report.py "$OUT/native.json" "$OUT/one-ane.json"
```

## Small supplement

`pack_state.py` does for this model what [`pack.py`](../README.md#small-supplement) does for the segments. The supplement leaves out the 192 matrices and records where they are in the eight data files. The device restores the package byte for byte, with one matrix in memory at a time.

```sh
python export_state.py "$DATA" "$OUT/shift-800" --cache shift --rows 800
python pack_state.py "$DATA" "$OUT/shift-800" "$OUT/shift-800.supplement"     # prints its SHA-256
"$OUT/bin/coreml-state" restore "$DATA" "$OUT/shift-800.supplement" "$SHA256" "$OUT/restored"
diff -r "$OUT/shift-800" "$OUT/restored"
```

It accepts only 24 blocks with `--cache shift` and 800 or 1280 rows. The format, `ASRSTAT1`, is separate from that of the segments, and neither tool accepts the other one. Every export has new identifiers, so pack the export that you will ship and use that digest. The [lab app](../Lab/README.md#single-prediction-build) needs 800 rows.

## Check

```sh
python check.py "$OUT/bin/coreml-state" "$DATA" "$OUT/shift-800" "$PCM" ane
```

`check.py` runs one step at a time. It compares every restored byte, and expects damaged supplements to fail without leaving files. It then checks an exact reset, one prediction for each group, the use of the whole recording, and the same utterances as the CPU engine without a lost sentence. It does not measure speed. It removes its temporary folder and prints no transcript.

## Reading the output

- `compare` gives Core ML and the CPU engine the same input to the first block. Each keeps its own history. It reports the error by position in the utterance, so an error that grows with history is visible. It then repeats the first utterance after a longer one. A different result means that old rows leaked, and gives exit code 3. `groupPredictMs` compares one block with 24, but the CPU engine runs between the predictions. Use `run` for performance.
- `run` prints the report of the main experiment. `coreML.predictions` must equal `coreML.groups`. `state` describes the loaded model. Its `allowedUnits` is read back from Core ML, and the tool stops if it differs from the route. `coreMLStates` has the number of new states and the time to create them, which `groupPredictMs` does not include.
- In `plan`, `operationsWithoutDevice` lists operations without a device. The names of routes and the meaning of the numbers are in [the main README](../README.md#what-the-numbers-mean).

## Known risks

- An iPhone can refuse the full model for the Neural Engine, or place state and attention elsewhere.
- An utterance longer than the history is an error. Nothing falls back to the CPU engine.
- The mask makes a short utterance cost as much as a long one.
- The softmax and both products are Float16. The segmented experiment computes them in Float32.
