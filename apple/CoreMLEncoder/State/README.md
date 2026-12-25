# Stateful encoder experiment

One Core ML prediction for each 160 ms group, instead of 25. Attention and the history of keys and values are inside the model, in [Core ML state](https://apple.github.io/coremltools/docs-guides/source/stateful-models.html). It answers one question: is that cheaper than the [segmented encoder](../README.md), with the same text?

**Status: research code, one block checked on a Mac.** At `27138cf`, one block matched the CPU engine with a relative error of about 0.01, which did not grow with history, and resets were exact. With `shift`, a trace had one Neural Engine interval for each of 142 predictions, about 0.44 ms each. With `slice`, attention stayed on the CPU. The full 24 blocks, `run`, text quality, speed and memory are not measured, and nothing ran on an iPhone. It is not in the product, the SDK or the Lab app.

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

**Length.** The default of 1280 rows holds 51.2 s: the 48 s limit and the final padding. All 24 blocks then need 112 MiB of state, for any utterance length. Fewer rows are for experiments. `--rows 800` holds 32 s, enough for the 30 s limit of the Impo voice detection and the final padding. A longer utterance then fails with an error. History is never cut.

**Two ways to add rows.** `slice` writes four rows at a moving position. `shift` drops the oldest four places and appends, so that every position in the graph is fixed. `shift` rewrites the complete state, which is about 700 MiB for each second of audio at full size. In both, attention reads all places, also the hidden ones. Use `shift` to measure the Neural Engine, because of the result above.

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

- `compare` gives Core ML and the CPU engine the same input to the first block. Each keeps its own history. It reports the error by position in the utterance, so an error that grows with history is visible. It then repeats the first utterance after a longer one. A different result means that old rows leaked, and gives exit code 3. `groupPredictMs` compares one block with 24, but the CPU engine runs between the predictions. Use `run` for performance.
- `run` prints the report of the main experiment. `coreML.predictions` must equal `coreML.groups`. `allowedUnits` is read back from the loaded model. The tool stops if it differs from the route. `coreMLStates` has the number of new states and the time to create them, which `groupPredictMs` does not include.
- In `plan`, `operationsWithoutDevice` lists operations without a device. The names of routes and the meaning of the numbers are in [the main README](../README.md#what-the-numbers-mean).

## Known risks

- Core ML can refuse to compile the full model for the Neural Engine, or place state and attention elsewhere. Then one large model can lose what the segments have.
- The mask makes a short utterance cost as much as a long one.
- 112 MiB of state adds to the memory of the model. The segments keep a CPU history instead.
- The softmax and both products are Float16. The segmented experiment computes them in Float32.

If the full model is not clearly cheaper with equal text, keep the segments and leave this out of main.
