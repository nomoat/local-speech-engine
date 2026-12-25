# Stateful encoder experiment

One Core ML prediction for each 160 ms group, instead of 25. Attention and the history of keys and values are inside the model, in [Core ML state](https://apple.github.io/coremltools/docs-guides/source/stateful-models.html). It answers one question: is that cheaper than the [segmented encoder](../README.md), with the same text?

**Recommended: `--cache shift --rows 800` with `masked` resets**, for input that ends an utterance after 30 s, as the Impo voice detection does. The defaults of the tools are older: `slice`, 1280 rows and `fresh`. So always name these options.

**Status: measured on one M5 Pro Mac, and once on one iPhone.** It is not in the product or the SDK. The [lab app](../Lab/README.md) has it in a separate build. Its [first iPhone comparison](#one-iphone-comparison-at-d1a482a) has one run of each route.

## Mac results at `73a8295`

One recording of 61.5 s in real time. All Core ML routes used the same 800-row model with masked resets. The order was mirrored, and no run was left out. The names are the compute units that Core ML was allowed to use.

| Route | Runs | Process CPU | Against `native` | Group p50 | Last end of speech to text |
|---|---|---|---|---|---|
| `native`, the product engine | 2 | 7.91 s | – | – | 106 ms |
| **`ane`** | 2 | **2.79 s** | **−65%** | 7.5 ms | 72 ms |
| `all` | 2 | 2.75 s | −65% | 7.5 ms | 77 ms |
| `gpu` | 2 | 10.78 s | +36% | 21.7 ms | 160 ms |
| `cpu` | 1 | 9.11 s | +15% | 14.7 ms | 115 ms |

- **Load:** other programs used the Mac unevenly, most in the last `ane` run. The first pair gives −66% and the last one −64%.
- **Neural Engine:** `ane` permits it but does not prove it. Separate traces of a short recording had one hardware interval for each of 81 predictions, with `ane` and with `all`. This shows that it did work for every prediction, not that every operation ran there.
- **Text:** all routes made 136 updates and cut at the same places. `ane` and `all` differed from `native` by one character.
- **Memory:** the process peak was 146 MiB with `ane` and 167 MiB with `native`. The system lists another 193 MiB of neural memory for `ane` in a separate account. The two are not one total.
- **Preparation, not part of the runs above:** a full run of the [lab app's run logic](../Lab/README.md) on this Mac, without its compiled models but with the system caches left as they were, took 250 ms to restore, 243 ms to compile, 6.00 s to load and 205 ms to warm up. The load can include preparation by the system. The two `ane` runs in the table loaded the model again in 0.119 s and 0.295 s. A device may have to prepare it more than once.

**Less CPU time does not mean less energy.** Energy was not measured. An iPhone can place, prepare and run the model differently, so none of these Mac numbers predict it.

## One iPhone comparison at `d1a482a`

Version 0.1 of the lab app ran each route once on one iPhone, with the 800-row model and masked resets. The recording, the installed app and the system version were the same, and the voice detection cut at the same three places. The CPU engine ran first. The Core ML run started about 7 h 55 min later, so the conditions were not the same.

| | CPU engine | Core ML, CPU and Neural Engine allowed |
|---|---|---|
| Process CPU for 61.53 s of audio | 21.58 s | 11.69 s |
| Share of one core | 35.08% | 19.00% |
| First text | 767 ms | 836 ms |
| Last audio to last text | 81 ms | 226 ms |
| Highest sampled footprint | 173.5 MiB | 527.7 MiB |

- **CPU time** of the process was 45.8% lower while it transcribed. Work in system services is not counted. The Mac had about 65%. Neither number predicts the other.
- **Delay** grew. First text came 69 ms later and the end 145 ms later.
- **Predictions** were 401, one for each group. The median was 22.1 ms, the 95th percentile 25.5 ms and the longest 32.1 ms.
- **The load** took 37.55 s, before the measured audio, with 1.27 s of process CPU. The compiled files of the app were already in its cache. This is one value. Nothing shows what the system did in that time, or how long another load takes.
- **Memory** of 386 MiB was listed by the system as neural memory. On this iPhone it is inside the footprint of the process, so do not add it to the 527.7 MiB.
- **Text** had 136 updates and 3 final texts on both routes. The final texts differ by one punctuation mark.

There was no reversed order, no hardware trace and no energy measurement. "Allowed" does not show which hardware ran a prediction. [The lab app page](../Lab/README.md#first-iphone-run-at-d1a482a) has all values.

## Long recording at `d1a482a`

Seven synthetic recordings, joined with pauses to 16 min 51.84 s, ran without a break on the same Mac: `native` once, and `ane` three times in one process. This was a fast replay with the real voice detection, so it says nothing about delay in real time.

- **Segments:** both routes made 54, with the same starts, ends and reasons. The longest had 25.29 s. None was empty.
- **Repeats:** the three `ane` passes gave the same text at the same places, with one prediction for each of 6,511 groups in each pass. So no effect of old state was seen after a masked reset.
- **Text:** 17 of the 54 segments differed from `native`, by 55 characters in total.

| Errors | `native` | `ane` |
|---|---|---|
| Chinese characters, real segments | 13 of 1,125 | 13 of 1,125 |
| Chinese characters, 122 fixed segments | 19 | 19 |
| English words, real segments | 242 of 1,730 | 236 of 1,730 |
| English words, 122 fixed segments | 217 | 214 |

The fixed segments are those of the next section. Compare the routes only within one row. The real cuts gave fewer errors in Chinese and more in English, for both routes, so this does not come from Core ML. These are the same few synthetic recordings and do not predict real meetings.

## Earlier results at `3caed17`

The encoder is the same. These answer questions that were not measured again:

- **Against 25 segments,** in one series with less load in its first half: 2.66 s of CPU time against 4.21 s, about 37% less. The mean of both halves says 43%, but the later load exaggerates it.
- **Neural Engine time:** each group kept it busy for 6.4 ms with 800 rows, 10.2 ms with 1280 rows, and 2.6 ms with the 25 segments, which were traced earlier, at `d282c18`. So this encoder moves work to the Neural Engine and also adds some.
- **Quality:** on 122 synthetic segments, 19 of 1,125 character errors in Chinese and 214 of 1,730 word errors in English. The product engine had 19 and 217, the segments 18 and 218. The differences are too small to rank them. 800 and 1280 rows gave the same text.
- **`slice`:** correct, but on this Mac the plan kept 1,975 of its operations on the CPU, because it offered no Neural Engine for the writes at a moving position.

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
| `keys_NN`, `values_NN` | 1 × 8 × 110 × rows, 1 × 8 × 128 × rows | the history of block NN. Only with [`--cache append`](#history-outside-the-state---cache-append), which has no state |

Each block has two states: keys, 1 × 8 × 110 × rows, and values, 1 × 8 × 128 × rows. Keys omit the padding that is always zero. The output is `x_out`, 1 × 880 × 1 × 4.

**Length.** One second needs 25 rows. The default of 1280 rows holds 51.2 s: the 48 s limit of the engine and the final padding. All 24 blocks then need 112 MiB of state, for any utterance length. `--rows 800` holds 32 s and 70 MiB. That is enough for the 30 s limit of the Impo voice detection and the final padding, and only for input with such a limit. A longer utterance then fails with an error. History is never cut.

**Two ways to add rows.** `slice` writes four rows at a moving position. `shift` drops the oldest four places and appends, so that every position in the graph is fixed. `shift` rewrites the complete state, which is about 700 MiB for each second of audio at full size. In both, attention reads all places, also the hidden ones. In our tests, only `shift` ran mostly on the Neural Engine.

**Reset.** `fresh` takes a new state of zeros for each utterance. `masked` keeps the memory and hides every old row until it is overwritten. Both must give the same result. After any error, the next utterance gets a new state. A group that does not continue the history in the state is an error.

**Pilot.** `--blocks N` puts only the first N blocks in Core ML. The CPU engine runs the others, so the text is still complete.

## History outside the state, `--cache append`

**Status: code only. It was never exported, built or run.** Nothing below is a result. It is not in the lab app, in a supplement or in [EarlyVoice](../EarlyVoice/README.md), and `pack_state.py` refuses it.

`shift` writes the whole history again for every group. `append` is a trial of the opposite. The history is no Core ML state. `CoreMLState` owns it, in one buffer for each block and kind, and the model takes these 48 buffers as inputs. The model returns only the four new rows of every block, in `new_keys` and `new_values`. `CoreMLState` then copies those rows into the history, about 0.37 MiB for a group.

- **Attention** covers the same rows. Inside the model, the scores of the history and of the four new rows are joined before one softmax. The order of the sums differs from `shift`, so small differences in Float16 are possible and the text must be checked again.
- **Places.** Row i of an utterance is at place i, as with `slice`. The mask hides every place from the current group on. A place becomes visible after its rows were added.
- **Hidden rows must be finite.** A hidden row still enters the products, and zero times a value that is not finite is not zero. So only rows that passed a check are added, and the memory is set to zero before the first use and after every failure.
- **Reset.** `fresh` sets the used rows to zero for each utterance. `masked` leaves them and hides them. Both must give the same outputs.
- **Failures.** A wrong position, a group after the last row, a group that does not continue the history, a bad input, a failed prediction and an output that is not finite all end the utterance with an error. The same utterance cannot go on. The next one starts from an empty history. This also holds for `shift` and `slice` now.
- **Bad input.** An input that is infinite, not a number or too large for Float16 is refused where it is converted, before the prediction. This check is in `CoreMLSupport.h` and so covers every encoder here and every backend. It does not depend on what the model does with such a value. At `edf45ab` there was no such check, and with the Neural Engine allowed the model gave finite outputs for an input that was not a number.
- **Refused models.** The manifest names the cache. The loaded model must have exactly the inputs, states and outputs of that cache, with their shapes and types. A returned output with another shape or type is an error.

**What is not known.** If Core ML gives the history to the Neural Engine where it is, or copies it for every prediction. If the model runs on the Neural Engine at all. If a group, a load or the memory is smaller than with `shift`. The buffers for the history are 70 MiB of values for 800 rows, in this process, and their rows can have padding.

### Try it

`$PYTHON` is the Python that made the other exports.

```sh
"$PYTHON" export_state.py "$DATA" "$OUT/append-800" --cache append --rows 800
"$PYTHON" check.py "$OUT/bin/coreml-state" "$DATA" "$OUT/append-800" "$PCM" ane
"$OUT/bin/coreml-state" compile "$OUT/append-800" "$OUT/append-800-compiled"
"$OUT/bin/coreml-state" plan "$OUT/append-800-compiled" ane > "$OUT/append-plan.json"
"$OUT/bin/coreml-state" probe "$DATA" "$OUT/append-800-compiled" ane masked
"$OUT/bin/coreml-state" compare "$DATA" "$OUT/append-800-compiled" ane "$PCM" 30 masked
"$OUT/bin/coreml-state" run "$DATA" ane "$OUT/append-800-compiled" "$PCM" realtime 1 masked > "$OUT/append.json"
```

`probe` needs no audio. It runs 18 utterances with made-up input in one process: short, half and full ones, with refused groups between them. It has 29 checks of three kinds, named in `about`.

| `about` | What must hold |
|---|---|
| `input` | A group with a value that is not a number, plus or minus infinity, or a finite value outside the Float16 range is refused, and Core ML makes no prediction for it |
| `position` | A negative position, one inside a group, one after the last row, one far outside, a skipped group and the last group without its history are refused without a prediction. So is the right next group after any failure. |
| `history` | Each output equals that of the same groups in the first utterance, bit for bit, also after every refusal. The history is emptied exactly when it must be. |

A refusal counts only if the encoder itself threw the error of that reason, `BadEncoderInput` or `BadEncoderPosition`, and asked Core ML for no prediction. An error from the model, or any other failure, does not count and is listed in `otherFailures`.

Only `history` is about the stored rows. A failed `input` or `position` check means that a fault was not refused, which says nothing about the history. Exit code 3 means that a check failed. `checks` and `failedChecks` say which.

`resets` counts new Core ML states, or clearings with `append`. Nine of the 18 utterances follow a refused group. `masked` must reset for exactly these 9, and `fresh` for all 18. `check.py` wants these numbers, runs the probe and `compare` with `fresh` and `masked`, and wants equal `outputsFNV1a`. For `append` it skips the supplement.

The made-up input is not speech, so the probe says nothing about text.

### Measure it

Run `native`, `shift` and `append` on one Mac in one series, in real time, in mirrored order, one at a time, with the same recording and both models at 800 rows and `masked`. Leave no run out. Compare these for the whole path:

| Value | Why |
|---|---|
| `processCPUMs`, `recognizerCallerCPUMs`, `firstTextMs`, `finishMs`, `worstLagMs`, `pushMs` | The result that counts. One group time does not explain them. |
| `coreML.groupRunMs` | A group on the calling thread: conversions, prediction, and the copy of the new rows. It leaves out a new state and clearing the history. |
| `coreMLStates.wallMs`, `coreML.history.clearWallMs` | That part, at the start of an utterance |
| `coreML.groupPredictMs`, `predictCallerCPUMs` | The prediction alone, and the CPU time of the caller inside it. A copy inside Core ML shows here or in `processCPUMs`. |
| `coreML.history.appendWallMs`, `appendCallerCPUMs`, `convertWallMs` | The work outside the prediction |
| `missedOutputBackings` | Outputs that Core ML returned in its own memory. Each one is a copy. Up to three for a group. |
| `sampledMemory`, `memory`, `state.appHistoryBytes` | Footprint and neural memory. The history is in the footprint of the process. Do not add counts. |
| `load`, and a hardware trace of the predictions | As for `shift`. A trace shows time on the Neural Engine, not the whole cost. |

Process CPU leaves out system services, and nothing here measures energy.

**It failed, and should not go to a phone, if** one of these holds on the Mac.

- `check.py` fails, or `probe` or `compare` gives exit code 3.
- The errors of `compare` grow with the position, or are clearly above those of `shift` for the same audio.
- The text of the long recording or of the fixed segments is worse than with `shift`. Use the same counts as [above](#long-recording-at-d1a482a).
- The plan keeps the attention or the large inputs off the Neural Engine, where `shift` had them on it.
- `groupRunMs`, `processCPUMs` and `finishMs` are not clearly below `shift` in both orders. A lower `groupPredictMs` alone is not enough, because the copy can move elsewhere.
- The footprint with neural memory is above that of `shift`.

A pass on the Mac does not predict an iPhone. That needs its own run of each route, and the lab app does not have this model.

## Run

Needs an Apple Silicon Mac with macOS 15 or later, and the Python environment from [the main experiment](../README.md#run). `OUT` is a new folder outside any repository. The packages contain private weights.

```sh
cd apple/CoreMLEncoder/State
./build.sh "$OUT/bin"
python export_state.py "$DATA" "$OUT/shift-800" --cache shift --rows 800
python check.py "$OUT/bin/coreml-state" "$DATA" "$OUT/shift-800" "$PCM" ane     # correctness, see below
"$OUT/bin/coreml-state" compile "$OUT/shift-800" "$OUT/shift-800-compiled"
"$OUT/bin/coreml-state" run "$DATA" native - "$PCM" realtime 1 > "$OUT/native.json"
"$OUT/bin/coreml-state" run "$DATA" ane "$OUT/shift-800-compiled" "$PCM" realtime 1 masked > "$OUT/ane.json"
python3 ../report.py "$OUT/native.json" "$OUT/ane.json"
```

Then run both again in the other order, one at a time. `plan` shows what Core ML intends, and `compare` finds numerical errors:

```sh
"$OUT/bin/coreml-state" plan "$OUT/shift-800-compiled" ane > "$OUT/plan.json"
"$OUT/bin/coreml-state" compare "$DATA" "$OUT/shift-800-compiled" ane "$PCM" 20 masked
```

## Small supplement

`pack_state.py` does for this model what [`pack.py`](../README.md#small-supplement) does for the segments. The supplement leaves out the 192 matrices and records where they are in the eight data files. The device restores the package byte for byte, with one matrix in memory at a time.

```sh
python pack_state.py "$DATA" "$OUT/shift-800" "$OUT/shift-800.supplement"     # prints its SHA-256
"$OUT/bin/coreml-state" restore "$DATA" "$OUT/shift-800.supplement" "$SHA256" "$OUT/restored"
diff -r "$OUT/shift-800" "$OUT/restored"
```

For 800 rows the supplement has 2.97 MiB and restores 191.63 MiB. At `73a8295`, all 4 files were equal, for 800 and for 1280 rows, and restoring used about 8 MiB of memory. All 102 damaged inputs were refused, with address and undefined-behavior checks. `check.py` passed for both lengths.

It accepts only 24 blocks with `--cache shift` and 800 or 1280 rows. The format, `ASRSTAT1`, is separate from that of the segments, and neither tool accepts the other one. Every export has new identifiers, so pack the export that you will ship and use that digest. The [lab app](../Lab/README.md#single-prediction-build) needs 800 rows.

## Check

```sh
python check.py "$OUT/bin/coreml-state" "$DATA" "$OUT/shift-800" "$PCM" ane
```

`check.py` runs one step at a time. It compares every restored byte, and expects damaged supplements to fail without leaving files. It then checks an exact reset, one prediction for each group, the use of the whole recording, and the same utterances as the CPU engine without a lost sentence. It does not measure speed. It removes its temporary folder and prints no transcript.

## Reading the output

- `compare` gives Core ML and the CPU engine the same input to the first block. Each keeps its own history. It reports the error by position in the utterance, so an error that grows with history is visible. It then repeats the first utterance after a longer one. A different result means that old rows leaked, and gives exit code 3. `groupPredictMs` compares one block with 24, but the CPU engine runs between the predictions. Use `run` for performance.
- `run` prints the report of the main experiment. `coreML.predictions` must equal `coreML.groups`. `state` describes the loaded model. Its `allowedUnits` is read back from Core ML, and the tool stops if it differs from the route. `coreMLStates` has the number of new states and the time to create them, which `groupPredictMs` does not include.
- `run` also has `groupRunMs` and the CPU time of the calling thread, for every cache. `state.cache` names the loaded kind.
- In `plan`, `operationsWithoutDevice` lists operations without a device. The names of routes and the meaning of the numbers are in [the main README](../README.md#what-the-numbers-mean).

## Known risks

- An iPhone can refuse the full model for the Neural Engine, or place state and attention elsewhere. The one iPhone run has no trace, so this is still open.
- On the one iPhone run, the load was long, the footprint was about three times that of the CPU engine, and text came later.
- An utterance longer than the history is an error. Nothing falls back to the CPU engine.
- The mask makes a short utterance cost as much as a long one.
- The softmax and both products are Float16. The segmented experiment computes them in Float32.
