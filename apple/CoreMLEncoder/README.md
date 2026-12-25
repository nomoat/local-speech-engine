# Core ML encoder experiment

This runs the real 24-block streaming encoder through Core ML, to find out whether the Apple Neural Engine (ANE) suits it. It is not part of a product. The product SDK builds do not define `ASR_SEGMENT_EXPERIMENT` and contain none of this code.

**Start with the [single-prediction encoder](State/README.md).** It is the recommended candidate: one Core ML prediction for each 160 ms, instead of the 25 described on this page. On one M5 Pro Mac it used about 65% less process CPU time than the product engine. This page has the 25-segment experiment, which came first, and the parts that both share.

**To start speech while the model still loads,** see [EarlyVoice](EarlyVoice/README.md). It has a separate [test app](EarlyVoice/Demo/README.md) for manual checks. Tested on one Mac and in a simulator, not on an iPhone. The iPhone result below is from the lab app, without it.

| | 25 segments, this page | [Single prediction](State/README.md) |
|---|---|---|
| Predictions for each 160 ms | 25 | 1 |
| Attention and its history | CPU engine | Core ML |
| Longest utterance | 48 s | 48 s, or 30 s for the recommended 800-row model |
| Lab app | **ANE Speech**, the default build | **ANE Single**, a separate build |

**Status: experiment only.** Most Core ML results are from one M5 Pro Mac. On one iPhone, the single-prediction encoder and the CPU engine [ran once each](Lab/README.md#first-iphone-run-at-d1a482a), about 7 h 55 min apart. The process used 45.8% less CPU time with Core ML. First text and the end were slower, the footprint was larger, and the load took 37.55 s. The 25 segments have no iPhone result. No hardware trace exists for an iPhone. Energy was never measured. Both need the eight data files of the Impo trial. These are not the 320 MiB download of VoiceIME.

| Commit | What was verified |
|---|---|
| `d282c18` | Export, accuracy, real-time CPU and a hardware trace. Reference for the Mac numbers below. |
| `a39bcf9` | The small supplement: all files rebuilt without a difference, 90 of 90 fault cases refused |
| `fc83c2c` | The shared runner gives the same text |
| `1ec6866` | The [iPhone lab app](Lab/README.md) builds, and its flow works in a simulator |
| `3caed17`, `73a8295` | The single-prediction encoder and its supplement. This page's encoder still gives the same text, and its supplement still restores byte for byte. |
| `d1a482a` | Lab app 0.1: both builds, and the display of the single-prediction build in a simulator. On an iPhone, one run of the CPU engine and, in a later foreground attempt, one of the single-prediction encoder. |
| `ea84952` | Lab app 0.2: both builds, its run logic on the Mac and its screens in a simulator. Not on an iPhone yet. |

## Mac results of the 25 segments at `d282c18`

Do not compare these with the numbers of the single-prediction encoder. They come from other days with another load. [Its page](State/README.md) has runs of both side by side.

One 61.5 second Chinese recording in real time, two runs for each route, model loading excluded:

| Route | Process CPU, share of one core | First text | Last audio to last text |
|---|---|---|---|
| `native` | 12.67% | 730 ms | 80 ms |
| `cpu`, default export | 14.56% | 752 ms | 144 ms |
| `ane`, default export | 7.09% | 726 ms | 95 ms |
| `ane`, `--norm layer_norm` | 7.05% | 724 ms | 90 ms |

- `ane` used about 44% less process CPU time than `native`, or 43% less with the CPU time of `aned`.
- On 122 synthetic segments, `native` had 19 of 1,125 character errors in Chinese and 217 of 1,730 word errors in English. Both int8 variants had 18 and 218. This does not predict real meetings.
- The process peak was 174 MiB, against 167 MiB for `native`. The system charged another 196 MiB of neural memory outside it.
- The first load took 5.3 s and the next one 0.25 s, without clearing system caches.
- A repeat at `fc83c2c` pointed the same way, but other work loaded the Mac unevenly. Do not use its numbers as a reference.

## Design

Each 160 ms group makes 25 predictions, cut at the attention steps:

```text
CPU      features, 8-bit frontend
Core ML  segment 0       FF1 of block 0, query/key/value rows
CPU      attention 0     rotary, history, softmax
Core ML  segment k       attention output, convolution, FF2 of block k-1, then FF1 and query/key/value rows of block k
CPU      attention k
Core ML  segment 24      rest of block 23, encoder normalization
CPU      8-bit audio projection, decoder
```

- The group size, frontend, VAD, history, decoder and vocabulary are those of the product engine.
- Tensors are `[1, channels, 1, 4]` and projections are 1 x 1 convolutions, as in [Apple's transformer guide](https://machinelearning.apple.com/research/neural-engine-transformers).
- The residual stays in two shared Float16 buffers. Only the attention result and the query, key and value rows are converted for each segment.
- `--weights int4` keeps the stored 4-bit codes. Scales, biases and arithmetic are Float16, so results are close to the CPU engine but not equal. `--activations int8` keeps the original calibration steps.
- A failed prediction or a value that is not finite ends the run with an error. There is no CPU fallback.

## Run

Needs an Apple Silicon Mac with macOS 15 or later, and Python with `coremltools` 9.0 and NumPy. `$DATA` holds the eight verified trial files. The packages contain private weights, so `$OUT` must be outside any repository.

```sh
./apple/CoreMLEncoder/build.sh "$OUT/bin"
"$PYTHON" apple/CoreMLEncoder/export.py "$DATA" "$OUT/int4" --norm layer_norm
"$OUT/bin/coreml-asr" compile "$OUT/int4" "$OUT/int4-compiled"
"$OUT/bin/coreml-asr" plan "$OUT/int4-compiled" ane > "$OUT/int4-plan.json"
"$OUT/bin/coreml-asr" compare "$DATA" "$OUT/int4-compiled" cpu "$PCM" 10
"$OUT/bin/coreml-asr" compare "$DATA" "$OUT/int4-compiled" ane "$PCM" 10
./apple/CoreMLEncoder/measure.sh "$OUT/bin/coreml-asr" "$DATA" "$OUT/int4-compiled" "$PCM" "$OUT/int4-results" realtime
```

Input is headerless 16 kHz mono PCM16, read in 32 ms blocks. The tool applies the VAD segmentation of the Impo trial, including its 20 and 30 second limits, so long recordings work.

`--norm layer_norm` is the preferred variant: on the Mac it gave the same text as the default with fewer operations. Other variants:

| Options | Question it answers |
|---|---|
| `--activations float16` | Do the quantize operations prevent ANE use? |
| `--weights float16 --activations float16` | Is 4-bit weight expansion the problem? Much larger files. |
| no `--norm` (the default, `composed`) | Does the built-in normalization cause a difference? |

## Small supplement

A complete int4 export has about 194 MiB, but its 192 matrices are the bytes of the installed data files in another order. `pack.py` replaces them with their positions. The device rebuilds the packages from the eight files and the supplement, byte for byte, and then uses the normal Core ML compiler.

```sh
"$PYTHON" apple/CoreMLEncoder/pack.py "$DATA" "$OUT/int4" "$OUT/int4.supplement"   # prints its SHA-256
"$OUT/bin/coreml-asr" restore "$DATA" "$OUT/int4.supplement" "$SHA256" "$OUT/restored"
diff -r "$OUT/int4" "$OUT/restored"
"$OUT/bin/coreml-asr" compile "$OUT/restored" "$OUT/restored-compiled"
```

- For `--norm layer_norm` the supplement has 2.81 MiB. On the M5 Pro Mac, all 76 files were rebuilt without a difference in 0.3 s, with a footprint of 18.3 MiB at `a39bcf9`. Since `73a8295` it holds one matrix at a time, about 8 MiB. Both copies exist until compiling ends, about 389 MiB.
- `pack.py` reads an existing export, because each export has new identifiers. It accepts every variant with int4 weights. It stops if a matrix does not occur exactly once, or if the result exceeds 5 MiB.
- `restore` checks the supplement, the eight data files and every rebuilt file. A failure removes its own temporary folder and leaves no output. It never replaces an existing folder.
- The expected SHA-256 must come from something the app already trusts, such as a constant in the signed app. The digests inside the supplement detect damage only.
- If the process is killed, a `<output>.partial-*` folder can remain. Use a parent folder that belongs to this feature, and delete such folders when no restore or compile is running.

These costs are separate:

| Cost | When | Where to read it |
|---|---|---|
| Download | Once | `supplementBytes` |
| Restore | Once: hashing, about 194 MiB of writes | `restore`: `verifyMs`, `assembleMs`, `writeMs`, `memory` |
| Compile | Once | `compile`: `wallMs`, `compiledBytes` |
| First load | After compiling, can include work by the system | `run`: `load` |
| Runtime memory | While loaded | `run`: `memory` |

The supplement reduces the download, not the storage: the compiled models still need their own space, and the CPU engine still needs the eight files. The restored packages can be deleted after compiling.

## What the numbers mean

- **Route names** (`cpu`, `ane`, `all`, `gpu`) are the compute units Core ML was *allowed* to use. `ane` permits CPU work. `cpu` is Core ML on the CPU, not the product engine, which is `native`.
- **`plan`** is a prediction by Core ML. It does not show what ran.
- **`compare`** gives both engines the same input for each segment. Look there first when text is wrong. It prints no transcript.
- **Process CPU** covers this process only. ANE requests also use system services such as `aned`. Measure those separately.
- **Time** is reported separately for compiling, loading, warm-up and steady groups. The first load after compiling can include specialization by the system, so load twice.
- **Pace** matters. Use `realtime` for CPU, latency and energy. `fast` measures throughput only.
- **Memory** has the process footprint and the neural memory that the system charges outside it. `footprintPeakMiB` covers the whole life of the process. `sampledMemory` has the highest values seen in one pass, about twice a second.

## Confirm the device

Trace a short run in Instruments with the Core ML template and the Neural Engine instrument, and a `cpu` run as a control. Do not measure performance while tracing.

On the Mac, the table `ane-hw-intervals` had 2,024 intervals named `segment_00` to `segment_24` for 2,025 predictions, and none for the control. The Core ML signpost tables were empty. One missing interval means that not every call is proven.

This needs no administrator rights. The CPU time of `aned` can be read before and after a run, but it includes other apps. Energy is a separate question that needs its own measurement on the target device.

Report ANE use only if a trace shows it for these models.

## iPhone

`build.sh` also builds `libCoreMLEncoderExperiment.a` for iOS 18. It has the SDK functions, `CoreMLSegments`, `openSegmentRecognizer` and `restorePackages`. It exists to prove that the code builds for a device. Do not link it with the product SDK, because the symbols collide. [Lab](Lab/README.md) is a small app for manual measurements. Another app calls `restorePackages`, then `compileSegments`, on a background queue, and can use `runBenchmark` for the same report as the command line tool. A `Step` callback gives progress and can stop the work. Both refuse the main thread. The app chooses the folder and excludes it from backup.

**Background use is not covered.** From iOS and iPadOS 27, an app needs the [Background Inference entitlement](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.background-tasks.continued-processing.inference) for any Neural Engine access in the background, also outside a `BGContinuedProcessingTask`. The entitlement does not promise unlimited background time. This experiment runs in the foreground only and does not request it. Background recording needs its own device tests and keeps the CPU engine as a fallback.

## Next steps, depending on the results

- **Predictions run on the ANE but 25 round trips cost too much:** move attention and its history into the model with Core ML state. That needs fixed history sizes and masks, and gives one prediction per group. [State](State/README.md) does this. On the Mac it used less CPU time than the segments, and kept the Neural Engine busy for longer.
- **The plan prefers the CPU:** use the listed operations to choose another variant.
- **Text is worse than the CPU engine:** use `compare` to find the segment and variant that adds the error.
