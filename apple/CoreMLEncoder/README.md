# Core ML encoder experiment

This runs the real 24-block streaming encoder through Core ML, to find out whether the Apple Neural Engine (ANE) suits it. It is not part of a product. The product SDK builds do not define `ASR_SEGMENT_EXPERIMENT` and contain none of this code.

**Status: experiment only.** Commit `d282c18` ran on one M5 Pro Mac, and a trace showed Neural Engine activity for all 25 segments. Results for iPhone, energy and battery do not exist. The small supplement below was verified on the same Mac at `a39bcf9`. The iPhone app in [Lab](Lab/README.md) is not built or run yet.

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

- For `--norm layer_norm` the supplement has 2.81 MiB. On the M5 Pro Mac, all 76 files were rebuilt without a difference in 0.3 s, with a footprint of 18.3 MiB. Both copies exist until compiling ends, about 389 MiB.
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

Trace a `realtime` run with several passes, and a `cpu` run as a control:

1. In Instruments, use the Core ML template and add the Neural Engine instrument. On the Mac, the table `ane-hw-intervals` named `segment_00` to `segment_24`, while the Core ML signpost tables were empty. The control must have no such intervals.
2. `sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 1000` shows ANE power. Compare `ane`, `cpu` and an idle period.
3. Record the CPU time of `aned` before and after a run.

Report ANE use only if a trace shows it for these models.

## iPhone

`build.sh` also builds `libCoreMLEncoderExperiment.a` for iOS 18. It has the SDK functions, `CoreMLSegments`, `openSegmentRecognizer` and `restorePackages`. It exists to prove that the code builds for a device. Do not link it with the product SDK, because the symbols collide. [Lab](Lab/README.md) is a small app for manual measurements. Another app calls `restorePackages`, then `compileSegments`, on a background queue, and can use `runBenchmark` for the same report as the command line tool. A `Step` callback gives progress and can stop the work. Both refuse the main thread. The app chooses the folder and excludes it from backup.

## Next steps, depending on the results

- **Predictions run on the ANE but 25 round trips cost too much:** move attention and its history into the model with Core ML state. That needs fixed history sizes and masks, and gives one prediction per group.
- **The plan prefers the CPU:** use the listed operations to choose another variant.
- **Text is worse than the CPU engine:** use `compare` to find the segment and variant that adds the error.
