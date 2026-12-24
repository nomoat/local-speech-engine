# Core ML encoder experiment

This runs the real 24-block streaming encoder through Core ML, to find out whether the Apple Neural Engine (ANE) suits it. It is not part of a product. The product SDK builds do not define `ASR_SEGMENT_EXPERIMENT` and contain none of this code.

**Status: the tool and the iOS library build. The export awaits verification. There are no speed, energy, accuracy or ANE results.**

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
"$PYTHON" apple/CoreMLEncoder/export.py "$DATA" "$OUT/int4"
"$OUT/bin/coreml-asr" compile "$OUT/int4" "$OUT/int4-compiled"
"$OUT/bin/coreml-asr" plan "$OUT/int4-compiled" ane > "$OUT/int4-plan.json"
"$OUT/bin/coreml-asr" compare "$DATA" "$OUT/int4-compiled" cpu "$PCM" 10
"$OUT/bin/coreml-asr" compare "$DATA" "$OUT/int4-compiled" ane "$PCM" 10
./apple/CoreMLEncoder/measure.sh "$OUT/bin/coreml-asr" "$DATA" "$OUT/int4-compiled" "$PCM" "$OUT/int4-results" realtime
```

Input is headerless 16 kHz mono PCM16, read in 32 ms blocks. The tool applies the VAD segmentation of the Impo trial, including its 20 and 30 second limits, so long recordings work.

Other variants to export if the first one is inaccurate or does not run on the ANE:

| Options | Question it answers |
|---|---|
| `--activations float16` | Do the quantize operations prevent ANE use? |
| `--weights float16 --activations float16` | Is 4-bit weight expansion the problem? Much larger files. |
| `--norm layer_norm` | Is the built-in normalization supported or faster? |

## What the numbers mean

- **Route names** (`cpu`, `ane`, `all`, `gpu`) are the compute units Core ML was *allowed* to use. `ane` permits CPU work. `cpu` is Core ML on the CPU, not the product engine, which is `native`.
- **`plan`** is a prediction by Core ML. It does not show what ran.
- **`compare`** gives both engines the same input for each segment. Look there first when text is wrong. It prints no transcript.
- **Process CPU** covers this process only. ANE requests also use system services such as `aned`. Measure those separately.
- **Time** is reported separately for compiling, loading, warm-up and steady groups. The first load after compiling can include specialization by the system, so load twice.
- **Pace** matters. Use `realtime` for CPU, latency and energy. `fast` measures throughput only.
- **Memory** has the process footprint and the neural memory that the system charges outside it.

## Confirm the device

Attach to a `realtime` run with several passes:

1. In Instruments, use the Core ML template and add the Neural Engine instrument. Check that the predictions of `segment_00` to `segment_24` line up with Neural Engine activity, and look for CPU or GPU intervals inside them.
2. `sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 1000` shows ANE power. Compare `ane`, `cpu` and an idle period.
3. Record the CPU time of `aned` before and after a run.

Report ANE use only if a trace shows it for these models.

## iPhone

`build.sh` also builds `libCoreMLEncoderExperiment.a` for iOS 18. It has the SDK functions, `CoreMLSegments` and `openSegmentRecognizer`. It exists to prove that the code builds for a device. Do not link it with the product SDK, because the symbols collide. A test app must supply the compiled models.

## Next steps, depending on the results

- **Predictions run on the ANE but 25 round trips cost too much:** move attention and its history into the model with Core ML state. That needs fixed history sizes and masks, and gives one prediction per group.
- **The plan prefers the CPU:** use the listed operations to choose another variant.
- **Text is worse than the CPU engine:** use `compare` to find the segment and variant that adds the error.
