# iPhone lab app

A small app that compares the CPU engine with the Core ML encoder on one prepared recording. It is an experiment for a personal development signature, not a product. It has no microphone, network, account, sharing or background use.

**Status: not verified yet. There are no iPhone results.** The home screen name is **ANE Speech**.

## Build

Needs Xcode with the iOS 18 SDK or later. The output is unsigned. Sign and install it outside the repository.

```sh
./apple/CoreMLEncoder/Lab/build.sh "$OUT" "$BUNDLE_ID" "$AUDIO_SHA256" "$SUPPLEMENT_SHA256"
./apple/CoreMLEncoder/Lab/build.sh "$OUT" "$BUNDLE_ID" "$AUDIO_SHA256" "$SUPPLEMENT_SHA256" iphonesimulator
```

Both digests and the commit go into `Info.plist`, which the signature then protects. The app refuses other input. A simulator can check the interface, not performance or the Neural Engine.

## Prepare the data

Copy these files into `Library/Caches/BenchWeights` in the app's container, before the first start or while the app is not measuring:

- the eight data files of the trial,
- `input.pcm`: headerless 16 kHz mono PCM16, at most 10 minutes,
- `encoder.supplement`: from `pack.py`, best from an export with `--norm layer_norm`.

The app only reads this folder. The system can clear `Caches` when storage is short. The app then lists the missing files.

## Use

The app does nothing until someone taps **Start Comparison**. It then runs the CPU engine and Core ML with CPU and Neural Engine allowed, one after the other, in real time.

- **Stop or background:** the current run ends and never counts. Finished runs stay. **Resume Comparison** runs only what is missing.
- **More:** one route alone, or a try-out of both routes. Each route then uses the first 10.24 seconds, plus the time to prepare. A try-out never enters a comparison.
- **Screen:** it does not lock by itself during a run. The earlier setting returns afterwards.

The first Core ML run restores and compiles the models. Later runs reuse them if the supplement, the system version and every compiled file are unchanged. Every run first checks the digests of `input.pcm` and `encoder.supplement`, and the engine checks the eight data files, also when the models are cached. Damaged input ends the run and leaves a valid cache alone. If the models themselves do not match, the app deletes its own cache, `Library/Caches/CoreMLLab`, and prepares them again. This needs about 390 MiB free for a short time, and 195 MiB afterwards.

## Results

`Library/Application Support/LabResults/<UTC time>/` has `native.json` and `ane.json`. Only valid runs get these names, and they are never replaced. Stopped or failed runs are `invalid-*.json`. Try-outs are in `try-out/`. The files contain the transcript but no audio.

A run is valid only if the input digest matches, all samples were used, there is text, no step failed and, for Core ML, every group made its 25 predictions. Runs from another build, input or system version are not shown together.

| Value | Meaning |
|---|---|
| `processCPUPercentOfAudio` | User and system time of this app divided by the audio time. 100% is one core. System services are not included. |
| `firstTextMs` | From the start of the audio to the first text |
| `finishMs` | From the last audio block to the last text |
| `worstLagMs` | Longest delay behind real time |
| `sampledMemory` | Highest values in this run, sampled about twice a second. Use this, not `footprintPeakMiB`, which covers the whole process. |
| `preparation` | Restore and compile time, or the check of the cache |
| `openMs`, `load`, `warmUp` | Before the measurement and not part of it |

"ANE Allowed" means that Core ML was allowed to use the Neural Engine. Only a trace shows what ran there. The app does not measure energy. The native run comes first in the same process, so also compare `memoryAtStart` before drawing conclusions about memory.
