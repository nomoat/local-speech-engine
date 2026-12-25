# iPhone lab app

A small app that compares the CPU engine with the Core ML encoder on one prepared recording. It is an experiment for a personal development signature, not a product. It has no microphone, network, account, sharing or background use.

There are two builds, which are two separate apps:

| | **ANE Single**, recommended | **ANE Speech** |
|---|---|---|
| ANE candidate | [Single prediction](../State/README.md), 800 rows, masked resets | [25 segments](../README.md) |
| Last build argument | `state` | none, the default |
| `encoder.supplement` from | `State/pack_state.py` | `pack.py` |
| App file | `CoreMLStateLab-<platform>.app` | `CoreMLLab-<platform>.app` |

**Status: both build for a device, unsigned. There are no iPhone measurements of either.**

| Checked | How |
|---|---|
| Single prediction, screens and flow, 14 of 14 | Simulator, at `d1a482a`: both orders, try-out, stop, background, continue, restart, damaged files, failed saves, largest text |
| Single prediction, run logic, 40 of 40 | Mac, at `73a8295`: the real run class with the whole recording, stops, damaged files and the model cache |
| 25 segments, screens and flow, 8 of 8 groups | Simulator, at `1ec6866`. At `d1a482a` only the first screen was looked at again. |
| 25 segments, run logic, 38 of 38 | Mac, at `fc83c2c` |
| CPU conclusion and earlier comparisons, which only a device shows | A changed copy in the simulator, with invented numbers, at `1ec6866`. This tests the display, not performance. |

Most simulator checks used a short recording to save time. Draw conclusions only from valid, manually started comparisons on a device.

The build draws the icon, a waveform, with `icon.py`.

## Build

Needs Xcode with the iOS 18 SDK or later. The output is unsigned. Sign and install it outside the repository.

```sh
./apple/CoreMLEncoder/Lab/build.sh "$OUT" "$BUNDLE_ID" "$AUDIO_SHA256" "$SUPPLEMENT_SHA256"
./apple/CoreMLEncoder/Lab/build.sh "$OUT" "$BUNDLE_ID" "$AUDIO_SHA256" "$SUPPLEMENT_SHA256" iphonesimulator
```

Both digests and the commit go into `Info.plist`, which the signature then protects. The app refuses other input. A simulator has no Neural Engine. Use it to check the interface only. The app then shows no CPU conclusion.

### Single-prediction build

A last argument selects the [stateful encoder](../State/README.md):

```sh
./apple/CoreMLEncoder/Lab/build.sh "$OUT" "$OTHER_BUNDLE_ID" "$AUDIO_SHA256" "$STATE_SUPPLEMENT_SHA256" iphoneos state
```

- **Give it its own bundle identifier.** With a shared one, the second app replaces the first and deletes its model cache. The first screen of **ANE Single** names its candidate.
- **`encoder.supplement`** comes from `State/pack_state.py`, from an export with `--cache shift --rows 800`. The app refuses the supplement of the other build.
- **Length:** the voice detection ends an utterance after 30 s, and the model holds 32 s. A longer utterance ends the run with an error and is never cut.
- **Reports** have `backend`, `state-800-masked` or `segments-25`, and `state` with the loaded history length, state size, reset and allowed units. Results of different builds are never compared with each other. If the candidate fails, the finished CPU run stays.

## Prepare the data

Copy these files into `Library/Caches/BenchWeights` in the app's container, before the first start or while the app is not measuring:

- the eight data files of the trial,
- `input.pcm`: headerless 16 kHz mono PCM16, at most 10 minutes,
- `encoder.supplement`: the one for this build. For 25 segments, best from an export with `--norm layer_norm`.

The app only reads this folder. The system can clear `Caches` when storage is short. The app then lists the missing files.

## Use

The app does nothing until someone taps **Start Comparison**. It then runs the CPU engine and Core ML with CPU and Neural Engine allowed, one after the other, in real time.

- **Stop or background:** the current run ends and never counts. Finished runs stay. Loading the single-prediction model cannot be interrupted, so a stop can take some seconds. The app has no [background inference entitlement](../README.md#iphone). **Resume Comparison** runs only what is missing.
- **More:** a new comparison in the reversed order, or one route alone. Both use the full recording. Only the try-out uses the first 10.24 seconds, once for each route, and it never enters a comparison.
- **Screen:** it does not lock by itself during a run. The earlier setting returns afterwards.

The first Core ML run restores and compiles the models. Later runs reuse them if the supplement, the system version and every compiled file are unchanged. Every run first checks the digests of `input.pcm` and `encoder.supplement`, and the engine checks the eight data files, also when the models are cached. Damaged input ends the run and leaves a valid cache alone. If the models themselves do not match, the app deletes its own cache, `Library/Caches/CoreMLLab`, and prepares them again. This needs about 390 MiB free for a short time, and 195 MiB afterwards. These one-time costs are in `preparation`, not in the measurement.

## Results

`Library/Application Support/LabResults/<UTC time>/` has `native.json` and `ane.json`. Only valid runs get these names, and they are never replaced. Stopped or failed runs are `invalid-*.json`. Try-outs are in `try-out/`. The files contain the transcript but no audio.

A run is valid only if the input digest matches, all samples were used, there is text, no step failed and, for Core ML, every group made all its predictions: 25, or one in the single-prediction build. The app shows the newest comparison with the order of its runs, and one line for each of up to five earlier complete ones. Compare both orders before you trust a small difference. If a run fails, results that stay on screen from another comparison have the title **Last Saved Comparison**. Runs from another build, input or system version are not shown together.

| Value | Meaning |
|---|---|
| `processCPUPercentOfAudio` | User and system time of this app divided by the audio time. 100% is one core. System services are not included. |
| `firstTextMs` | From the start of the audio to the first text |
| `finishMs` | From the last audio block to the last text |
| `worstLagMs` | Longest delay behind real time |
| `sampledMemory` | Highest values in this run, sampled about twice a second. Use this, not `footprintPeakMiB`, which covers the whole process. |
| `preparation` | Restore and compile time, or the check of the cache |
| `openMs`, `load`, `warmUp` | Before the measurement and not part of it |

"ANE Allowed" means that Core ML was allowed to use the Neural Engine. The system decides what runs there, and only a trace shows it. The app does not measure energy, and less CPU time does not prove less energy. Both runs share one process, so also compare `memoryAtStart` before drawing conclusions about memory.
