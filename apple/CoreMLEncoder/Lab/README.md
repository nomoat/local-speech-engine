# iPhone lab app

A small app that compares the CPU engine with the Core ML encoder on one prepared recording. It is an experiment for a personal development signature, not a product. It has no microphone, network, account, sharing or background use.

There are two builds, which are two separate apps:

| | **ANE Single**, recommended | **ANE Speech** |
|---|---|---|
| ANE candidate | [Single prediction](../State/README.md), 800 rows, masked resets | [25 segments](../README.md) |
| Last build argument | `state` | none, the default |
| `encoder.supplement` from | `State/pack_state.py` | `pack.py` |
| App file | `CoreMLStateLab-<platform>.app` | `CoreMLLab-<platform>.app` |

**Status: version 0.2 passed its checks on one Mac and in one simulator, at `ea84952`. It has not run on an iPhone.** Version 0.1 gave one CPU result there. Neither version has given a Core ML result on an iPhone.

| Version 0.2 | Passed | How |
|---|---|---|
| Builds of both apps, for a device and a simulator | 4 of 4 | No warnings. The device builds are unsigned. |
| Run logic, the checks of version 0.1 | 40 of 40 | Mac, single prediction |
| **Prepare ANE Model** | 22 of 22, 21 of 21 | Mac, single prediction and 25 segments |
| Complete recording | Same as `73a8295` | Mac, single prediction: every update and the final text, for both routes |
| Screens of version 0.1 | 13 of 13 | Simulator, single prediction |
| New screens and interruption notices | 4 of 4 | Simulator, single prediction |
| Slow loads and process stops in six stages and after a completed save | 7 of 7 | Simulator, a private copy with added delays |
| First screen and **Prepare ANE Model** | 1 of 1 | Simulator, 25 segments |

- **Not covered:** a real slow load, a long suspension by the system, a full disk, a small phone, and VoiceOver by ear. A simulator has no Neural Engine.
- **Damaged models:** the digest check refuses ordinary damage of the compiled models, and the app prepares them again. If someone changes a model and also its recorded digest, Core ML can crash the process. This was seen on the Mac with version 0.2 and with the earlier code. The digest finds damage. It does not protect against someone who can write to the app's cache.

Earlier checks, before version 0.2:

| Checked | How |
|---|---|
| Single prediction, screens and flow, 14 of 14 | Simulator, at `d1a482a`: both orders, try-out, stop, background, continue, restart, damaged files, failed saves, largest text |
| Single prediction, run logic, 40 of 40 | Mac, at `73a8295`: the real run class with the whole recording, stops, damaged files and the model cache |
| 25 segments, screens and flow, 8 of 8 groups | Simulator, at `1ec6866`. At `d1a482a` only the first screen was looked at again. |
| 25 segments, run logic, 38 of 38 | Mac, at `fc83c2c` |
| CPU conclusion and earlier comparisons, which only a device shows | A changed copy in the simulator, with invented numbers, at `1ec6866`. This tests the display, not performance. |

Most simulator checks, of both versions, used a short recording to save time. Draw conclusions only from valid, manually started comparisons on a device.

The build draws the icon, a waveform, with `icon.py`.

### First iPhone run at `d1a482a`

One manual comparison with version 0.1 of **ANE Single** gave one valid run, with the CPU engine:

| Audio | Process CPU | Share of one core | First text | Last audio to last text |
|---|---|---|---|---|
| 61.53 s | 21.58 s | 35.08% | 767 ms | 81 ms |

**There was no valid Core ML run when the results were read.** So there is nothing to compare, no hardware trace, and no basis for a statement about CPU savings or energy on an iPhone.

### Why version 0.2

What happened to the second run of that comparison:

- **Observed:** the app restored and compiled the model in about a second. The system began its own preparation of the model, which was still unfinished in its cache afterwards. There was no report, not even an invalid one.
- **Likely, not proven:** the app went to the background about 33 s into the load. The only sign is the time of two system snapshots.
- **Unknown:** if that preparation is only slow, got stuck, or if the process ended for another reason. A crash is not excluded.

The system prepares a model for each device when it is first loaded, as [Apple explains](https://developer.apple.com/videos/play/wwdc2023/10049/) from 10:05. Version 0.1 showed 0% during this call, without a clock, and kept no record of it. Version 0.2 changes the feedback and the record. Nothing shows that it loads faster: the models, the engine and the measurement are the same.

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

- **Stop or background:** the current run ends and never counts. Finished runs stay. Loading the single-prediction model cannot be interrupted, so a stop waits until that call returns. The screen says so. The app has no [background inference entitlement](../README.md#iphone). **Resume Comparison** runs only what is missing.
- **More:** a new comparison in the reversed order, or one route alone. Both use the full recording. Only the try-out uses the first 10.24 seconds, once for each route, and it never enters a comparison.
- **Only prepare:** **More** → **Prepare ANE Model** checks, restores, compiles and loads the model with the code and settings of an ANE run, then releases it. It uses no recording, makes no prediction and gives no result. It never starts by itself. The system can still prepare the model again at the next load, so a later run is not sure to load faster.
- **Progress:** a bar appears only where the real share is known. Other steps show an activity indicator and the time since the step began. Before the measured audio starts, this clock leaves the screen.
- **Screen:** it does not lock by itself during a run. The earlier setting returns afterwards.

The first Core ML run restores and compiles the models. Later runs reuse them if the supplement, the system version and every compiled file are unchanged. Every run first checks the digests of `input.pcm` and `encoder.supplement`, and the engine checks the eight data files, also when the models are cached. Damaged input ends the run and leaves a valid cache alone. If the models themselves do not match, the app deletes its own cache, `Library/Caches/CoreMLLab`, and prepares them again. This needs about 390 MiB free for a short time, and 195 MiB afterwards. These one-time costs are in `preparation`, not in the measurement.

## After an interruption

`Library/Application Support/LabCheckpoint/active.json` has the last recorded stage of the active run: route, mode, build, input and system, the start of each stage, and the time of a stop or a move to the background. It is replaced as a whole when a stage begins, on a stop and on a move to the background. Nothing is written while the audio is measured, unless a stop or the background ends that run. It has no transcript.

- **Normal end, stop or failure:** the file is removed after the report is saved.
- **The process ended during a run:** the next launch names the stage and says how to go on. It starts nothing, and saved results stay. If the report was already saved, there is no notice. A record from another build, input or system gives no notice either.
- **The next manual start** moves such a record to `interrupted.json`, which holds only the latest one. The last finished preparation is in `preparation.json`, with its outcome.

The notice cannot tell why the process ended. A sudden restart of the device or a full disk can leave an earlier stage or no file.

## Results

`Library/Application Support/LabResults/<UTC time>/` has `native.json` and `ane.json`. Only valid runs get these names, and they are never replaced. Stopped or failed runs are `invalid-*.json`. Try-outs are in `try-out/`. The files contain the transcript but no audio. Since version 0.2, `checkpoint` has the stages of the run.

A run is valid only if the input digest matches, all samples were used, there is text, no step failed and, for Core ML, every group made all its predictions: 25, or one in the single-prediction build. The app shows the newest comparison with the order of its runs, and one line for each of up to five earlier complete ones. Compare both orders before you trust a small difference. If a run fails, results that stay on screen from another comparison have the title **Last Saved Comparison**. Runs from another build, input or system version are not shown together. So version 0.2 does not show a CPU run of version 0.1. The file stays, but a comparison needs both runs again.

| Value | Meaning |
|---|---|
| `processCPUPercentOfAudio` | User and system time of this app divided by the audio time. 100% is one core. System services are not included. |
| `firstTextMs` | From the start of the audio to the first text |
| `finishMs` | From the last audio block to the last text |
| `worstLagMs` | Longest delay behind real time |
| `sampledMemory` | Highest values in this run, sampled about twice a second. Use this, not `footprintPeakMiB`, which covers the whole process. |
| `preparation` | Restore and compile time, or the check of the cache |
| `openMs`, `load`, `warmUp` | Before the measurement and not part of it. Since version 0.2, their CPU time includes the activity indicator and the clock. |

"ANE Allowed" means that Core ML was allowed to use the Neural Engine. The system decides what runs there, and only a trace shows it. The app does not measure energy, and less CPU time does not prove less energy. Both runs share one process, so also compare `memoryAtStart` before drawing conclusions about memory.
