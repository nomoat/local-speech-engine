# iPhone test app

**Local ASR Lab** has one screen that plays a fixed recording at its real speed through the CPU engine, while Core ML is prepared. It shows if text arrives before the preparation ends, which utterance is the first with Core ML, at which stage the preparation is, and how long a return to the CPU engine takes.

Version 0.2 (2) adds one choice, **Keep Model for 20 Seconds**. With it, a run that went well leaves its model loaded for at most 20 s, and a run that a person starts in that time can use it without a new load. The app also measures the time from the tap to the first text, the memory and the CPU time of each run.

**Status: version 0.2 (2) passed on a Mac and in a simulator at `04fe802`, with the library of `e657973`.** Version 0.1 (1) passed in a simulator at `6864ec6`, with the library of `915b8cf`. Neither version has run on an iPhone, so no load time, memory limit or Neural Engine use is measured. See [Checks](#checks).

This is not a product and not a comparison of CPU and Neural Engine. Use the [lab app](../../Lab/README.md) for that. It is a separate app, and changes neither the lab apps nor Impo. It has no microphone, sound, network or account.

## Build

Needs Xcode with the iOS 18 SDK or later. The output is unsigned. Sign and install it outside the repository. Use a bundle identifier of its own, such as `com.example.early-voice-demo`.

```sh
./apple/CoreMLEncoder/EarlyVoice/Demo/build.sh "$OUT" com.example.early-voice-demo "$LIBRARY" "$LIBRARY_SHA256" \
    "$IMPO/ios/App/Sources" "$AUDIO_SHA256" "$SUPPLEMENT_SHA256" [iphonesimulator]
```

- **`LIBRARY`** is the output folder of `../build.sh <folder> library`, built from `e65797346abd27d8b145829ce33e595d3788ed0c`, with `iphoneos` and `iphonesimulator` inside. `LIBRARY_SHA256` is the digest of `libLocalSpeechTrial.a` for the platform. Take it from the build that was tested. The script checks this digest and the headers, but cannot prove from which revision the library was built.
- **Impo:** the script only reads the three `LocalSpeech*.swift` files, and accepts only the versions that were tested.
- All digests and the version go into `Info.plist` and into each record.

The [Mac tool](#the-same-runs-on-a-mac) has its own form of this script.

## Input

Copy the same files as for the lab app into `Library/Caches/BenchWeights` of this app's container: the eight data files, `input.pcm` (16 kHz mono PCM16, at most five minutes) and `encoder.supplement` (800 rows). Use real files, not links. The app lists files that are missing. Without a valid `encoder.supplement`, only Core ML is missing: the CPU engine still does the whole run. It checks the digests before it uses a file. Never add them to the app or to Git.

**Do not change these files while the app is open.** See [what the check can find](#what-the-check-can-find).

## Use

1. Tap **Start**. After a return to the app, wait until the screen is still. Keep the app in the foreground and do not lock the phone. The recording makes no sound.
2. **Switch to CPU** stops the use of Core ML at the next 160 ms group. **Allow Core ML Again** allows it again for new utterances. **Stop** ends the run.
3. **Run on CPU Only** never prepares Core ML.

- **Without the new choice, each run prepares the model again** and releases it at the end, as in version 0.1. The first run is the interesting one: later ones can be faster, because the system keeps its own preparation.
- **The run ends with the recording,** also if the model is not ready by then. The system call cannot be interrupted. It can go on in the process.
- **The first screen returns without waiting for the model.** First the audio stops. Then the recognizer finishes the call that already runs, the record is written, and the first screen returns. These are separate events, and the system can release the model later still. While the last model still loads or is released, a new run says so and uses the CPU engine. This can also happen for a moment after a normal run. Nothing tries again by itself: tap **Allow Core ML Again** later in that run, or start another one.
- **In the background** the run stops. It never goes on by itself. The app does not test recognition in the background. After a memory warning, Core ML is given up for this run until **Allow Core ML Again**.
- **After an interruption,** such as a call, the control centre or the app switcher, the run goes on with the CPU engine. Version 0.1 went on with Core ML. Tap **Allow Core ML Again** after the return.

## Keeping the model for 20 s

**Keep Model for 20 Seconds** is on the first screen. It is off at each launch and is never saved. The app never starts a run or a preparation by itself.

**A run leaves its model loaded only if all of this is true** when it ends:

- The choice was on when the run started, and the run was not **Run on CPU Only**.
- The run completed. It was not stopped, did not fail, and the app was not interrupted or in the background during it.
- The model is ready, and Core ML was not turned off at the end.
- No utterance returned to the CPU engine because of a failed prediction, a timeout or missing memory.
- There was no memory warning, every checkpoint was written, and the final record was saved.

The run always takes the permission away at its end, also from a model that stays. Only the next run gives it back.

**The model is released** after 20 s, with **Release Now**, when the choice is turned off, when **Run on CPU Only** starts, after a memory warning, and when the app is interrupted or goes to the background. This also holds in the short time between the end of a run and the return of the first screen.

**A run uses the kept model only if** a person starts it with **Start** in that time, and the files are still the ones that the model was made from:

| File | Check before the audio starts, not on the main thread |
|---|---|
| The eight data files | `lstat` of each one. If they differ, the engine is opened again, which reads all of them and checks their digests. The kept model is released. |
| `encoder.supplement` | `lstat`, and its SHA-256 again. It is about 3 MiB. |
| The compiled models in `Library/Caches/LocalSpeechEarlyVoice` | `lstat` of the folder and of everything in it. |

If a check fails, the model is released and the run goes on as a first run. This never stops the CPU engine, also if the supplement is missing. The library then usually refuses a new preparation for a moment, and the run uses the CPU engine. The screen and the record say which file it was.

### What the check can find

`lstat` finds a file that was replaced, removed, made a link or made unreadable, and a change of its size or its times. A replaced file is refused also if its content is equal. It does not find bytes that a program changes in place and then hides by a changed clock. The supplement is the exception, because it is read again. The compiled models are not read again: the loaded model does not read them again either.

### What the screen says

- **Core ML model** says what the run really did: `CPU only, acceleration off`, `Reused previous model`, `New load`, or that no load ended in time. `Utterances using Core ML` counts the utterances that used Core ML. These come from the answers of the library, not from a guess.
- A request to release, the end of the model thread and the memory are three things. The screen first says `Release requested`, then `Model thread finished` with the time between the two and the footprint at both moments. When the system takes the memory back is not known to the app.
- **Switch to CPU** and **Allow Core ML Again** in one run use the model of that run. This is not counted as a reuse.
- **Runs This Session** lists the runs of this launch, with what each one did and its two times to the first text.

## Records

`Library/Application Support/EarlyVoiceDemo` has `active.json` during a run, written at each change and about every five seconds, and one `run-<time>-<id>.json` for each run that ended. No record replaces another. If the process ends during a run, or the final write fails, the next start gives the last checkpoint the outcome `ended`, without a guess about the reason. A checkpoint that cannot be read, such as one from another version, is kept as `unreadable-<id>.json`, and the app says so. The app marks results from an earlier launch with their date.

A record has times, counts, positions of the speech in the recording, the stages, the version of the parts, the model of the phone and the system version. It has no text, audio, file names or messages of the system. Each run has a new record. Nothing of the run before is in it, except what `reuse` and `releaseBefore` say about the model.

- `outcome` is `completed`, `stopped`, `background`, `failed` or `ended`.
- `readyAt` is when the app saw it, four times a second. The real moment is up to about 0.25 s earlier. So `textUpdatesWhenSeen` can have updates from after it.
- `firstTextRoute` is the engine of the utterance right after its first text. `continues` marks a cut in a long stretch of speech, which is not a new start. `onsetSample` is where the speech started.
- `failedCheckpoints` counts the writes during the run that failed. The final record can still be complete.
- `speech` has the cuts of the voice detection. `encoder` has the utterances as the encoder saw them. The app does not match the two lists.
- `firstTextAt` counts from the start of the recording, with any silence at its start.

**Schema `early-voice-demo-2`** adds the values below. All are optional, and a value that the system did not give is missing, never zero. The app still reads records of schema 1, whose values mean the same.

| Value | Meaning |
|---|---|
| `timing.tapToFirstText` | From the tap on **Start** to the first text that is not empty. `firstTextAt` counts from the first audio instead. |
| `timing.tapToAudio`, `audioCheck`, `open`, `engineWasOpen` | From the tap to the first audio, and its two large parts. With `engineWasOpen`, `open` is only the `lstat` check of an engine that an earlier run opened. |
| `cpu.beforeAudio`, `audio` | CPU time of the process before and during the audio. `includesPreparation` says that a model was prepared during the audio. |
| `cpu.audioUntilReady` | From the first audio until the model was seen ready. Recognition runs in the same time, so this is not the cost of the load alone. |
| `memory.atTap`, `atAudio`, `atReady`, `atEnd`, `highest` | The footprint of the process, and the neural memory that the system counts inside it and outside it. Never add the three. `highest` comes from about one look each second. |
| `reuse` | `offered` says that a kept model was still there at the tap. `result` is `reused`, or why not. `heldSeconds` is how long the model was kept, and `checkSeconds` the time of the file check. |
| `retention` | What this run did with its model at the end: `kept`, or the reason for the release. This is the decision when the record was written. If the model was refused after that, the next record says so in `reuse`. |
| `releaseBefore` | The last release before this run: its reason, the time from the request to the end of the model thread if a look saw that, and the footprint at both moments. |
| `modelState` | The last state that the library reported. |
| `off: inactive` | Core ML was turned off because the app was interrupted. |

All times come from one clock that only goes forward. Only differences are stored. Dates are not used for a time.

**What the numbers do not show.** The time of a load does not tell whether a cache of the system was used. The CPU time of the process has no system services, and says nothing about energy. The app allows the Neural Engine, and the system decides which hardware runs a prediction. The footprint after a release says what the system reports at that moment, not when it takes memory back.

## The same runs on a Mac

`DemoRun.swift` has no screen: the records, the runs and `DemoSession`, which holds the engine and the kept model between runs. The app and a Mac tool both use it. `Headless.swift` turns each argument into a tap or an event of the app, and calls the same functions as the screen. So the rules above can be tested on a Mac with real Core ML and the real recording.

```sh
./apple/CoreMLEncoder/EarlyVoice/Demo/build.sh "$OUT/demo-tool" mac "$IMPO/ios/App/Sources" "$AUDIO_SHA256" "$SUPPLEMENT_SHA256"
```

The script builds the Mac library from the sources of the repository, with the test functions, and refuses if they are not those of the fixed library revision. Only this folder can differ. `$DATA` has the eight data files, `input.pcm` and `encoder.supplement`, as the folder of the app. `$WORK` is a private folder that exists, outside `$DATA`. It gets the model cache and `records`.

```sh
TOOL="$OUT/demo-tool/early-voice-demo"
"$TOOL" "$DATA" "$WORK" run wait:2 run > "$OUT/old.jsonl"                                  # as version 0.1: two loads
"$TOOL" "$DATA" "$WORK" --text "$OUT/text" run:keep wait:2 run:keep wait:25 > "$OUT/reuse.jsonl"
"$TOOL" "$DATA" "$WORK" run:keep wait:21 run > "$OUT/expired.jsonl"
"$TOOL" "$DATA" "$WORK" run:keep run:cpu run > "$OUT/cpu.jsonl"
"$TOOL" "$DATA" "$WORK" run:keep,background@end wait:1 active run > "$OUT/late.jsonl"
"$TOOL" "$DATA" "$WORK" run:keep,throw@30 wait:1 run:keep,off@20,on@25 > "$OUT/fault.jsonl"
```

Run the tool without arguments for all steps. Each line of the output is one step, with the record as the screen would show it and the state of the model after the step. Each run takes the length of the recording.

- **`reuse.jsonl`:** the first run has `preparations` with stages and `retention.kept`. After it, `model.keptForSeconds` is below 20. The second run has `reuse.result` `reused`, no `preparations`, `engineWasOpen`, and its first utterance in `encoder` has no `cpuGroups`. After `wait:25`, `model.release.reason` is `expired`, with `seenAfter`, and `libraryState` is `stopped`.
- **`old.jsonl`:** both runs have `preparations`, and `retention.reason` is `notRequested`. The second run can say `busy` if the first model was still being released.
- **`expired.jsonl` and `cpu.jsonl`:** the run after the release has `reuse.offered` false, with `expired` or `cpuOnly`.
- **`late.jsonl`:** the record on disk says `kept`, but the model is released, and the next record has `reuse.result` `inactive`.
- **`fault.jsonl`:** the first run has an utterance with `prediction failed` and does not keep its model, with the `retention.reason` `fallback`. In the second, `on` at 25 s has the result `ready`, not `reused`.
- **Text:** `--text` writes `run-<n>.jsonl` in the format of `early-voice --text`, so `diff` can compare a run with a [reference](../README.md#build-and-test) of the engine that its utterances used. A run that reused the model from its first utterance must equal the reference with `--ready`.
- **Changed files:** change or replace a file in `$DATA` during a `wait` step, from another shell. Work on copies.

The tool cannot show what an iPhone does: its memory limits, the real warning, a lock or a call, and the time of a first load.

## Checks

### Version 0.2 (2)

A tester who did not write the code built and ran it on one Mac, with one iPhone 17 Pro simulator. The author did not build or run it. These checks establish the behavior of the app only. Hardware use and timings on a physical phone remain unmeasured.

**At `e84ec36`,** the full set was run. The first candidate, `7f24a53`, stopped at the end of each run that reached the audio, because one line read the record while it changed it. `e84ec36` corrected that line.

| Check | Result |
|---|---|
| Library of `e657973`, device and simulator | No warnings. Its object files equal those of a build from an archive of that revision. The tests of this folder's parent passed, without the sanitizers. |
| Mac tool, the six commands above | All ended normally, with the fields that this file gives. |
| Mac tool, other cases | 117 runs in all ended normally. They are events at the open, at the end and during a run, a release while a model is kept, the limit of 20 s, quick runs one after another, 13 changes of files, 3 failures to save, a killed process, an unreadable record and a record of schema 1. |
| Text | 259 utterances compared with references of the engine: 222 equal, 27 stopped ones equal as far as they went, 10 that used both engines have no single reference, none different. |
| Device and simulator builds | No warnings. Version 0.2 (2), iOS 18.0, arm64, unsigned. No network, microphone, test function or private path. The device build was not run. |
| App in the simulator | 44 runs, no crash. Off as the default, keep, reuse, expiry, release by the person, the choice turned off, CPU only, stop, background, interruption, memory warning, failed save, missing and damaged files, CPU and Core ML again in one run, quick taps, the list of earlier runs, schema 1, and a start after a kill. |
| Dark appearance and the largest text size | Nothing cut or on top of other text. |

**At `04fe802`,** which changed two texts and the order of two reasons, the tester repeated a part: the builds, the six commands, three more commands, and 14 runs in the simulator. A run that reused the model and then stopped now says that it used the kept model. A run that ended before the first audio says that no transcription started. The other results are those of `e84ec36`.

Not covered:

- **A physical phone.** No load time, memory limit, real memory warning or Neural Engine use.
- **Replacements.** Control Center replaced a call, the memory warning was simulated, and a folder that cannot be written replaced a full disk.
- **Two paths.** A loaded model that was not checked, and a preparation that cannot start, cannot be reached with the controls of the app or the tool.
- **A failed kept model.** The text for a kept model that failed during the next run was not seen on the screen.

Known behavior that can surprise:

- After the app refused a kept model for a changed supplement or model cache, that run mostly uses only the CPU, because the old model is still being released. **Allow Core ML Again** starts a new preparation later.
- A model that is refused after its record was written leaves `kept` in the record on disk. The screen and the next record give the real result.
- In the simulator, the two neural memory values are always 0.

### Version 0.1 (1)

The checks below are for version 0.1 (1). They used one iPhone 17 Pro simulator. They establish app behavior only. Hardware use and timings on a physical phone remain unmeasured. First text and readiness count from the first audio that was sent, after the CPU engine was opened.

**At `6864ec6`,** which only removed the wait for the model after a run, and changed the name and the busy text, these were tested.

| Checked | Result |
|---|---|
| Device and simulator builds | No warnings. The device build is unsigned and was not run. |
| Three full runs of 61.53 s | 136 text updates each, with the same cuts as on the Mac |
| Cold app cache | First text at 0.74 s from the CPU engine. The model was first seen ready at 4.60 s, after 10 updates. Utterance 2 was the first with Core ML. |
| Warm cache | Core ML from utterance 1, first text at 0.86 s |
| **Switch to CPU** and **Allow Core ML Again** inside utterance 2 | 22 groups rebuilt in 98 ms. Core ML came back in utterance 3. |
| Ten fast stops, background, a stop near the end, starts right after a stop | One record each, and the next run was right |
| From **Stop** to the first screen, during a slow preparation (changed copy) | 0.6 s at each stage, which includes about 0.6 s of the test tool. The version before took 1.1 to 2.4 s. A stop during a stalled prediction took 1.4 s. |
| A start while an old call still runs (changed copy) | Says busy, uses the CPU engine, and shows nothing of the run before |

**Only at `3de31d1`,** the version before, these were tested and not repeated, because their code did not change. They are missing or damaged input, refused build arguments, unreadable records, failed writes, the memory warning, the largest text and dark mode.

- **Changed copies.** Slow loads, stalled predictions and the memory warning were tested in separate private copies with added faults. The copy sent the warning to itself. This checks the reaction of the app, not real memory pressure or whether iOS sends the warning. The app itself has no such switches.
- **Only an iPhone** can show the real first load, the memory, the time of a return to the CPU engine, and what the system does on a lock, a call or heat.
- **Not covered** are the smallest iPhone, and VoiceOver by ear.
