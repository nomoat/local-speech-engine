# iPhone test app

**Local ASR Lab** has one screen that plays a fixed recording at its real speed through the CPU engine, while Core ML is prepared. It shows if text arrives before the preparation ends, which utterance is the first with Core ML, at which stage the preparation is, and how long a return to the CPU engine takes.

**Status: passed in a simulator at `6864ec6`, with the library of `915b8cf`. It has not run on an iPhone.** See [Checks](#checks).

This is not a product and not a comparison of CPU and Neural Engine. Use the [lab app](../../Lab/README.md) for that. It is a separate app, and changes neither the lab apps nor Impo. It has no microphone, sound, network or account.

## Build

Needs Xcode with the iOS 18 SDK or later. The output is unsigned. Sign and install it outside the repository. Use a bundle identifier of its own, such as `com.example.early-voice-demo`.

```sh
./apple/CoreMLEncoder/EarlyVoice/Demo/build.sh "$OUT" com.example.early-voice-demo "$LIBRARY" "$LIBRARY_SHA256" \
    "$IMPO/ios/App/Sources" "$AUDIO_SHA256" "$SUPPLEMENT_SHA256" [iphonesimulator]
```

- **`LIBRARY`** is the output folder of `../build.sh <folder> library`, built from `915b8cf`, with `iphoneos` and `iphonesimulator` inside. `LIBRARY_SHA256` is the digest of `libLocalSpeechTrial.a` for the platform. Take it from the build that was tested. The script checks this digest and the headers, but cannot prove from which revision the library was built.
- **Impo:** the script only reads the three `LocalSpeech*.swift` files, and accepts only the versions that were tested.
- All digests go into `Info.plist` and into each record.

## Input

Copy the same files as for the lab app into `Library/Caches/BenchWeights` of this app's container: the eight data files, `input.pcm` (16 kHz mono PCM16, at most five minutes) and `encoder.supplement` (800 rows). Use real files, not links. The app lists files that are missing. Without a valid `encoder.supplement`, only Core ML is missing: the CPU engine still does the whole run. It checks the digests before it uses a file. Never add them to the app or to Git.

## Use

1. Tap **Start**. After a return to the app, wait until the screen is still. Keep the app in the foreground and do not lock the phone. The recording makes no sound.
2. **Switch to CPU** stops the use of Core ML at the next 160 ms group. **Allow Core ML Again** allows it again for new utterances. **Stop** ends the run.
3. **Run on CPU Only** never prepares Core ML.

- **Each run prepares the model again** and releases it at the end. The first run is the interesting one: later ones can be faster, because the system keeps its own preparation.
- **The run ends with the recording,** also if the model is not ready by then. The system call cannot be interrupted. It can go on in the process.
- **The first screen returns without waiting for the model.** First the audio stops. Then the recognizer finishes the call that already runs, the record is written, and the first screen returns. These are separate events, and the system can release the model later still. While the last model still loads or is released, a new run says so and uses the CPU engine. This can also happen for a moment after a normal run. Nothing tries again by itself: tap **Allow Core ML Again** later in that run, or start another one.
- **In the background** the run stops. It never goes on by itself. The app does not test recognition in the background. After a memory warning, Core ML is given up for this run until **Allow Core ML Again**.

## Records

`Library/Application Support/EarlyVoiceDemo` has `active.json` during a run, written at each change and about every five seconds, and one `run-<time>-<id>.json` for each run that ended. No record replaces another. If the process ends during a run, or the final write fails, the next start gives the last checkpoint the outcome `ended`, without a guess about the reason. A checkpoint that cannot be read, such as one from another version, is kept as `unreadable-<id>.json`, and the app says so. The app marks results from an earlier launch with their date.

A record has times, counts, positions of the speech in the recording, the stages, the version of the parts, the model of the phone and the system version. It has no text, audio, file names or messages of the system.

- `outcome` is `completed`, `stopped`, `background`, `failed` or `ended`.
- `readyAt` is when the app saw it, four times a second. The real moment is up to about 0.25 s earlier. So `textUpdatesWhenSeen` can have updates from after it.
- `firstTextRoute` is the engine of the utterance right after its first text. `continues` marks a cut in a long stretch of speech, which is not a new start. `onsetSample` is where the speech started.
- `failedCheckpoints` counts the writes during the run that failed. The final record can still be complete.
- `speech` has the cuts of the voice detection. `encoder` has the utterances as the encoder saw them. The app does not match the two lists.
- `firstTextAt` counts from the start of the recording, with any silence at its start.

## Checks

These checks used one iPhone 17 Pro simulator. They establish app behavior only. Hardware use and timings on a physical phone remain unmeasured. First text and readiness count from the first audio that was sent, after the CPU engine was opened.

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
