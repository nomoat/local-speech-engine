# iPhone test app

**Local ASR Lab** has one screen that plays a fixed recording at its real speed through the CPU engine, while Core ML is prepared. It shows if text arrives before the preparation ends, which utterance is the first with Core ML, at which stage the preparation is, and how long a return to the CPU engine takes.

**Status: written, not built or run yet.** The library and the Swift adapter were tested on a Mac at `915b8cf`. That says nothing about the time of the first load, the memory, or the behavior in the background on an iPhone. Only a run on an iPhone can show these.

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

1. Tap **Start**. Keep the app in the foreground and do not lock the phone. The recording makes no sound.
2. **Switch to CPU** stops the use of Core ML at the next 160 ms group. **Allow Core ML Again** allows it again for new utterances. **Stop** ends the run.
3. **Run on CPU Only** never prepares Core ML.

- **Each run prepares the model again** and releases it at the end. The first run is the interesting one: later ones can be faster, because the system keeps its own preparation.
- **The run ends with the recording,** also if the model is not ready by then. The system call cannot be interrupted. It can go on in the process.
- **The first screen returns without waiting for the model.** The record is saved and the recognizer is released before that. While the last model still loads or is released, a new run says so and uses the CPU engine. This can also happen for a moment after a normal run. Nothing tries again by itself: tap **Allow Core ML Again** later in that run, or start another one.
- **In the background** the run stops. It never goes on by itself. After a memory warning, Core ML is given up for this run until **Allow Core ML Again**.

## Records

`Library/Application Support/EarlyVoiceDemo` has `active.json` during a run, written at each change and about every five seconds, and one `run-<time>-<id>.json` for each run that ended. No record replaces another. If the process ends during a run, or the final write fails, the next start gives the last checkpoint the outcome `ended`, without a guess about the reason. A checkpoint that cannot be read, such as one from another version, is kept as `unreadable-<id>.json`, and the app says so. The app marks results from an earlier launch with their date.

A record has times, counts, positions of the speech in the recording, the stages, the version of the parts, the model of the phone and the system version. It has no text, audio, file names or messages of the system.

- `outcome` is `completed`, `stopped`, `background`, `failed` or `ended`.
- `readyAt` is when the app saw it, four times a second. The real moment is up to about 0.25 s earlier. So `textUpdatesWhenSeen` can have updates from after it.
- `firstTextRoute` is the engine of the utterance right after its first text. `continues` marks a cut in a long stretch of speech, which is not a new start. `onsetSample` is where the speech started.
- `failedCheckpoints` counts the writes during the run that failed. The final record can still be complete.
- `speech` has the cuts of the voice detection. `encoder` has the utterances as the encoder saw them. The app does not match the two lists.
- `firstTextAt` counts from the start of the recording, with any silence at its start.

## For the tester

- **Simulator, without a Neural Engine:** first start, both kinds of run, all buttons, a second start right after a stop, background and return, a memory warning, missing and damaged files, a full or read-only folder, an end of the process during the load, dark mode, the smallest phone and the largest text.
- **Records:** no text and no paths, the same cuts as on the Mac, and old files stay as they were.
- **Only an iPhone** can show the real first load, the switch and the time of a return to the CPU engine.
