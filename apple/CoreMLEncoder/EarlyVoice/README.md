# Speech during the first Core ML load

The first load of the [single-prediction encoder](../State/README.md) can take long on a new device. This experiment lets speech start on the CPU engine at once, while the encoder is prepared on another thread. A new utterance uses the Neural Engine route only if it is ready by then.

**Status: an experiment that passed its tests on one M5 Pro Mac, at `915b8cf`.** Off by default, not in the SDK, the product or the [lab app](../Lab/README.md). It does not make the load faster. There is a [test app for the iPhone](Demo/README.md), which so far ran only in a simulator. **There is no iPhone result.**

## Results on one Mac at `915b8cf`

Other programs were running, so the times are only a guide. They say nothing about the speed, the memory or the energy use of an iPhone. "Core ML" means that the CPU and the Neural Engine were allowed. Which hardware ran each prediction was not checked here.

**A 61.53 s recording in real time,** through the pipeline and voice detection of Impo. Each run gave 136 text updates, each equal to the reference of the engine that its utterance used. First text and readiness count from the first audio that was sent. Opening the CPU engine happens before that and is measured separately.

| Run | Process CPU | Longest wait of audio | Notes |
|---|---|---|---|
| Cold start with an empty app cache, prepared from second 0 | 7.94 s, with the preparation | 0.73 s | First text at 0.74 s. The model was first seen ready at 12.46 s. Utterance 1 used the CPU engine, 2 and 3 Core ML. |
| Prepared before, turned off at 20 s and allowed at 21 s | 5.42 s, without the preparation | 0.70 s | 124 groups rebuilt in 657 ms |
| Prepared before, with an injected failure, a timeout, an unload and three new preparations | 10.48 s, with those three | 1.63 s | The timeout itself waits 1 s |

"Cold" is the cache of the app. System caches were not cleared.

**The rebuild after about 25 s of speech** (156 groups), median of eight rounds in balanced order. The old way took 2,136 ms and 2,730 ms of process CPU. The default of four threads took 884 ms and 2,264 ms. The histories and the next output were the same byte for byte, for 14 lengths from 0 to 200 groups. A real Core ML encoder with an injected failure at this point needed 929 ms.

**One recording of 16 min 51.84 s, once, in real time,** made of seven synthetic Chinese and English recordings with silence between them. It is not a real meeting.

- All 54 utterances ended with text, and their cuts matched the reference. The pipeline reported no overload.
- All 2,400 text updates were equal to the reference of the engine in use. Utterance 1 used the CPU engine, and 2 to 54 used Core ML.
- The longest wait was 1.09 s. The process used 57.33 s of CPU time, 5.7% of one core, with the cold preparation and without system services.
- Chinese had 13 character edits against 1,125 reference characters, the same as with either engine alone. English had 236 word edits against 1,730 reference words. Core ML alone also had 236, and the CPU engine alone had 242. Edits include insertions and deletions. This does not show which engine is more accurate.
- The peak footprint of the process was 333 MiB, with two copies of the audio of about 31 MiB each. The cold 61.53 s run had 274 MiB. The system reports about 193 MiB of neural memory separately. Do not add the two counts to estimate how much physical memory was used.

**Also passed** were 19 switches inside an utterance and 18 more in the long recording with real Core ML, stops during a real load, damaged or foreign files, and address and thread sanitizers. Under the sanitizers, 22 of the 25 switch tests ran.

**Not covered** are an iPhone, suspension by the system, a full disk, real meetings, and repeated long runs.

## How it works

`EncoderGroup` is the only seam: the history of the encoder lives behind it, and the decoder and the text do not.

| Event | What happens |
|---|---|
| An utterance starts | It takes the Core ML encoder if that is allowed and ready, else the CPU engine. It never moves from the CPU engine to Core ML. |
| A prediction fails, or takes longer than one second | The CPU engine rebuilds its history from the inputs that were kept, then computes the failed group. The Core ML encoder is given up until someone prepares it again. |
| `lstx_allow(false)`, which an app must call when it leaves the foreground | The same change at the next group, but the model stays. New utterances use it after `lstx_allow(true)`. |
| More than 800 rows | The same change. The model stays. |
| Memory pressure | `lstx_unload` gives up the model. |

- **Text** only grows. The decoder is not repeated, so a failure that the library can handle does not lose or repeat text. The tests found no exception. The text of a mixed utterance can differ from both pure engines.
- **The price of a failure is a pause.** The rebuild repeats the encoder for that utterance so far. The recording and the voice detection go on, and the audio waits. `replayMs` has the time. A normal run has no double work.
- **The rebuild** takes 16 groups at a time through one encoder block before the next block, on up to four threads. The plain way takes each group through all blocks, and so reads all weights again for each one. Every group still has its own four rows, and attention runs in the same order, so the history is meant to be the same bit for bit. `early-voice-replay-tests` checks this. The code is in the engine behind `ASR_EARLY_VOICE_EXPERIMENT`, which only this folder defines.
- **`finishedSegments`** does not count the last utterance until the next one starts or the recognizer is closed. The encoder does not see the end of an utterance.
- **One worker thread** for the whole process prepares, predicts and releases the model. A call that never returns therefore costs one thread and one model, and a new preparation is refused as `LSTX_BUSY` until it ends.
- **A stop during the load** returns at once. The late model is released and never used.

**A crash inside Core ML still ends the process.** Nothing in the process can prevent that. This is different from an error that Core ML reports, which only moves the utterance to the CPU engine. After a crash, audio and text that were not saved yet can be lost. An app must save its recording independently, and should not prepare the encoder automatically after a start that ended this way.

## Use

`LocalSpeechEarly.h` has the rules of each function. The library contains all `lst_*` functions under the module name of the SDK, so it replaces the SDK library. Never link both.

```c
LSTXSession *session = lstx_open(data, &status, &file); // Like lst_model_open.
LSTRecognizer *recognizer = lstx_recognizer_open(session); // Then the usual lst_ functions.
lstx_allow(session, true);                               // Only in the foreground.
lstx_prepare(session, supplement, sha256, caches);       // Returns at once.
```

`EarlyVoiceEngines.swift` connects this to the protocols of Impo, whose `LocalSpeechPipeline` stays as it is.

All paths must be absolute. The compiled models are in `LocalSpeechEarlyVoice/models` inside the given cache folder. The code that restores them deletes everything else there. So a folder of that name is used only if it is empty or has the mark of this library: an empty private file with one name. Links and shared folders are refused. The cache folder must not be in the data folder, and the data and the supplement must not be in `LocalSpeechEarlyVoice`. Use a private cache folder of the app. These checks find mistakes, not a program of the same user that makes a valid mark or changes the folder at the same time. The preparation then fails, and the CPU engine is not affected.

## Build and test

Each part needs its own new folder outside any repository.

```sh
./build.sh "$OUT/library" library
./build.sh "$OUT/tests" tests           # also: tests address, tests thread
./build.sh "$OUT/tool" tool "$IMPO/ios/App/Sources"

"$OUT/tests/early-voice-cache-tests" "$OUT/cache-tests"   # small files in a new folder
"$OUT/tests/early-voice-replay-tests" "$DATA" "$PCM"      # needs 40 s of audio
"$OUT/tests/early-voice-tests" "$DATA" "$PCM"             # a third argument selects tests by name
"$OUT/tests/early-voice-replay-tests" "$DATA" "$PCM" benchmark
```

`early-voice-replay-tests` compares all keys and values of the rebuilt history, and the next output, with the plain way. `benchmark` compares the time, the CPU time of the process and the memory of the plain way and of one, two and four threads after 5, 15, 25 and 30 s of speech. Use it only without a sanitizer.

`early-voice-tests` uses the CPU encoder itself as the other encoder. Every text must then equal the plain CPU engine exactly, also with a failure at each single group. It needs no Core ML and says nothing about the accuracy or the masks of the real model.

The tool runs a recording through the real pipeline and voice detection of Impo:

```sh
"$OUT/tool/early-voice" "$DATA" "$PCM" --text "$OUT/cpu.jsonl" > "$OUT/cpu.json"
STATE=(--supplement "$SUPPLEMENT" --sha256 "$SHA256" --cache "$CACHE")
"$OUT/tool/early-voice" "$DATA" "$PCM" "${STATE[@]}" --prepare-at 0 > "$OUT/cold.json"
"$OUT/tool/early-voice" "$DATA" "$PCM" "${STATE[@]}" --ready --throw-at 30 > "$OUT/failure.json"
"$OUT/tool/early-voice" "$DATA" "$PCM" "${STATE[@]}" --ready --stall-at 30 > "$OUT/stall.json"
"$OUT/tool/early-voice" "$DATA" "$PCM" "${STATE[@]}" --ready --revoke-at 20 --allow-at 21 > "$OUT/background.json"
```

- **Input** arrives in blocks of 32 ms, as in the lab app.
- **Reports** have times and counts but no text. `beginSample` and `endSample` are exact positions in the audio. Names with `elapsed` are real time since the audio started. The state is read about every 128 ms of queued audio.
- **`--text`** writes every text update to a new private file, without times, so `diff` can compare two runs. It must not exist, and a link is refused.
- **CPU time** covers the whole process from the first audio to the last text, with the pipeline and this tool, but no system services such as `aned`. `--ready` prepares before that, and `readySeconds` has the time. With `--prepare-at`, the preparation runs beside the speech and its CPU time is included. Do not mix the two. `openMs` is the time to open and check the data files.
- **Time of a control:** the audio that was put into the queue, not what the encoder has reached. With `--fast`, all audio is queued long before it is recognized, so a control comes much earlier in the speech than its second says. Use real time to hit a certain moment.
- **`--ready`** gives up after 300 s, or after `--ready-timeout`.
- **A failure hits the next prediction,** so choose a second in the middle of an utterance that the Core ML encoder has. `recentSegments` shows which engine did what.
- **Not a comparison:** a run can mix both engines. Use the [lab app](../Lab/README.md) or [`coreml-state`](../State/README.md) for CPU numbers.

## Limits

- Only for input that ends an utterance after 30 s, on iOS 18 or later. The SDK supports iOS 17.
- `lstx_allow(false)` stops new predictions, but one that already runs can still finish. What the system does with it in the background is not known. There is no [entitlement for background inference](../README.md#iphone).
- If the process is suspended during a prediction, the wait can count as a timeout. The text goes on, but the encoder must be prepared again.
- The limit of one second and the lower priority of the preparation are first guesses. Other values were not compared.
- The CPU history is released while Core ML has an utterance. But a prepared model and its state stay in memory while the CPU engine works after `lstx_allow(false)`, until `lstx_unload`. Memory on an iPhone is not measured.
- Recognition in the background was not tested with either engine.
