# Speech during the first Core ML load

The first load of the [single-prediction encoder](../State/README.md) can take long on a new device. This experiment lets speech start on the CPU engine at once, while the encoder is prepared on another thread. A new utterance uses the Neural Engine route only if it is ready by then.

**Status: written, not built or tested yet.** Off by default, not in the SDK, the product or the [lab app](../Lab/README.md). There is no iPhone app and no iPhone result. It does not make the load faster.

## How it works

`EncoderGroup` is the only seam: the history of the encoder lives behind it, and the decoder and the text do not.

| Event | What happens |
|---|---|
| An utterance starts | It takes the Core ML encoder if that is allowed and ready, else the CPU engine. It never moves from the CPU engine to Core ML. |
| A prediction fails, or takes longer than one second | The CPU engine rebuilds its history from the inputs that were kept, then computes the failed group. The Core ML encoder is given up until someone prepares it again. |
| The app leaves the foreground | The same change at the next group, but the model stays. New utterances use it after the app returns. |
| More than 800 rows | The same change. The model stays. |
| Memory pressure | `lstx_unload` gives up the model. |

- **Text** only grows. The decoder is not repeated, so nothing is lost or said twice. The text of a mixed utterance can differ from both pure engines.
- **The price of a failure is a pause.** The rebuild repeats the encoder for that utterance so far. The recording and the voice detection go on, and the audio waits. `replayMs` has the time. A normal run has no double work.
- **One worker thread** for the whole process prepares, predicts and releases the model. A call that never returns therefore costs one thread and one model, and a new preparation is refused as `LSTX_BUSY` until it ends.
- **A stop during the load** returns at once. The late model is released and never used.

**A crash inside Core ML still ends the process.** Nothing in the process can prevent that. An app must save its recording independently, and should not prepare the encoder automatically after a start that ended this way.

## Use

`LocalSpeechEarly.h` has the rules of each function. The library contains all `lst_*` functions under the module name of the SDK, so it replaces the SDK library. Never link both.

```c
LSTXSession *session = lstx_open(data, &status, &file); // Like lst_model_open.
LSTRecognizer *recognizer = lstx_recognizer_open(session); // Then the usual lst_ functions.
lstx_allow(session, true);                               // Only in the foreground.
lstx_prepare(session, supplement, sha256, caches);       // Returns at once.
```

`EarlyVoiceEngines.swift` connects this to the protocols of Impo, whose `LocalSpeechPipeline` stays as it is.

All paths must be absolute. The compiled models are in `LocalSpeechEarlyVoice/models` inside the given cache folder. The code that restores them deletes everything else there. So a folder of that name is used only with the mark that this library made, and links, shared folders and a cache that overlaps the input are refused. The preparation then fails, and the CPU engine is not affected.

## Build and test

Each part needs its own new folder outside any repository.

```sh
./build.sh "$OUT/library" library
./build.sh "$OUT/tests" tests           # also: tests address, tests thread
./build.sh "$OUT/tool" tool "$IMPO/ios/App/Sources"

"$OUT/tests/early-voice-cache-tests" "$OUT/cache-tests"   # small files in a new folder
"$OUT/tests/early-voice-tests" "$DATA" "$PCM"             # needs 40 s of audio
```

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
- The limit of one second and the lower priority of the preparation are first guesses, not measured.
- The CPU history is released while Core ML has an utterance. But a prepared model and its state stay in memory while the CPU engine works after a return from the background. Peak memory is not measured.
