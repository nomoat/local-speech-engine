# VoiceLocalASR for iOS

This static library runs the streaming engine in the host app. A keyboard or Live Activity extension reads shared state and new text from the host. Build on an Apple silicon Mac with Xcode. The library supports arm64 devices and arm64 simulators on iOS 17 or later.

## Build

Prepare the vocabulary and calibration with the [project setup](../../assets/model/README.md). Run the following commands at the project root. Adjust the output path for your app.

~~~sh
tools/bootstrap_assets.sh
./apple/VoiceLocalASR/build.sh ../VoiceIME/ios/Vendor/VoiceLocalASR
~~~

The build produces a separate library, C header and Clang module map per platform. The static library embeds vocabulary and calibration. Keep the build output and access codes private. For a library that reads these data at runtime, see [LocalSpeechTrial](../LocalSpeechTrial/).

In VoiceIME, choose **Speech provider → On device** and enter the operator's access code. The [download service](../../infra/voiceime-models/) supplies five CPU shards totaling 320 MiB. The app stores them in Application Support and excludes them from device backups. Recognition runs without a network connection.

## Audio and lifecycle

Use a serial queue for each context. Copy any returned C string before the next call.

1. `voiceasr_open` checks the lengths and SHA-256 digests and maps the five shards read-only.
2. `voiceasr_push` accepts an even number of bytes of raw 16 kHz mono PCM16. The first feature group requires 175 ms of audio. Subsequent groups consume 160 ms. Each call returns only new, complete UTF-8 text.
3. `voiceasr_finish` drains delayed tokens and resets the context. `voiceasr_cancel` discards the current utterance.
4. `voiceasr_close` releases the file mappings and buffers.

After ten seconds the recognizer prefers to cut at a pause. It drains by 30 seconds or before the decoder runs out of positions. Hard cuts during continuous speech can lose context. Time to first text depends on the speech as well as the initial feature window.

## CPU scheduling

The engine selects integer kernels at runtime. Where available, four-row 4-bit encoder projections use I8MM, and other quantized projections use SDOT. With SDOT only, all quantized projections use SDOT. Other devices use NEON multiplication and pairwise addition. Eight-bit layers accumulate integer products directly. Rounding can affect close predictions.

With no backlog the engine uses the calling thread. If the next group starts within 32 ms of the previous one finishing, or if `finish` drains the tail, the encoder may use parallel projections. The first backlog compares 1, 2 and 4 workers across 24 real projections. It discards one warm-up per count and chooses by the median of seven observations. It runs no extra inference and stores no device profile. Current system load affects this choice.

The optional [host checks](check.sh) and [iOS checks](test-ios.sh) cover sample transcripts, partial results, cancellation and draining. Simulator measurements reflect the Mac CPU and cannot establish iPhone performance or battery use.
