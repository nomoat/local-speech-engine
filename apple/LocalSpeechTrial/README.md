# LocalSpeechTrial for iOS

A static library for the internal Impo local test. It runs the streaming recognizer and VAD v4 from verified files that the app downloads. It contains no weights, vocabulary, calibration or download code. VoiceIME keeps using `apple/VoiceLocalASR`, whose build and API are unchanged.

## Build

Run `tools/bootstrap_assets.sh` first to supply the data needed for the package scan. Set `TRIAL_MODEL_ORIGIN` to your authorized HTTPS download origin.

```sh
./apple/LocalSpeechTrial/build.sh "$SDK"
```

`$SDK` is an absolute path outside any repository. The script writes this layout, scans it for private data and records its sources:

```text
$SDK/iphoneos/{libLocalSpeechTrial.a,LocalSpeechTrial.h,module.modulemap}
$SDK/iphonesimulator/{libLocalSpeechTrial.a,LocalSpeechTrial.h,module.modulemap}
$SDK/receipt.json
```

`receipt.json` has the version, commit, whether the sources were clean, the Xcode version and the SHA-256 of each file. Use only an SDK with `cleanSources: true` for a signed build. The module map links the library, libc++ and Accelerate, so the app needs only the search paths.

The binary carries the string `LocalSpeechTrial/1.1.0 external-data`. Search for that string in a release build, because C symbol names are stripped.

## Use

- Call `lst_cpu_supported()` first. The engine needs A12 or later. The version, manifest and support functions are safe on every arm64 device.
- `lst_model_open` maps the eight files, checks sizes and SHA-256 on the mappings and names the file that failed.
- The detector returns one probability for every 10 ms. It decides nothing. The app applies the main window of `tools/vad_v4_scores.py`.
- The recognizer never cuts by itself, unlike `voiceasr_push`. Call `finish` at each VAD boundary, and before the next push when `lst_recognizer_needs_boundary` is true.

## CPU use

- **Kernels.** The engine picks I8MM (A15 and later), SDOT (A13 and later) or plain NEON at run time. All three compute the same integers, so the output bits are equal.
- **Threads.** A 160 ms group runs on the calling thread while the stream keeps up. If more audio is waiting, or a group starts within 32 ms of the previous one, encoder projections use the fastest measured count of 1, 2 or 4 threads. This applies to a long first push, to `finish` and to a slow device.
- **Measuring.** `lst_test_route` pins a kernel and thread count. `lst_profile_start` and `lst_profile_stop` return the time per stage. Use them in test apps only. Feed audio at normal speed when comparing CPU time, because a fast replay counts as waiting audio.

## Check

```sh
./apple/LocalSpeechTrial/check.sh <folder with the five CPU shards> nonstream/.venv/bin/python
./apple/VoiceLocalASR/check.sh
python3 solution/tests/check.py
```

The first command compares the VAD with `vad/infer.py` on 11 inputs and several chunk sizes. Every probability must agree within 0.0001 and every event must fall on the same frame. It also checks the public transcripts, equal interim and final text on every kernel and thread count, reopening the model, damaged files and the long-utterance limit. The other two confirm that the embedded builds still give the same results.

This proves agreement with `vad/infer.py`. The PCM front end uses the calibration documented in the [VAD guide](../../vad/README.md).

`scan.py` searches an SDK, app or IPA for private data. Run the positive control on a VoiceLocalASR library before trusting a clean result:

```sh
./apple/LocalSpeechTrial/scan.py --expect-found <VoiceLocalASR>/iphoneos/libVoiceLocalASR.a
./apple/LocalSpeechTrial/scan.py --shards <CPU shards> Instant.ipa
```

See [the data service](../../infra/impo-rewind-trial-models/README.md) for the file list and access controls.
