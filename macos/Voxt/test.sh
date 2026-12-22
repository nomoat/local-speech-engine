#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
v="$PWD/macos/Voxt"
out="$PWD/build.voxt"
app="$out/Voxt Local.app"
helper="$app/Contents/Helpers/asr-engine"
[[ -x "$helper" ]] || { echo 'Build first with macos/Voxt/build.sh' >&2; exit 1; }
codesign --verify --deep --strict "$app"
"$v/Tests/signing.sh"
VOXT_CHECK_NETWORK=1 "$app/Contents/MacOS/Voxt Local"
VOXT_CHECK_NETWORK=1 "$helper"
for sample in assets/samples/public_0*.pcm; do
    "$helper" "$sample" | cmp - <(python3 -c 'import json, sys; print(json.load(sys.stdin))' < "$(dirname "$sample")/$(basename "$sample" .pcm).expected.json")
done
echo 'PASS  signatures, IPv4/IPv6 network denials in both processes, 3 PCM reference files'
xcrun clang -arch arm64 -mmacosx-version-min=26.0 -c "$v/Voxt/Support/NetworkPolicy.c" -o "$out/offline.o"
xcrun swiftc -swift-version 5 -parse-as-library -O "$v"/Voxt/Transcription/*.swift \
    "$v/Voxt/Support/AudioInputDeviceManager.swift" "$v/Voxt/Support/TranscriptionHistoryStore.swift" "$v/Tests/DictationTests.swift" \
    "$out/offline.o" -o "$out/dictation-test"
"$out/dictation-test" "$PWD/assets/samples" "$helper"
"$v/Tests/interface.sh"
