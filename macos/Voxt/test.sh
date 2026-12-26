#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
v="$PWD/macos/Voxt"
out="$PWD/build.voxt"
app="$out/Voxt Local.app"
helper="$app/Contents/Helpers/asr-live"
[[ -x "$helper" ]] || { echo 'Build first with macos/Voxt/build.sh' >&2; exit 1; }
codesign --verify --deep --strict "$app"
"$v/Tests/signing.sh"
VOXT_CHECK_NETWORK=1 "$app/Contents/MacOS/Voxt Local"
VOXT_CHECK_NETWORK=1 "$helper"
second="$app/Contents/Resources/SecondPass"
VOXT_CHECK_NETWORK=1 "$second/python/bin/voxt-second-pass" -I -B "$second/nonstream/serve.py"
export ASR_MODEL="$out/test-models"
python3 tools/bootstrap_assets.py --offline --app-support "$ASR_MODEL" --from-checkout "$PWD"
if [[ -f "$PWD/assets/model/metal/prompt.json" ]]; then
    python3 tools/bootstrap_assets.py --offline --app-support "$ASR_MODEL" --from-checkout "$PWD" --second-pass
fi
for sample in assets/samples/public_0*.pcm; do
    "$helper" --text --no-second-pass "$sample" | cmp - <(python3 -c 'import json, sys; print(json.load(sys.stdin))' < "$(dirname "$sample")/$(basename "$sample" .pcm).expected.json")
done
echo 'PASS  signatures, IPv4/IPv6 network denials in all three processes, 3 PCM reference files'
# A spoken name for the hotword test, from a system voice when this Mac has it.
name="$out/name.pcm"
rm -f "$name"
if say -v Tingting -r 185 -o "$out/name.aiff" "$(python3 -c 'print("\u8bf7\u628a\u4f1a\u8bae\u7eaa\u8981\u53d1\u7ed9\u5f20\u5c71\uff0c\u4e0b\u5348\u4e09\u70b9\u524d\u4ea4\u7ed9\u6211\u3002")')" 2> /dev/null &&
    afconvert -f WAVE -d LEI16@16000 -c 1 "$out/name.aiff" "$out/name.wav" 2> /dev/null; then
    python3 -c 'import sys, wave; w = wave.open(sys.argv[1]); open(sys.argv[2], "wb").write(w.readframes(w.getnframes()))' \
        "$out/name.wav" "$name"
fi
export VOXT_TEST_MODELS="$ASR_MODEL"
export VOXT_TEST_APP="$app" VOXT_TEST_NAME_PCM="$name"
export VOXT_TEST_WEIGHTS="$PWD/assets/model/metal"
xcrun clang -arch arm64 -mmacosx-version-min=26.0 -c "$v/Voxt/Support/NetworkPolicy.c" -o "$out/offline.o"
xcrun swiftc -DVOXT_LOCAL_TESTS -swift-version 5 -parse-as-library -O "$v"/Voxt/Transcription/*.swift \
    "$v/Voxt/Support/AudioInputDeviceManager.swift" "$v/Voxt/Support/TranscriptionHistoryStore.swift" "$v/Tests/DictationTests.swift" \
    "$out/offline.o" -o "$out/dictation-test"
"$out/dictation-test" "$PWD/assets/samples" "$helper"
"$v/Tests/interface.sh"
