#!/bin/bash
# Build one part of the experiment. No network access.
#
# usage: build.sh <new or empty output directory outside any repository> library
#        build.sh <...> tests [address|thread]
#        build.sh <...> tool <folder with Impo's LocalSpeech*.swift>
#
# library  arm64 iOS 18, device and simulator. It replaces the SDK library. Never
#          link both.
# tests    Mac programs without Core ML. address also checks undefined behavior.
# tool     Mac program that runs Impo's real pipeline. Its sources are only read.
set -euo pipefail
usage() { sed -n '4,6p' "$0" | cut -c3- >&2; exit 2; }
[ "$#" -ge 2 ] && [ "$#" -le 3 ] || usage
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
part=$2 option=${3:-}
extra=(-DASR_STATE_EXPERIMENT -DASR_EARLY_VOICE_EXPERIMENT)
case "$part:$option" in
    library:) ;;
    tests:) extra+=(-DEARLY_VOICE_TEST) ;;
    tests:address) extra+=(-DEARLY_VOICE_TEST -g -fsanitize=address,undefined -fno-sanitize-recover=undefined) ;;
    tests:thread) extra+=(-DEARLY_VOICE_TEST -g -fsanitize=thread) ;;
    tool:?*)
        impo=$(cd "$option" && pwd)
        for name in Engine Pipeline Segmenter; do
            [ -f "$impo/LocalSpeech$name.swift" ] || { echo "missing LocalSpeech$name.swift in $option" >&2; exit 2; }
        done
        extra+=(-DEARLY_VOICE_TEST) ;;
    *) usage ;;
esac
mkdir -p "$1"
out=$(cd "$1" && pwd)
if git -C "$out" rev-parse --git-dir >/dev/null 2>&1; then echo "Choose a folder outside any repository" >&2; exit 2; fi
if [ -n "$(ls -A "$out")" ]; then echo "$out is not empty" >&2; exit 2; fi
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT

flags=(-std=c++20 -O3 -fobjc-arc -Wall -Wextra -mcpu=apple-a12 -ffp-contract=fast -fno-math-errno
    -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU -DASR_SEGMENT_EXPERIMENT "${extra[@]}"
    -I"$root/solution/src" -I"$root/apple/LocalSpeechTrial" -I"$here/.." -I"$here/../State" -I"$here/../Lab" -I"$here")

# objects <sdk> <target> <source...>: the engine, and these files of the experiment.
objects() {
    local sdk=$1 target=$2 source
    shift 2
    "$here/../compile.sh" "$sdk" "$tmp/$sdk" "${extra[@]}"
    for source in "$@"; do
        xcrun --sdk "$sdk" clang++ -target "$target" "${flags[@]}" -c "$source" -o "$tmp/$sdk/$(basename "${source%.*}").o"
    done
}
encoder=("$here"/{Handoff,CacheFolder}.cpp "$here/EarlyVoice.mm" "$here"/../State/{CoreMLState,StateEngine}.mm "$here/../Lab/LabRun.mm")

# module <sdk> <folder>: the library with its headers.
module() {
    mkdir -p "$2"
    xcrun libtool -static -o "$2/libLocalSpeechTrial.a" "$tmp/$1"/*.o
    cp "$root/apple/LocalSpeechTrial/LocalSpeechTrial.h" "$here/LocalSpeechEarly.h" "$here/module.modulemap" "$2/"
}

case "$part" in
library)
    for sdk in iphoneos iphonesimulator; do
        target=arm64-apple-ios18.0
        if [ "$sdk" = iphonesimulator ]; then target=$target-simulator; fi
        objects "$sdk" "$target" "${encoder[@]}"
        module "$sdk" "$tmp/library/$sdk"
        # The test functions must not reach an app.
        xcrun nm -j "$tmp/library/$sdk/libLocalSpeechTrial.a" > "$tmp/symbols"
        if grep -E 'lstx_test|beforeQueue|beforeClaim|replayWorkers|ForTest' "$tmp/symbols"; then echo "the library has test functions" >&2; exit 1; fi
        grep -q '^_lstx_prepare$' "$tmp/symbols"
    done
    mv "$tmp/library"/* "$out/"
    ;;
tests)
    objects macosx arm64-apple-macosx15.0 "$here/Handoff.cpp"
    frameworks=(-framework Accelerate -framework CoreML -framework CoreVideo -framework Foundation)
    for name in handoff:early-voice-tests replay:early-voice-replay-tests; do
        xcrun --sdk macosx clang++ -target arm64-apple-macosx15.0 "${flags[@]}" "$here/test_${name%%:*}.cpp" "$tmp"/macosx/*.o \
            "${frameworks[@]}" -o "$tmp/${name#*:}"
    done
    xcrun --sdk macosx clang++ -target arm64-apple-macosx15.0 "${flags[@]}" "$here"/{test_cache,CacheFolder}.cpp -o "$tmp/early-voice-cache-tests"
    mv "$tmp"/early-voice-{tests,replay-tests,cache-tests} "$out/"
    ;;
tool)
    objects macosx arm64-apple-macosx15.0 "${encoder[@]}"
    module macosx "$tmp/module"
    cp "$here/LocalSpeechEarlyTest.h" "$tmp/module/"
    printf 'module LocalSpeechEarlyTest {\n    header "LocalSpeechEarlyTest.h"\n}\n' >> "$tmp/module/module.modulemap"
    sources=("$impo"/LocalSpeech{Engine,Pipeline,Segmenter}.swift)
    # Without LOCAL_ASR_TRIAL, the engine file has only the protocols.
    xcrun --sdk macosx swiftc -swift-version 5 -O -parse-as-library -module-name EarlyVoiceExercise -target arm64-apple-macosx15.0 \
        -module-cache-path "$tmp/modules" -I "$tmp/module" -L "$tmp/module" \
        "$here"/{Exercise,EarlyVoiceEngines}.swift "${sources[@]}" -o "$tmp/early-voice"
    # Shows which version of Impo's files this was.
    (cd "$impo" && shasum -a 256 LocalSpeech{Engine,Pipeline,Segmenter}.swift) > "$out/impo-sources.sha256"
    mv "$tmp/early-voice" "$out/"
    ;;
esac
echo "Built $part in $out"
