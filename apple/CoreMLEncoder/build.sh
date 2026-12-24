#!/bin/bash
# Build the experiment: a Mac command line tool and an arm64 iOS static library.
# Never link this library together with the product SDK. No network access.
#
# usage: build.sh <output directory outside any repository>
set -euo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <output directory>" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
sdk="$root/apple/LocalSpeechTrial"
mkdir -p "$1"
out=$(cd "$1" && pwd)
if git -C "$out" rev-parse --git-dir >/dev/null 2>&1; then echo "Choose a folder outside any repository" >&2; exit 2; fi
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
python3 "$sdk/generate_files.py" "$tmp/files.h"
for platform in macosx iphoneos; do
    target=arm64-apple-macosx15.0
    if [ "$platform" = iphoneos ]; then target=arm64-apple-ios18.0; fi
    mkdir -p "$tmp/$platform"
    xcrun --sdk "$platform" clang -target "$target" -std=c17 -Os -Wall -Wextra \
        -I"$tmp" -I"$sdk" -c "$sdk/manifest.c" -o "$tmp/$platform/manifest.o"
    sources=("$root"/solution/src/{decoder,encoder,features,math,model,packed}.cpp "$root/vad/native/vad.cpp"
        "$sdk/LocalSpeechTrial.cpp" "$here/CoreMLSegments.mm" "$here/PackageRestore.mm")
    if [ "$platform" = macosx ]; then sources+=("$here/main.mm"); fi
    for src in "${sources[@]}"; do
        name=$(basename "$src")
        # The same options as the product SDK, plus the experiment macro.
        xcrun --sdk "$platform" clang++ -target "$target" -mcpu=apple-a12 \
            -std=c++20 -O3 -ffp-contract=fast -fno-math-errno -fobjc-arc -Wall -Wextra \
            -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU -DASR_SEGMENT_EXPERIMENT \
            -I"$root/solution/src" -I"$root/vad/native" -I"$sdk" -I"$here" -c "$src" -o "$tmp/$platform/${name%.*}.o"
    done
done
xcrun --sdk macosx clang++ -target arm64-apple-macosx15.0 "$tmp"/macosx/*.o \
    -framework Accelerate -framework CoreML -framework CoreVideo -framework Foundation -o "$tmp/coreml-asr"
xcrun libtool -static -o "$tmp/libCoreMLEncoderExperiment.a" "$tmp"/iphoneos/*.o
mv "$tmp/coreml-asr" "$tmp/libCoreMLEncoderExperiment.a" "$out/"
echo "Built $out/coreml-asr and $out/libCoreMLEncoderExperiment.a"
