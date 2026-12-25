#!/bin/bash
# Compile the engine and the experiment for one platform. Used by the other
# scripts.
#
# usage: compile.sh <macosx|iphoneos|iphonesimulator> <new object folder> [more C++ flags]
set -euo pipefail
if [ "$#" -lt 2 ]; then echo "usage: $0 <sdk> <object folder> [more C++ flags]" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
sdk="$root/apple/LocalSpeechTrial"
platform=$1 out=$2
shift 2
case "$platform" in
    macosx) target=arm64-apple-macosx15.0 ;;
    iphoneos) target=arm64-apple-ios18.0 ;;
    iphonesimulator) target=arm64-apple-ios18.0-simulator ;;
    *) echo "unknown platform: $platform" >&2; exit 2 ;;
esac
mkdir -p "$out"
python3 "$sdk/generate_files.py" "$out/files.h"
xcrun --sdk "$platform" clang -target "$target" -std=c17 -Os -Wall -Wextra \
    -I"$out" -I"$sdk" -c "$sdk/manifest.c" -o "$out/manifest.o"
for src in "$root"/solution/src/{decoder,encoder,features,math,model,packed}.cpp "$root/vad/native/vad.cpp" \
    "$sdk/LocalSpeechTrial.cpp" "$here"/{CoreMLSupport,CoreMLSegments,PackageRestore,Benchmark}.mm; do
    name=$(basename "$src")
    # The same options as the product SDK, plus the experiment macros.
    xcrun --sdk "$platform" clang++ -target "$target" -mcpu=apple-a12 \
        -std=c++20 -O3 -ffp-contract=fast -fno-math-errno -fobjc-arc -Wall -Wextra \
        -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU -DASR_SEGMENT_EXPERIMENT "$@" \
        -I"$root/solution/src" -I"$root/vad/native" -I"$sdk" -I"$here" -c "$src" -o "$out/${name%.*}.o"
done
