#!/bin/bash
# Build the external-data SDK for the Impo trial. No network access. The output
# contains no weights, vocabulary, calibration or download code.
#
# usage: build.sh <output directory outside any repository>
set -euo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <output directory>" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
python3 "$here/generate_files.py" "$tmp/files.h"
for sdk in iphoneos iphonesimulator; do
    target=arm64-apple-ios17.0
    if [ "$sdk" = iphonesimulator ]; then target=$target-simulator; fi
    mkdir -p "$tmp/$sdk" "$out/$sdk"
    # The entry checks must also run on devices older than A12.
    xcrun --sdk "$sdk" clang -target "$target" -std=c17 -Os -Wall -Wextra \
        -I"$tmp" -I"$here" -c "$here/manifest.c" -o "$tmp/$sdk/manifest.o"
    for src in "$root"/solution/src/{decoder,encoder,features,math,model,packed}.cpp \
        "$root/vad/native/vad.cpp" "$here/LocalSpeechTrial.cpp"; do
        xcrun --sdk "$sdk" clang++ -target "$target" -mcpu=apple-a12 \
            -std=c++20 -O3 -ffp-contract=fast -fno-math-errno -Wall -Wextra \
            -fvisibility=hidden -fvisibility-inlines-hidden \
            -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU \
            -I"$root/solution/src" -I"$root/vad/native" -I"$here" \
            -c "$src" -o "$tmp/$sdk/$(basename "$src" .cpp).o"
    done
    xcrun libtool -static -o "$tmp/$sdk/libLocalSpeechTrial.a" "$tmp/$sdk"/*.o
    cp "$here/LocalSpeechTrial.h" "$here/module.modulemap" "$out/$sdk/"
    mv "$tmp/$sdk/libLocalSpeechTrial.a" "$out/$sdk/"
done
python3 "$here/scan.py" "$out"
python3 "$here/receipt.py" "$out"
