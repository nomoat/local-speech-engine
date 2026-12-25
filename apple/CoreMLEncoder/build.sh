#!/bin/bash
# Build the experiment: a Mac command line tool and an arm64 iOS static library.
# Never link this library together with the product SDK. No network access.
#
# usage: build.sh <output directory outside any repository>
set -euo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <output directory>" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
if git -C "$out" rev-parse --git-dir >/dev/null 2>&1; then echo "Choose a folder outside any repository" >&2; exit 2; fi
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
"$here/compile.sh" macosx "$tmp/macosx"
"$here/compile.sh" iphoneos "$tmp/iphoneos"
xcrun --sdk macosx clang++ -target arm64-apple-macosx15.0 -std=c++20 -O3 -fobjc-arc -Wall -Wextra -DASR_SEGMENT_EXPERIMENT \
    -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU -mcpu=apple-a12 -ffp-contract=fast -fno-math-errno \
    -I"$root/solution/src" -I"$root/apple/LocalSpeechTrial" -I"$here" "$here/main.mm" "$tmp"/macosx/*.o \
    -framework Accelerate -framework CoreML -framework CoreVideo -framework Foundation -o "$tmp/coreml-asr"
xcrun libtool -static -o "$tmp/libCoreMLEncoderExperiment.a" "$tmp"/iphoneos/*.o
mv "$tmp/coreml-asr" "$tmp/libCoreMLEncoderExperiment.a" "$out/"
echo "Built $out/coreml-asr and $out/libCoreMLEncoderExperiment.a"
