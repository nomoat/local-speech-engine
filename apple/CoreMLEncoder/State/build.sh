#!/bin/bash
# Build the stateful experiment: a Mac command line tool and an arm64 iOS static
# library. Never link this library together with the SDK or the other experiment.
#
# usage: build.sh <output directory outside any repository>
set -euo pipefail
if [ "$#" -ne 1 ]; then echo "usage: $0 <output directory>" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
if git -C "$out" rev-parse --git-dir >/dev/null 2>&1; then echo "Choose a folder outside any repository" >&2; exit 2; fi
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
flags=(-std=c++20 -O3 -fobjc-arc -Wall -Wextra -mcpu=apple-a12 -ffp-contract=fast -fno-math-errno
    -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU -DASR_SEGMENT_EXPERIMENT -DASR_STATE_EXPERIMENT
    -I"$root/solution/src" -I"$root/apple/LocalSpeechTrial" -I"$here/.." -I"$here")
"$here/../compile.sh" macosx "$tmp/macosx" -DASR_STATE_EXPERIMENT
"$here/../compile.sh" iphoneos "$tmp/iphoneos" -DASR_STATE_EXPERIMENT
for name in CoreMLState StateEngine; do
    xcrun --sdk iphoneos clang++ -target arm64-apple-ios18.0 "${flags[@]}" -c "$here/$name.mm" -o "$tmp/iphoneos/$name.o"
done
xcrun --sdk macosx clang++ -target arm64-apple-macosx15.0 "${flags[@]}" "$here"/{CoreMLState,StateEngine,main}.mm "$tmp"/macosx/*.o \
    -framework Accelerate -framework CoreML -framework CoreVideo -framework Foundation -o "$tmp/coreml-state"
xcrun libtool -static -o "$tmp/libCoreMLStateExperiment.a" "$tmp"/iphoneos/*.o
mv "$tmp/coreml-state" "$tmp/libCoreMLStateExperiment.a" "$out/"
echo "Built $out/coreml-state and $out/libCoreMLStateExperiment.a"
