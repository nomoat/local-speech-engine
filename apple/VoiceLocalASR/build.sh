#!/bin/bash
# Build the static SDK with the vocabulary and calibration installed by setup.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-"$root/build.apple/VoiceLocalASR"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cd "$root/solution"
# Static library consumers need no special Mach-O sections or extra resources.
python3 - "$tmp/vocabulary.cpp" <<'PY'
from pathlib import Path
import sys
data = Path("vocab.bin").read_bytes()
with open(sys.argv[1], 'w') as f:
    f.write('#include <stddef.h>\nextern "C" const unsigned char voiceasr_vocab[] = {\n')
    for i in range(0, len(data), 32):
        f.write(','.join(map(str, data[i:i+32])) + ',\n')
    f.write('};\nextern "C" const size_t voiceasr_vocab_size = sizeof(voiceasr_vocab);\n')
PY
for sdk in iphoneos iphonesimulator; do
    target=arm64-apple-ios17.0
    if [ "$sdk" = iphonesimulator ]; then target=$target-simulator; fi
    mkdir -p "$tmp/$sdk" "$out/$sdk"
    for src in src/{decoder,encoder,features,math,model,packed}.cpp "$tmp/vocabulary.cpp" "$here/VoiceLocalASR.cpp"; do
        xcrun --sdk "$sdk" clang++ -target "$target" -mcpu=apple-a12 \
            -std=c++20 -O3 -ffp-contract=fast -fno-math-errno -Wall -Wextra \
            -DACCELERATE_NEW_LAPACK -DVOICEASR_STATIC_VOCAB -DVOICEASR_RUNTIME_CPU \
            -Isrc -c "$src" -o "$tmp/$sdk/$(basename "$src" .cpp).o"
    done
    xcrun libtool -static -o "$tmp/$sdk/libVoiceLocalASR.a" "$tmp/$sdk"/*.o
    cp "$here/VoiceLocalASR.h" "$here/module.modulemap" "$out/$sdk/"
    mv "$tmp/$sdk/libVoiceLocalASR.a" "$out/$sdk/"
    echo "Built $out/$sdk"
done
