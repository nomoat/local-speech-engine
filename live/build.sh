#!/bin/sh
# Build live/asr-live from the streaming engine, the VAD and the driver.
set -eu
cd "$(dirname "$0")"
build=$(mktemp -d ./build.XXXXXXXX)
tmp="$build/asr-live"
trap 'rm -f "$tmp"; rmdir "$build"' EXIT
xcrun clang++ -arch arm64 -std=c++20 -O3 -ffp-contract=fast -fno-math-errno \
    -Wall -Wextra -mmacosx-version-min=13.3 -DACCELERATE_NEW_LAPACK \
    -I../solution/src -I../vad/native \
    -framework Accelerate -Wl,-sectcreate,__TEXT,__asrvocab,../solution/vocab.bin \
    main.cpp ../vad/native/vad.cpp \
    ../solution/src/decoder.cpp ../solution/src/encoder.cpp ../solution/src/features.cpp \
    ../solution/src/math.cpp ../solution/src/model.cpp ../solution/src/packed.cpp \
    -o "$tmp"
chmod 755 "$tmp"
mv -f "$tmp" asr-live
