#!/bin/sh
# Build linux/client/asr-remote on an Apple silicon Mac.
set -eu
cd "$(dirname "$0")"
build=$(mktemp -d ./build.XXXXXXXX)
trap 'rm -f "$build/asr-remote"; rmdir "$build"' EXIT
xcrun clang++ -arch arm64 -std=c++20 -O3 -ffp-contract=fast -fno-math-errno \
    -Wall -Wextra -mmacosx-version-min=13.3 -DACCELERATE_NEW_LAPACK \
    -I../../solution/src -I../../vad/native -framework Accelerate \
    main.cpp ../../vad/native/vad.cpp -o "$build/asr-remote"
mv -f "$build/asr-remote" asr-remote
