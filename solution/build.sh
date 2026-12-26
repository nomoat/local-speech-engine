#!/bin/sh
set -eu
cd "$(dirname "$0")"
build=$(mktemp -d ./build.XXXXXXXX)
tmp="$build/asr-engine"
trap 'rm -f "$tmp"; rmdir "$build"' EXIT
xcrun clang++ -arch arm64 -std=c++20 -O3 -ffp-contract=fast -fno-math-errno \
    -Wall -Wextra -mmacosx-version-min=13.3 -DACCELERATE_NEW_LAPACK \
    -framework Accelerate -DASR_EXTERNAL_DATA -DASR_DESKTOP_DATA \
    src/*.cpp -o "$tmp"
chmod 755 "$tmp"
mv -f "$tmp" asr-engine
