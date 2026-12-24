#!/bin/bash
# Check the external-data engine on an Apple Silicon Mac. Uses local data only.
#
# usage: check.sh <directory with the five CPU shards> [python with NumPy]
set -euo pipefail
if [ "$#" -lt 1 ]; then echo "usage: $0 <CPU shard directory> [python]" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
shards=$(cd "$1" && pwd)
python=${2:-python3}
umask 077
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 "$root/infra/impo-rewind-trial-models/prepare.py" "$tmp/data" --shards "$shards"
"$python" "$here/oracle.py" "$tmp/oracle"
python3 "$here/generate_files.py" "$tmp/files.h"
common=(-arch arm64 -mmacosx-version-min=13.3 -Wall -Wextra)
xcrun clang "${common[@]}" -std=c17 -I"$tmp" -I"$here" -c "$here/manifest.c" -o "$tmp/manifest.o"
xcrun clang++ "${common[@]}" -std=c++20 -mcpu=apple-a12 -O3 -ffp-contract=fast -fno-math-errno \
    -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU \
    -I"$root/solution/src" -I"$root/vad/native" -I"$here" -framework Accelerate \
    "$here/check.cpp" "$here/LocalSpeechTrial.cpp" "$root/vad/native/vad.cpp" "$tmp/manifest.o" \
    "$root"/solution/src/{decoder,encoder,features,math,model,packed}.cpp -o "$tmp/check"
python3 "$root/apple/prepare_samples.py" "$tmp/samples"
"$tmp/check" "$tmp/data" "$tmp/oracle" "$tmp/samples" "$tmp/scratch"
python3 "$here/scan.py" "$tmp/check" "$tmp/manifest.o"
