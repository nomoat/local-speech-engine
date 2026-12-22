#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../solution"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
weights=$(python3 - <<'PY'
from pathlib import Path
import json
f=next(f for f in json.loads(Path('../manifest.json').read_text())['files'] if f.get('hub_path','').startswith('cpu/'))
print(Path('..', f['path']).parent)
PY
)
python3 "$here/../prepare_samples.py" "$tmp/samples"
for mode in auto baseline; do
    flags=()
    if [ "$mode" = baseline ]; then flags=(-DVOICEASR_TEST_BASELINE); fi
    xcrun clang++ -std=c++20 -arch arm64 -mcpu=apple-a12 -mmacosx-version-min=13.3 \
        -O3 -ffp-contract=fast -fno-math-errno -DACCELERATE_NEW_LAPACK -DVOICEASR_RUNTIME_CPU \
        -Wall -Wextra -Isrc -framework Accelerate -Wl,-sectcreate,__TEXT,__asrvocab,vocab.bin \
        "${flags[@]}" "$here/check.cpp" "$here/VoiceLocalASR.cpp" \
        src/{decoder,encoder,features,math,model,packed}.cpp -o "$tmp/check"
    "$tmp/check" "$weights" "$tmp/samples"
done
