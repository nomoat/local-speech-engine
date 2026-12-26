#!/bin/bash
# Put the second-pass recognizer into an app bundle: a private Python, MLX and
# the recognizer code, each program file signed with the app's identity. The
# model data stays outside the application.
#   bundle-second-pass.sh <Resources/SecondPass> <signing identity>
set -euo pipefail
cd "$(dirname "$0")/../.."
target=$1
identity=$2
venv=$PWD/nonstream/.venv
[[ -x "$venv/bin/python" ]] || { echo 'Run nonstream/setup.sh once before this build.' >&2; exit 1; }
home=$(dirname "$(dirname "$("$venv/bin/python" -c 'import os, sys; print(os.path.realpath(sys.executable))')")")
version=$("$venv/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
site="$venv/lib/python$version/site-packages"
rm -rf "$target"
mkdir -p "$target/python/bin" "$target/python/lib" "$target/nonstream" "$target/solution/src" "$target/assets/model"
# Python under the name that Activity Monitor shows for this process.
cp "$home/bin/python$version" "$target/python/bin/voxt-second-pass"
cp "$home/lib/libpython$version.dylib" "$target/python/lib/"
rsync -a --exclude __pycache__ --exclude site-packages --exclude test --exclude idlelib --exclude tkinter \
    --exclude turtledemo --exclude ensurepip --exclude 'config-*' --exclude '_tkinter*' --exclude '_test*' \
    --exclude '_ctypes_test*' --exclude '_xx*' "$home/lib/python$version" "$target/python/lib/"
packages="$target/python/lib/python$version/site-packages"
mkdir -p "$packages"
rsync -a --exclude __pycache__ --exclude include --exclude share --exclude cmake "$site/mlx" "$packages/"
rsync -a --exclude __pycache__ --exclude tests --exclude '*.pyi' "$site/numpy" "$site/tokenizers" "$packages/"
cp nonstream/{__init__,network,recognizer,resources,weights,serve}.py "$target/nonstream/"
cp manifest.json "$target/"
mkdir -p "$target/assets/model/common" "$target/assets/model/metal"
cp assets/model/common/parameters.bin "$target/assets/model/common/"
cp assets/model/metal/prompt.json "$target/assets/model/metal/"
cp assets/model/metal/tokenizer.json "$target/assets/model/metal/"
python="$target/python/bin/voxt-second-pass"
# The bundle is sealed, so Python must never write byte code into it later.
"$python" -I -m compileall -q --invalidation-mode unchecked-hash "$target/python/lib" "$target/nonstream"
find "$target" -type f \( -name '*.dylib' -o -name '*.so' \) -print0 |
    xargs -0 codesign --force --sign "$identity" --timestamp=none 2> /dev/null
codesign --force --sign "$identity" --timestamp=none --options runtime \
    --identifier com.nomoat.VoxtLocal.second-pass "$python" 2> /dev/null
unsigned=$(find "$target" -type f -exec sh -c 'head -c 4 "$1" | xxd -p | grep -qE "^(cffaedfe|cafebabe)$"' _ {} \; -print |
    while IFS= read -r file; do codesign --verify --strict "$file" 2>/dev/null || echo "$file"; done)
[[ -z "$unsigned" ]] || { printf 'Not signed:\n%s\n' "$unsigned" >&2; exit 1; }
VOXT_CHECK_NETWORK=1 "$python" -I -B "$target/nonstream/serve.py"
