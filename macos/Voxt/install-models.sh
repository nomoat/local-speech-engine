#!/bin/bash
# Run the copy inside the signed application. An optional source checkout
# supplies model data for an offline install. The application already contains
# the TinyASR models.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
python="$here/python/bin/voxt-second-pass"
[[ -x "$python" ]] || { echo 'Run the installer packaged with Voxt Local.' >&2; exit 1; }
models="$HOME/Library/Application Support/Voxt Local/Models"
args=(--app-support "$models")
if [[ -n "${1:-}" ]]; then args+=(--from-checkout "$1" --offline); fi
"$python" -I -B "$here/tools/bootstrap_assets.py" "${args[@]}"
"$python" -I -B "$here/tools/bootstrap_assets.py" "${args[@]}" --second-pass ||
    echo 'Using live transcription only. Run the installer again to add the second pass.' >&2
