#!/bin/sh
# One-time setup. Inference never runs this script or a package manager.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
offline=--offline
if [ "$#" -gt 1 ]; then
    echo "usage: $0 [--offline | --download]" >&2
    exit 2
fi
case "${1:-}" in
    --download) offline= ;;
    --offline|"") ;;
    *) echo "usage: $0 [--offline | --download]" >&2; exit 2 ;;
esac
if ! command -v uv >/dev/null; then
    echo "Install uv for one-time environment setup." >&2
    exit 1
fi
if ! test -x "$here/.venv/bin/python"; then
    uv venv $offline --python 3.13 "$here/.venv"
fi
python="$here/.venv/bin/python"
if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo "The virtual environment requires Python 3.12 or newer." >&2
    exit 1
fi
if [ -n "$offline" ]; then
    "$python" "$here/resources.py"
else
    "$python" "$here/../tools/bootstrap_assets.py" --second-pass
fi
uv pip install $offline --python "$python" -r "$here/requirements.txt"
