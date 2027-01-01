#!/bin/sh
# Prepare the server on x86-64 Linux: Python packages, verified model files and the build.
# Needs python3 with venv, and the hf command for a first download.
set -eu
cd "$(dirname "$0")/.."
test -x linux/.venv/bin/python || python3 -m venv linux/.venv
# The versions of nonstream/requirements.txt, without MLX.
grep -v '^mlx' nonstream/requirements.txt | linux/.venv/bin/pip install -q -r /dev/stdin
tools/bootstrap_assets.sh "$@"
tools/bootstrap_assets.sh --second-pass "$@"
linux/build.sh
