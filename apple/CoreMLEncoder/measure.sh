#!/bin/bash
# Run the routes one after another, each in its own process, then compare them.
#
# usage: measure.sh <coreml-asr> <data> <compiled> <pcm> <new result folder> [realtime|fast] [passes]
set -euo pipefail
if [ "$#" -lt 5 ]; then echo "usage: $0 <coreml-asr> <data> <compiled> <pcm> <result folder> [realtime|fast] [passes]" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
tool=$1 data=$2 compiled=$3 pcm=$4 out=$5 pace=${6:-realtime} passes=${7:-1}
umask 077
mkdir "$out"
# Forward and back, so that a drift in temperature or load is visible.
order=(native cpu ane all all ane cpu native)
status=0
for i in "${!order[@]}"; do
    route=${order[$i]}
    # A failed route keeps its error in the JSON. The others still run.
    "$tool" run "$data" "$route" "$compiled" "$pcm" "$pace" "$passes" > "$out/$i-$route.json" || status=$?
done
"$tool" run "$data" segments - "$pcm" fast 1 > "$out/8-segments.json" || status=$?
python3 "$here/report.py" "$out"/*.json || status=$?
exit "$status"
