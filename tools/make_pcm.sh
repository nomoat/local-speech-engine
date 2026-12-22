#!/bin/sh
# Convert an audio file to 16000 Hz mono signed 16-bit little-endian raw PCM.
set -eu
if [ "$#" -lt 2 ]; then
  echo "usage: $0 <input-audio> <output.pcm>" >&2
  exit 2
fi
in=$1
out=$2
if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -y -i "$in" -ar 16000 -ac 1 -f s16le "$out" >/dev/null 2>&1
else
  tmp=$(mktemp -t asr).caf
  afconvert -f caff -d LEI16@16000 -c 1 "$in" "$tmp"
  # afconvert writes CAF; extract the PCM payload is safer with ffmpeg.
  if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -y -i "$tmp" -ar 16000 -ac 1 -f s16le "$out" >/dev/null 2>&1
  else
    echo "ffmpeg is required to produce raw s16le PCM" >&2
    rm -f "$tmp"
    exit 1
  fi
  rm -f "$tmp"
fi
