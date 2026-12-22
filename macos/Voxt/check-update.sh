#!/bin/bash
# Read-only identity comparison. No TCC database access or permission prompts.
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: check-update.sh PREVIOUS.app CANDIDATE.app' >&2; exit 2; }
previous=$1
candidate=$2
for bundle in "$previous" "$candidate"; do
    [[ $(plutil -extract CFBundleIdentifier raw "$bundle/Contents/Info.plist") == com.nomoat.VoxtLocal ]]
    codesign --verify --deep --strict "$bundle"
done
requirement=$(codesign -dr- "$previous" 2>&1 | sed -En 's/^#? ?designated => //p')
[[ -n "$requirement" ]] || { echo 'Previous code identity unavailable.' >&2; exit 1; }
if ! codesign --verify --strict -R="$requirement" "$candidate" 2>/dev/null; then
    echo 'Voxt Local update changes the code identity used by macOS privacy permissions.' >&2
    exit 1
fi
echo 'The update satisfies the previous signing requirement.'
