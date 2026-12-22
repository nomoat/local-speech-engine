#!/bin/bash
# Never install the fixture, start it, or change a privacy setting.
set -euo pipefail
cd "$(dirname "$0")/../../.."
stage=$(mktemp -d "$PWD/build.voxt/signing.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$PWD/build.voxt/Voxt Local.app"
check="$PWD/macos/Voxt/check-update.sh"
"$check" "$app" "$app" >/dev/null
stub="$stage/Voxt Local.app"
mkdir -p "$stub/Contents/MacOS"
cp "$app/Contents/Info.plist" "$stub/Contents/"
cp "$app/Contents/Helpers/asr-engine" "$stub/Contents/MacOS/Voxt Local"
codesign --force --sign - --timestamp=none "$stub" 2>"$stage/sign.log"
codesign --verify --deep --strict "$stub"
if "$check" "$stub" "$app" >"$stage/check.log" 2>&1; then
    echo 'FAIL  update accepted an incompatible previous ad-hoc signature' >&2
    exit 1
fi
grep -q 'changes the code identity' "$stage/check.log"
echo 'PASS  signed update check accepts the same app and blocks incompatible signatures'
