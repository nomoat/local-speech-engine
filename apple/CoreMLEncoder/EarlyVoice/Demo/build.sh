#!/bin/bash
# Build the unsigned iPhone test app from a library that was built and checked
# before. Signs and installs nothing. No network access.
#
# usage: build.sh <output folder outside any repository> <bundle id>
#                 <output folder of "../build.sh ... library"> <SHA-256 of libLocalSpeechTrial.a for the platform>
#                 <folder with Impo's LocalSpeech*.swift> <SHA-256 of input.pcm> <SHA-256 of encoder.supplement>
#                 [iphoneos|iphonesimulator]
set -euo pipefail
usage() { sed -n '5,8p' "$0" | cut -c3- >&2; exit 2; }
fail() { echo "$1" >&2; exit 2; }
[ "$#" -ge 7 ] && [ "$#" -le 8 ] || usage
# The versions that were tested together. Change them only after a new test.
library_revision=915b8cfed34e4c07048d74139b75432c25d10a20
impo_names=(Engine Pipeline Segmenter)
impo_digests=(b67654da59852bed5a5c2cd9702bad03104cb4afdf311980d7d10b1abe0759f9
    c29830bc225b429d45498a69ac6b8d7290593ee6acacabb7ecb9b160acfc7e40
    d5ba6202ccf8b07ac3422e0a45a0032cd61abb602c7d8d4f3f018cf8dd67a0b2)

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
bundle=$2 library_digest=$4 audio=$6 supplement=$7 platform=${8:-iphoneos}
case "$platform" in
    iphoneos) target=arm64-apple-ios18.0 ;;
    iphonesimulator) target=arm64-apple-ios18.0-simulator ;;
    *) usage ;;
esac
[[ "$bundle" =~ ^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$ ]] || fail "invalid bundle id"
for digest in "$library_digest" "$audio" "$supplement"; do
    [[ "$digest" =~ ^[0-9a-f]{64}$ ]] || fail "a SHA-256 needs 64 lowercase hexadecimal digits"
done
library=$(cd "$3/$platform" && pwd)
impo=$(cd "$5" && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
if git -C "$out" rev-parse --git-dir >/dev/null 2>&1; then fail "Choose a folder outside any repository"; fi
app="$out/EarlyVoiceDemo-$platform.app"
if [ -e "$app" ] || [ -L "$app" ]; then fail "$app already exists"; fi
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/app" "$tmp/library" "$tmp/impo"

# Copy first, then check and build the copies.
digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
cp "$library"/{libLocalSpeechTrial.a,LocalSpeechTrial.h,LocalSpeechEarly.h,module.modulemap} "$tmp/library/"
[ "$(digest "$tmp/library/libLocalSpeechTrial.a")" = "$library_digest" ] || fail "the library is not the expected one"
for file in apple/LocalSpeechTrial/LocalSpeechTrial.h apple/CoreMLEncoder/EarlyVoice/{LocalSpeechEarly.h,module.modulemap}; do
    git -C "$root" show "$library_revision:$file" | cmp -s - "$tmp/library/$(basename "$file")" || fail "$(basename "$file") is not from $library_revision"
done
xcrun nm -j "$tmp/library/libLocalSpeechTrial.a" > "$tmp/symbols"
if grep -qE 'lstx_test|beforeQueue|beforeClaim|replayWorkers|ForTest' "$tmp/symbols"; then fail "the library has test functions"; fi
sources=("$here"/{DemoApp,DemoRun}.swift "$here/../EarlyVoiceEngines.swift")
for i in 0 1 2; do
    name=LocalSpeech${impo_names[$i]}.swift
    cp "$impo/$name" "$tmp/impo/"
    [ "$(digest "$tmp/impo/$name")" = "${impo_digests[$i]}" ] || fail "$name is not the version that was tested"
    sources+=("$tmp/impo/$name")
done
commit=$(git -C "$root" rev-parse HEAD)
if [ -n "$(git -C "$root" status --porcelain)" ]; then commit="$commit-modified"; fi

# Without LOCAL_ASR_TRIAL, the engine file of Impo has only the protocols.
xcrun --sdk "$platform" swiftc -swift-version 5 -O -parse-as-library -module-name EarlyVoiceDemo -target "$target" \
    -module-cache-path "$tmp/modules" -I "$tmp/library" -L "$tmp/library" "${sources[@]}" -o "$tmp/app/EarlyVoiceDemo"

python3 -B - "$here/../../Lab" "$tmp/app" "$bundle" "$platform" "commit=$commit" "libraryRevision=$library_revision" \
    "librarySHA256=$library_digest" "audioSHA256=$audio" "supplementSHA256=$supplement" "engineSHA256=${impo_digests[0]}" \
    "pipelineSHA256=${impo_digests[1]}" "segmenterSHA256=${impo_digests[2]}" <<'PY'
from pathlib import Path
import plistlib
import sys

lab, app, bundle, platform, *identity = sys.argv[1:]
app = Path(app)
sys.path.insert(0, lab)
import icon  # The drawing of the lab app, with other colors and four rising bars.

icon.BACKGROUND, icon.WAVE = (6, 78, 59), (254, 243, 199)
icon.BARS = [(0.26, 0.08), (0.42, 0.15), (0.58, 0.23), (0.74, 0.32)]
for scale in (2, 3):
    (app / f"AppIcon60x60@{scale}x.png").write_bytes(icon.png(60 * scale))
with open(app / "Info.plist", "xb") as file:
    plistlib.dump({
        "CFBundleIdentifier": bundle,
        "CFBundleName": "EarlyVoiceDemo",
        "CFBundleDisplayName": "Local ASR Lab",
        "CFBundleExecutable": "EarlyVoiceDemo",
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleDevelopmentRegion": "en",
        "CFBundleShortVersionString": "0.1",
        "CFBundleVersion": "1",
        "CFBundleSupportedPlatforms": ["iPhoneOS" if platform == "iphoneos" else "iPhoneSimulator"],
        "MinimumOSVersion": "18.0",
        "LSRequiresIPhoneOS": True,
        "CFBundleIcons": {"CFBundlePrimaryIcon": {"CFBundleIconFiles": ["AppIcon60x60"]}},
        "UIDeviceFamily": [1],
        "UIRequiredDeviceCapabilities": ["arm64"],
        "UILaunchScreen": {},
        "UIApplicationSceneManifest": {"UIApplicationSupportsMultipleScenes": False},
        "UISupportedInterfaceOrientations": ["UIInterfaceOrientationPortrait"],
        "EarlyVoiceDemo": dict(item.split("=", 1) for item in identity),
    }, file)
PY
mv "$tmp/app" "$app"
echo "Built $app, unsigned"
