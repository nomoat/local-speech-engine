#!/bin/bash
# Build the unsigned lab app. Sign and install it separately. No network access.
#
# usage: build.sh <output directory outside any repository> <bundle id>
#                 <SHA-256 of input.pcm> <SHA-256 of encoder.supplement> [iphoneos|iphonesimulator]
#                 [segments|state]
#
# segments is the verified candidate with 25 predictions for each group. state
# makes one, and needs a supplement from State/pack_state.py with 800 rows.
set -euo pipefail
if [ "$#" -lt 4 ] || [ "$#" -gt 6 ]; then
    echo "usage: $0 <output directory> <bundle id> <audio SHA-256> <supplement SHA-256> [iphoneos|iphonesimulator] [segments|state]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
bundle=$2 audio=$3 supplement=$4 platform=${5:-iphoneos} encoder=${6:-segments}
case "$platform" in
    iphoneos) target=arm64-apple-ios18.0 ;;
    iphonesimulator) target=arm64-apple-ios18.0-simulator ;;
    *) echo "unknown platform: $platform" >&2; exit 2 ;;
esac
case "$encoder" in
    segments) name=CoreMLLab display="ANE Speech" ;;
    state) name=CoreMLStateLab display="ANE Single" ;;
    *) echo "unknown encoder: $encoder" >&2; exit 2 ;;
esac
if ! [[ "$bundle" =~ ^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$ ]]; then echo "invalid bundle id" >&2; exit 2; fi
for digest in "$audio" "$supplement"; do
    if ! [[ "$digest" =~ ^[0-9a-f]{64}$ ]]; then echo "a SHA-256 needs 64 lowercase hexadecimal digits" >&2; exit 2; fi
done
mkdir -p "$1"
out=$(cd "$1" && pwd)
if git -C "$out" rev-parse --git-dir >/dev/null 2>&1; then echo "Choose a folder outside any repository" >&2; exit 2; fi
app="$out/$name-$platform.app"
if [ -e "$app" ] || [ -L "$app" ]; then echo "$app already exists" >&2; exit 2; fi
commit=$(git -C "$root" rev-parse HEAD)
if [ -n "$(git -C "$root" status --porcelain)" ]; then commit="$commit-modified"; fi

tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/app"
flags=(-std=c++20 -O2 -fobjc-arc -Wall -Wextra -DASR_SEGMENT_EXPERIMENT
    -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU
    -I"$root/solution/src" -I"$root/apple/LocalSpeechTrial" -I"$here/..")
sources=("$here/LabRun.mm")
if [ "$encoder" = state ]; then
    # Every file needs the macro, because it changes the engine's types.
    flags+=(-DASR_STATE_EXPERIMENT -I"$here/../State")
    sources+=("$here"/../State/{CoreMLState,StateEngine}.mm)
    "$here/../compile.sh" "$platform" "$tmp/objects" -DASR_STATE_EXPERIMENT
else
    "$here/../compile.sh" "$platform" "$tmp/objects"
fi
for source in "${sources[@]}"; do
    xcrun --sdk "$platform" clang++ -target "$target" "${flags[@]}" -c "$source" -o "$tmp/objects/$(basename "$source" .mm).o"
done
xcrun --sdk "$platform" swiftc -swift-version 5 -O -parse-as-library -module-name CoreMLLab -target "$target" \
    -import-objc-header "$here/LabRun.h" "$here/LabApp.swift" "$tmp"/objects/*.o -lc++ \
    -framework Accelerate -framework CoreML -framework CoreVideo -framework Foundation -framework SwiftUI -framework UIKit \
    -o "$tmp/app/CoreMLLab"
python3 "$here/icon.py" "$tmp/app"
python3 - "$tmp/app/Info.plist" "$bundle" "$audio" "$supplement" "$commit" "$platform" "$name" "$display" <<'PY'
import plistlib
import sys

path, bundle, audio, supplement, commit, platform, name, display = sys.argv[1:]
with open(path, "xb") as file:
    plistlib.dump({
        "CFBundleIdentifier": bundle,
        "CFBundleName": name,
        "CFBundleDisplayName": display,
        "CFBundleExecutable": "CoreMLLab",
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleDevelopmentRegion": "en",
        "CFBundleShortVersionString": "0.2",
        "CFBundleVersion": "2",
        "CFBundleSupportedPlatforms": ["iPhoneOS" if platform == "iphoneos" else "iPhoneSimulator"],
        "MinimumOSVersion": "18.0",
        "LSRequiresIPhoneOS": True,
        "CFBundleIcons": {"CFBundlePrimaryIcon": {"CFBundleIconFiles": ["AppIcon60x60"]}},
        "UIDeviceFamily": [1],
        "UIRequiredDeviceCapabilities": ["arm64"],
        "UILaunchScreen": {},
        "UIApplicationSceneManifest": {"UIApplicationSupportsMultipleScenes": False},
        "UISupportedInterfaceOrientations": ["UIInterfaceOrientationPortrait"],
        "LabAudioSHA256": audio,
        "LabSupplementSHA256": supplement,
        "LabCommit": commit,
    }, file)
PY
mv "$tmp/app" "$app"
echo "Built $app, unsigned"
