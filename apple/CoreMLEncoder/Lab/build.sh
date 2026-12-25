#!/bin/bash
# Build the unsigned lab app. Sign and install it separately. No network access.
#
# usage: build.sh <output directory outside any repository> <bundle id>
#                 <SHA-256 of input.pcm> <SHA-256 of encoder.supplement> [iphoneos|iphonesimulator]
set -euo pipefail
if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
    echo "usage: $0 <output directory> <bundle id> <audio SHA-256> <supplement SHA-256> [iphoneos|iphonesimulator]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
bundle=$2 audio=$3 supplement=$4 platform=${5:-iphoneos}
case "$platform" in
    iphoneos) target=arm64-apple-ios18.0 ;;
    iphonesimulator) target=arm64-apple-ios18.0-simulator ;;
    *) echo "unknown platform: $platform" >&2; exit 2 ;;
esac
if ! [[ "$bundle" =~ ^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$ ]]; then echo "invalid bundle id" >&2; exit 2; fi
for digest in "$audio" "$supplement"; do
    if ! [[ "$digest" =~ ^[0-9a-f]{64}$ ]]; then echo "a SHA-256 needs 64 lowercase hexadecimal digits" >&2; exit 2; fi
done
mkdir -p "$1"
out=$(cd "$1" && pwd)
if git -C "$out" rev-parse --git-dir >/dev/null 2>&1; then echo "Choose a folder outside any repository" >&2; exit 2; fi
app="$out/CoreMLLab-$platform.app"
if [ -e "$app" ] || [ -L "$app" ]; then echo "$app already exists" >&2; exit 2; fi
commit=$(git -C "$root" rev-parse HEAD)
if [ -n "$(git -C "$root" status --porcelain)" ]; then commit="$commit-modified"; fi

tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/app"
"$here/../compile.sh" "$platform" "$tmp/objects"
xcrun --sdk "$platform" clang++ -target "$target" -std=c++20 -O2 -fobjc-arc -Wall -Wextra -DASR_SEGMENT_EXPERIMENT \
    -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU \
    -I"$root/solution/src" -I"$root/apple/LocalSpeechTrial" -I"$here/.." -c "$here/LabRun.mm" -o "$tmp/objects/LabRun.o"
xcrun --sdk "$platform" swiftc -swift-version 5 -O -parse-as-library -module-name CoreMLLab -target "$target" \
    -import-objc-header "$here/LabRun.h" "$here/LabApp.swift" "$tmp"/objects/*.o -lc++ \
    -framework Accelerate -framework CoreML -framework CoreVideo -framework Foundation -framework SwiftUI -framework UIKit \
    -o "$tmp/app/CoreMLLab"
python3 "$here/icon.py" "$tmp/app"
python3 - "$tmp/app/Info.plist" "$bundle" "$audio" "$supplement" "$commit" "$platform" <<'PY'
import plistlib
import sys

path, bundle, audio, supplement, commit, platform = sys.argv[1:]
with open(path, "xb") as file:
    plistlib.dump({
        "CFBundleIdentifier": bundle,
        "CFBundleName": "CoreMLLab",
        "CFBundleDisplayName": "ANE Speech",
        "CFBundleExecutable": "CoreMLLab",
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
        "LabAudioSHA256": audio,
        "LabSupplementSHA256": supplement,
        "LabCommit": commit,
    }, file)
PY
mv "$tmp/app" "$app"
echo "Built $app, unsigned"
