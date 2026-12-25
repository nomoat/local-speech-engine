#!/bin/bash
# Build the unsigned iPhone test app from a library that was built and checked
# before, or the Mac tool that runs the same session and runs without a screen.
# Signs and installs nothing. No network access.
#
# usage: build.sh <output folder outside any repository> <bundle id>
#                 <output folder of "../build.sh ... library"> <SHA-256 of libLocalSpeechTrial.a for the platform>
#                 <folder with Impo's LocalSpeech*.swift> <SHA-256 of input.pcm> <SHA-256 of encoder.supplement>
#                 [iphoneos|iphonesimulator]
#        build.sh <new or empty output folder outside any repository> mac
#                 <folder with Impo's LocalSpeech*.swift> <SHA-256 of input.pcm> <SHA-256 of encoder.supplement>
set -euo pipefail
usage() { sed -n '6,11p' "$0" | cut -c3- >&2; exit 2; }
fail() { echo "$1" >&2; exit 2; }
# The versions that were tested together. Change them only after a new test.
version=0.2 build=2
library_revision=e65797346abd27d8b145829ce33e595d3788ed0c
impo_names=(Engine Pipeline Segmenter)
impo_digests=(b67654da59852bed5a5c2cd9702bad03104cb4afdf311980d7d10b1abe0759f9
    c29830bc225b429d45498a69ac6b8d7290593ee6acacabb7ecb9b160acfc7e40
    d5ba6202ccf8b07ac3422e0a45a0032cd61abb602c7d8d4f3f018cf8dd67a0b2)

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
# Before the output folder is made, so that a refusal leaves nothing in a repository.
outside() {
    local at=$1
    while [ ! -d "$at" ]; do at=$(dirname "$at"); done
    if git -C "$at" rev-parse --git-dir >/dev/null 2>&1; then fail "Choose a folder outside any repository"; fi
}
# Copies Impo's three files to $tmp/impo, and accepts only the tested versions.
impo_sources() {
    local i name
    mkdir "$tmp/impo"
    for i in 0 1 2; do
        name=LocalSpeech${impo_names[$i]}.swift
        cp "$impo/$name" "$tmp/impo/"
        [ "$(digest "$tmp/impo/$name")" = "${impo_digests[$i]}" ] || fail "$name is not the version that was tested"
        sources+=("$tmp/impo/$name")
    done
}
revision() {
    commit=$(git -C "$root" rev-parse HEAD)
    if [ -n "$(git -C "$root" status --porcelain)" ]; then commit="$commit-modified"; fi
}

if [ "${2:-}" = mac ]; then
    [ "$#" -eq 5 ] || usage
    audio=$4 supplement=$5
    for value in "$audio" "$supplement"; do
        [[ "$value" =~ ^[0-9a-f]{64}$ ]] || fail "a SHA-256 needs 64 lowercase hexadecimal digits"
    done
    impo=$(cd "$3" && pwd)
    outside "$1"
    mkdir -p "$1"
    out=$(cd "$1" && pwd)
    if [ -n "$(ls -A "$out")" ]; then fail "$out is not empty"; fi
    # The library is built here, from the sources in this folder. They must be those
    # of the fixed revision. Only this folder, Demo, can differ.
    parts=(solution/src vad/native infra/impo-rewind-trial-models apple/LocalSpeechTrial apple/CoreMLEncoder)
    demo=':(exclude)apple/CoreMLEncoder/EarlyVoice/Demo'
    git -C "$root" diff --quiet "$library_revision" -- "${parts[@]}" "$demo" || fail "the library sources are not those of $library_revision"
    [ -z "$(git -C "$root" status --porcelain -- "${parts[@]}" "$demo")" ] || fail "the library sources have changes or new files"
    tmp=$(mktemp -d "$out/.build.XXXXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    mkdir "$tmp/module"

    # As "../build.sh ... tool": the Mac library with the test functions.
    early="$here/.." encoder="$here/../.." target=arm64-apple-macosx15.0
    extra=(-DASR_STATE_EXPERIMENT -DASR_EARLY_VOICE_EXPERIMENT -DEARLY_VOICE_TEST)
    flags=(-std=c++20 -O3 -fobjc-arc -Wall -Wextra -mcpu=apple-a12 -ffp-contract=fast -fno-math-errno
        -DACCELERATE_NEW_LAPACK -DASR_EXTERNAL_DATA -DVOICEASR_RUNTIME_CPU -DASR_SEGMENT_EXPERIMENT "${extra[@]}"
        -I"$root/solution/src" -I"$root/apple/LocalSpeechTrial" -I"$encoder" -I"$encoder/State" -I"$encoder/Lab" -I"$early")
    "$encoder/compile.sh" macosx "$tmp/macosx" "${extra[@]}"
    for source in "$early"/{Handoff,CacheFolder}.cpp "$early/EarlyVoice.mm" "$encoder"/State/{CoreMLState,StateEngine}.mm "$encoder/Lab/LabRun.mm"; do
        xcrun --sdk macosx clang++ -target "$target" "${flags[@]}" -c "$source" -o "$tmp/macosx/$(basename "${source%.*}").o"
    done
    xcrun libtool -static -o "$tmp/module/libLocalSpeechTrial.a" "$tmp/macosx"/*.o
    cp "$root/apple/LocalSpeechTrial/LocalSpeechTrial.h" "$early"/{LocalSpeechEarly.h,LocalSpeechEarlyTest.h,module.modulemap} "$tmp/module/"
    printf 'module LocalSpeechEarlyTest {\n    header "LocalSpeechEarlyTest.h"\n}\n' >> "$tmp/module/module.modulemap"

    sources=("$here"/{Headless,DemoRun}.swift "$early/EarlyVoiceEngines.swift" "$tmp/Build.swift")
    impo_sources
    revision
    # What the app reads from its Info.plist.
    {
        echo 'enum Build {'
        echo '    static let identity: [String: String] = ['
        for item in "commit=$commit" "version=$version ($build)" "libraryRevision=$library_revision" "libraryBuild=mac-test-from-source" \
            "audioSHA256=$audio" "supplementSHA256=$supplement" "engineSHA256=${impo_digests[0]}" "pipelineSHA256=${impo_digests[1]}" \
            "segmenterSHA256=${impo_digests[2]}"; do
            echo "        \"${item%%=*}\": \"${item#*=}\","
        done
        echo '    ]'
        echo '}'
    } > "$tmp/Build.swift"
    # Without LOCAL_ASR_TRIAL, the engine file of Impo has only the protocols.
    xcrun --sdk macosx swiftc -swift-version 5 -O -parse-as-library -module-name EarlyVoiceDemoTool -target "$target" \
        -module-cache-path "$tmp/modules" -I "$tmp/module" -L "$tmp/module" "${sources[@]}" -o "$tmp/early-voice-demo"
    mv "$tmp/early-voice-demo" "$out/"
    echo "Built $out/early-voice-demo"
    exit 0
fi

[ "$#" -ge 7 ] && [ "$#" -le 8 ] || usage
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
outside "$1"
mkdir -p "$1"
out=$(cd "$1" && pwd)
app="$out/EarlyVoiceDemo-$platform.app"
if [ -e "$app" ] || [ -L "$app" ]; then fail "$app already exists"; fi
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/app" "$tmp/library"

# Copy first, then check and build the copies.
cp "$library"/{libLocalSpeechTrial.a,LocalSpeechTrial.h,LocalSpeechEarly.h,module.modulemap} "$tmp/library/"
[ "$(digest "$tmp/library/libLocalSpeechTrial.a")" = "$library_digest" ] || fail "the library is not the expected one"
for file in apple/LocalSpeechTrial/LocalSpeechTrial.h apple/CoreMLEncoder/EarlyVoice/{LocalSpeechEarly.h,module.modulemap}; do
    git -C "$root" show "$library_revision:$file" | cmp -s - "$tmp/library/$(basename "$file")" || fail "$(basename "$file") is not from $library_revision"
done
xcrun nm -j "$tmp/library/libLocalSpeechTrial.a" > "$tmp/symbols"
if grep -qE 'lstx_test|beforeQueue|beforeClaim|replayWorkers|ForTest' "$tmp/symbols"; then fail "the library has test functions"; fi
sources=("$here"/{DemoApp,DemoRun}.swift "$here/../EarlyVoiceEngines.swift")
impo_sources
revision

# Without LOCAL_ASR_TRIAL, the engine file of Impo has only the protocols.
xcrun --sdk "$platform" swiftc -swift-version 5 -O -parse-as-library -module-name EarlyVoiceDemo -target "$target" \
    -module-cache-path "$tmp/modules" -I "$tmp/library" -L "$tmp/library" "${sources[@]}" -o "$tmp/app/EarlyVoiceDemo"

python3 -B - "$here/../../Lab" "$tmp/app" "$bundle" "$platform" "$version" "$build" "commit=$commit" "version=$version ($build)" \
    "libraryRevision=$library_revision" \
    "librarySHA256=$library_digest" "audioSHA256=$audio" "supplementSHA256=$supplement" "engineSHA256=${impo_digests[0]}" \
    "pipelineSHA256=${impo_digests[1]}" "segmenterSHA256=${impo_digests[2]}" <<'PY'
from pathlib import Path
import plistlib
import sys

lab, app, bundle, platform, version, build, *identity = sys.argv[1:]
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
        "CFBundleShortVersionString": version,
        "CFBundleVersion": build,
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
