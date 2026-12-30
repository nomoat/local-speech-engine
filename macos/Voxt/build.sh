#!/bin/bash
# All dependencies necessary for this build must already be on the Mac.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
PROJECT=$ROOT/macos/Voxt
OUT=$ROOT/build.voxt
APP="$OUT/Voxt Local.app"
mkdir -p "$OUT"
# An ad-hoc signature identifies a particular binary, so every rebuild can
# invalidate Accessibility approval. Use one local development identity for
# both executables. Never auto-select a distribution certificate.
identity=${VOXT_SIGNING_IDENTITY:-}
if [[ -z "$identity" ]]; then
    candidates=$(security find-identity -v -p codesigning | awk '/"Apple Development:/ {print $2}')
    case $(printf '%s\n' "$candidates" | awk 'NF {n++} END {print n+0}') in
        1) identity=$candidates ;;
        0)
            echo 'No Apple Development certificate. Ad-hoc builds may need new permissions after updates.' >&2
            identity=- ;;
        *)
            echo 'Multiple Apple Development certificates. Select one with VOXT_SIGNING_IDENTITY.' >&2
            exit 1 ;;
    esac
fi
# Apple's notary service requires a secure timestamp on every signature.
timestamp=--timestamp=none
[[ "$identity" != "Developer ID Application:"* ]] || timestamp=--timestamp
python3 tools/bootstrap_assets.py --offline --tinyasr ||
    { echo 'Run tools/bootstrap_assets.sh --tinyasr first.' >&2; exit 1; }
stage=$(mktemp -d "$OUT/stage.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
# Keep a stable products path for incremental builds. Remove only our
# unsigned intermediate after copying it into the private signing stage.
xcodebuild -quiet -project "$PROJECT/Voxt.xcodeproj" -scheme Voxt -configuration Release \
    -destination 'platform=macOS,arch=arm64' -derivedDataPath "$OUT/DerivedData" \
    -disableAutomaticPackageResolution \
    CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO build

product="$OUT/DerivedData/Build/Products/Release/Voxt Local.app"
lsregister=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
if [[ -x "$lsregister" ]]; then "$lsregister" -u "$product" >/dev/null 2>&1 || true; fi
bundle="$stage/Voxt Local.app"
ditto "$product" "$bundle"
# Discard local linker symbols and intermediate object paths before signing.
xcrun strip -S -x "$bundle/Contents/MacOS/Voxt Local"
mv "$product" "$stage/unsigned.app"
resources="$bundle/Contents/Resources"
helper="$bundle/Contents/Helpers/asr-live"
mkdir -p "$resources" "$bundle/Contents/Helpers"
cp "$PROJECT/LICENSE" "$resources/Voxt-LICENSE.txt"
# TinyASR is small, so the application contains its models. The installer
# fetches the other model separately into Application Support.
mkdir -p "$resources/Models/tinyasr"
cp assets/model/tinyasr/{zh.tzf,en-ru-uk.tzf,silero_vad.onnx} "$resources/Models/tinyasr/"
xcrun clang -arch arm64 -mmacosx-version-min=14.0 -O2 -c "$PROJECT/Voxt/Support/NetworkPolicy.c" -o "$stage/NetworkPolicy.o"
# One recognizer process: the voice detector and the streaming model run in
# it, and it starts the second pass from the bundle.
xcrun clang++ -arch arm64 -std=c++20 -O3 -ffp-contract=fast -fno-math-errno \
    -Wall -Wextra -mmacosx-version-min=14.0 -DACCELERATE_NEW_LAPACK -DVOXT_LOCAL \
    -Isolution/src -Ivad/native \
    -framework Accelerate -DASR_EXTERNAL_DATA -DASR_DESKTOP_DATA \
    live/main.cpp vad/native/vad.cpp solution/src/{decoder,encoder,features,math,model,packed}.cpp \
    "$stage/NetworkPolicy.o" -o "$helper"
codesign --force --sign "$identity" "$timestamp" --options runtime \
    --identifier com.nomoat.VoxtLocal.asr-live "$helper"
# The second recognizer to choose from: TinyASR, built from the copy in
# third_party. The same network policy runs before its main.
command -v cargo > /dev/null || { echo 'Install Rust to build the TinyASR helper.' >&2; exit 1; }
MACOSX_DEPLOYMENT_TARGET=14.0 CARGO_TARGET_DIR="$OUT/cargo" RUSTFLAGS="--remap-path-prefix=$ROOT=/VoxtLocal" \
    cargo rustc --quiet --release --locked --offline --target aarch64-apple-darwin \
    --manifest-path live/tiny/Cargo.toml -- -C link-arg="$stage/NetworkPolicy.o"
cp "$OUT/cargo/aarch64-apple-darwin/release/asr-tiny" "$bundle/Contents/Helpers/"
cp third_party/tinyasr/LICENSE "$resources/TinyASR-LICENSE.txt"
cp third_party/SileroVAD-LICENSE.txt "$resources/"
codesign --force --sign "$identity" "$timestamp" --options runtime \
    --identifier com.nomoat.VoxtLocal.asr-tiny "$bundle/Contents/Helpers/asr-tiny"
# The second pass: a private Python with MLX. Its weights are not in the bundle.
"$PROJECT/bundle-second-pass.sh" "$resources/SecondPass" "$identity" "$timestamp"
cp "$PROJECT/install-models.sh" "$resources/SecondPass/"
codesign --force --sign "$identity" "$timestamp" --options runtime \
    --entitlements "$PROJECT/Voxt/Voxt.entitlements" "$bundle"
codesign --verify --deep --strict "$bundle"
if [[ "$identity" != "-" ]]; then
    codesign --verify --strict -R='identifier "com.nomoat.VoxtLocal" and anchor apple generic' "$bundle"
    echo 'Verified the Apple-issued signing identity.'
fi
if [[ -e "$APP" ]]; then
    [[ $(plutil -extract CFBundleIdentifier raw "$APP/Contents/Info.plist") == com.nomoat.VoxtLocal ]]
    mv "$APP" "$stage/previous.app"
fi
mv "$bundle" "$APP"
printf 'Built and signed Voxt Local at %s\n' "$APP"
