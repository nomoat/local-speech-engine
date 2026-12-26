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
./tools/bootstrap_assets.sh --offline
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
mv "$product" "$stage/unsigned.app"
resources="$bundle/Contents/Resources"
helper="$bundle/Contents/Helpers/asr-live"
mkdir -p "$resources/cpu" "$resources/vad" "$bundle/Contents/Helpers"
cp "$PROJECT/LICENSE" "$resources/Voxt-LICENSE.txt"
# Bundle the same five verified CPU shards as the CLI.
python3 - "$resources" <<'PY'
from pathlib import Path
import hashlib, json, shutil, sys
resources = Path(sys.argv[1])
entries = [f for f in json.loads(Path("manifest.json").read_text())["files"]
           if f.get("hub_path", "").startswith("cpu/")]
assert {f["hub_path"] for f in entries} == {f"cpu/0_0_0_0_{i}.static" for i in range(5)}
for entry in entries:
    out = resources / entry["hub_path"]
    shutil.copyfile(entry["path"], out)
    assert hashlib.sha256(out.read_bytes()).hexdigest() == entry["sha256"], entry["path"]
PY
# The voice detector. The recognizer checks the SHA-256 of this file when it starts.
cp vad/weights/model.safetensors "$resources/vad/"
xcrun clang -arch arm64 -mmacosx-version-min=26.0 -O2 -c "$PROJECT/Voxt/Support/NetworkPolicy.c" -o "$stage/NetworkPolicy.o"
# One recognizer process: the voice detector and the streaming model run in
# it, and it starts the second pass from the bundle.
xcrun clang++ -arch arm64 -std=c++20 -O3 -ffp-contract=fast -fno-math-errno \
    -Wall -Wextra -mmacosx-version-min=26.0 -DACCELERATE_NEW_LAPACK -DVOXT_LOCAL \
    -Isolution/src -Ivad/native \
    -framework Accelerate -Wl,-sectcreate,__TEXT,__asrvocab,solution/vocab.bin \
    live/main.cpp vad/native/vad.cpp solution/src/{decoder,encoder,features,math,model,packed}.cpp \
    "$stage/NetworkPolicy.o" -o "$helper"
codesign --force --sign "$identity" --timestamp=none --options runtime \
    --identifier com.nomoat.VoxtLocal.asr-live "$helper"
# The second pass: a private Python with MLX. Its weights are not in the bundle.
"$PROJECT/bundle-second-pass.sh" "$resources/SecondPass" "$identity"
codesign --force --sign "$identity" --timestamp=none --options runtime \
    --entitlements "$PROJECT/Voxt/Voxt.entitlements" "$bundle"
codesign --verify --deep --strict "$bundle"
if [[ "$identity" != "-" ]]; then
    codesign --verify --strict -R='identifier "com.nomoat.VoxtLocal" and anchor apple generic' "$bundle"
    echo 'Verified Apple-signed development identity.'
fi
VOXT_CHECK_NETWORK=1 "$bundle/Contents/MacOS/Voxt Local"
VOXT_CHECK_NETWORK=1 "$helper"
VOXT_CHECK_NETWORK=1 "$resources/SecondPass/python/bin/voxt-second-pass" -I -B "$resources/SecondPass/nonstream/serve.py"
"$helper" --text --no-second-pass assets/samples/public_01.pcm | cmp - <(python3 -c 'import json, sys; print(json.load(sys.stdin))' < assets/samples/public_01.expected.json)
if [[ -e "$APP" ]]; then
    [[ $(plutil -extract CFBundleIdentifier raw "$APP/Contents/Info.plist") == com.nomoat.VoxtLocal ]]
    mv "$APP" "$stage/previous.app"
fi
mv "$bundle" "$APP"
printf 'Verified standalone offline app at %s\n' "$APP"
