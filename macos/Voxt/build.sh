#!/bin/bash
# All dependencies necessary for this build must already be on the Mac.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
PROJECT=$ROOT/macos/Voxt
OUT=$ROOT/build.voxt
APP="$OUT/Voxt Local.app"
mkdir -p "$OUT"
./tools/bootstrap_assets.sh --offline
xcodebuild -quiet -project "$PROJECT/Voxt.xcodeproj" -scheme Voxt -configuration Release \
    -destination 'platform=macOS,arch=arm64' -derivedDataPath "$OUT/DerivedData" \
    -disableAutomaticPackageResolution CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO build

stage=$(mktemp -d "$OUT/stage.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
bundle="$stage/Voxt Local.app"
ditto "$OUT/DerivedData/Build/Products/Release/Voxt Local.app" "$bundle"
resources="$bundle/Contents/Resources"
helper="$bundle/Contents/Helpers/asr-engine"
mkdir -p "$resources/cpu" "$bundle/Contents/Helpers"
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
xcrun clang -arch arm64 -mmacosx-version-min=26.0 -O2 -c "$PROJECT/Voxt/Support/NetworkPolicy.c" -o "$stage/NetworkPolicy.o"
(
    cd solution
    xcrun clang++ -arch arm64 -std=c++20 -O3 -ffp-contract=fast -fno-math-errno \
        -Wall -Wextra -mmacosx-version-min=26.0 -DACCELERATE_NEW_LAPACK -DVOXT_LOCAL \
        -framework Accelerate -Wl,-sectcreate,__TEXT,__asrvocab,vocab.bin \
        src/*.cpp "$stage/NetworkPolicy.o" -o "$helper"
)
codesign --force --sign - --timestamp=none --options runtime "$helper"
codesign --force --sign - --timestamp=none --options runtime \
    --entitlements "$PROJECT/Voxt/Voxt.entitlements" "$bundle"
codesign --verify --deep --strict "$bundle"
VOXT_CHECK_NETWORK=1 "$bundle/Contents/MacOS/Voxt Local"
VOXT_CHECK_NETWORK=1 "$helper"
"$helper" assets/samples/public_01.pcm | cmp - <(python3 -c 'import json, sys; print(json.load(sys.stdin))' < assets/samples/public_01.expected.json)
if [[ -e "$APP" ]]; then
    [[ $(plutil -extract CFBundleIdentifier raw "$APP/Contents/Info.plist") == com.nomoat.VoxtLocal ]]
    mv "$APP" "$stage/previous.app"
fi
mv "$bundle" "$APP"
printf 'Verified standalone offline app at %s\n' "$APP"
