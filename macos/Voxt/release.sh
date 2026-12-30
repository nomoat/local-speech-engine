#!/bin/bash
# Package the signed application. It contains the TinyASR models. The other
# model files are installed separately. With a Developer ID signature, Apple
# notarizes the application and a disk image is made too. That needs an App
# Store Connect key: ASC_PRIVATE_KEY_PATH, ASC_KEY_ID and ASC_ISSUER_ID.
set -euo pipefail
cd "$(dirname "$0")/../.."
repo=nomoat/local-speech-engine
app="$PWD/build.voxt/Voxt Local.app"
[[ -e "$app" ]] || { echo 'Run macos/Voxt/build.sh first.' >&2; exit 1; }
codesign --verify --deep --strict "$app"
resources="$app/Contents/Resources/SecondPass"
[[ -x "$resources/install-models.sh" ]] || { echo 'Build the current application before packaging.' >&2; exit 1; }
cmp "$resources/manifest.json" manifest.json
forbidden=$(find "$app" -type f ! -path "$app/Contents/Resources/Models/tinyasr/*" \( -name '*.static' -o -name '*.weight' -o -name '*.safetensors' \
    -o -name '*.onnx' -o -name '*.tzf' -o -name 'vocab.bin' -o -name 'parameters.bin' -o -name 'tokenizer.json' \) -print -quit)
[[ -z "$forbidden" ]] || { echo "Unexpected model data in $forbidden" >&2; exit 1; }
version=$(plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist")
build=$(plutil -extract CFBundleVersion raw "$app/Contents/Info.plist")
tag="voxt-v$version"
out="$PWD/build.voxt/release"
mkdir -p "$out"
zip="$out/Voxt-Local-$version-$build.zip"
dmg="$out/Voxt-Local.dmg"
identity=$(codesign -dvv "$app" 2>&1 | sed -n 's/^Authority=//p' | head -1)
notarize() {
    local answer
    answer=$(xcrun notarytool submit "$1" --key "$ASC_PRIVATE_KEY_PATH" --key-id "$ASC_KEY_ID" \
        --issuer "$ASC_ISSUER_ID" --wait --output-format json)
    printf '%s\n' "$answer"
    [[ $(plutil -extract status raw -o - - <<< "$answer") == Accepted ]] ||
        { echo "Apple did not accept $(basename "$1")." >&2; exit 1; }
}
if [[ "$identity" == "Developer ID Application:"* ]]; then
    ditto -c -k --keepParent "$app" "$zip"
    notarize "$zip"
    xcrun stapler staple "$app"
    image=$(mktemp -d "$PWD/build.voxt/image.XXXXXXXX")
    trap 'rm -rf "$image"' EXIT
    ditto "$app" "$image/Voxt Local.app"
    ln -s /Applications "$image/Applications"
    hdiutil create -quiet -ov -volname 'Voxt Local' -srcfolder "$image" -format ULFO "$dmg"
    codesign --force --sign "$identity" --timestamp "$dmg"
    notarize "$dmg"
    xcrun stapler staple "$dmg"
    spctl --assess --type execute "$app"
    spctl --assess --type open --context context:primary-signature "$dmg"
fi
ditto -c -k --keepParent "$app" "$zip"
(cd "$out" && shasum -a 256 "$(basename "$zip")" > "$(basename "$zip").sha256")
cp macos/Voxt/install-release.sh "$out/install-voxt.sh"
printf 'Packed %s (%s) for %s in %s\n' "$version" "$build" "$tag" "$out"
[[ "${1:-}" == --publish ]] || exit 0

[[ "$identity" == "Developer ID Application:"* ]] || { echo 'A public release needs a Developer ID signature.' >&2; exit 1; }
commit=$(git rev-parse HEAD)
[[ -z $(git status --porcelain) ]] || { echo 'Commit the source changes first.' >&2; exit 1; }
[[ "$(gh api "repos/$repo/commits/main" --jq .sha)" == "$commit" ]] ||
    { echo 'Push this commit to main first.' >&2; exit 1; }
gh release create "$tag" --repo "$repo" --target "$commit" --title "Voxt Local $version ($build)" \
    --notes "On-device dictation in Chinese and English for Apple silicon and macOS 14 or later.

Download **Voxt-Local.dmg**, drag the app to Applications and open it. The app contains the TinyASR models and works without a network connection. Click 中 / EN during a dictation to change the language.

The Doubao model for Mandarin is a separate download: Settings → General → Speech Model → Copy Command.

See the [Mac guide](https://github.com/$repo/tree/$tag/macos/Voxt) for permissions and updates." \
    "$dmg" "$zip" "$zip.sha256" "$out/install-voxt.sh"
