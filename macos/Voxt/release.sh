#!/bin/bash
# Package the signed application. Model files are installed separately.
set -euo pipefail
cd "$(dirname "$0")/../.."
repo=nomoat/local-speech-engine
app="$PWD/build.voxt/Voxt Local.app"
[[ -e "$app" ]] || { echo 'Run macos/Voxt/build.sh first.' >&2; exit 1; }
codesign --verify --deep --strict "$app"
resources="$app/Contents/Resources/SecondPass"
[[ -x "$resources/install-models.sh" ]] || { echo 'Build the current application before packaging.' >&2; exit 1; }
cmp "$resources/manifest.json" manifest.json
forbidden=$(find "$app" -type f \( -name '*.static' -o -name '*.weight' -o -name '*.safetensors' \
    -o -name '*.onnx' -o -name 'vocab.bin' -o -name 'parameters.bin' -o -name 'tokenizer.json' \) -print -quit)
[[ -z "$forbidden" ]] || { echo "Unexpected model data in $forbidden" >&2; exit 1; }
version=$(plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist")
build=$(plutil -extract CFBundleVersion raw "$app/Contents/Info.plist")
tag="voxt-v$version"
out="$PWD/build.voxt/release"
mkdir -p "$out"
zip="$out/Voxt-Local-$version-$build.zip"
ditto -c -k --keepParent "$app" "$zip"
(cd "$out" && shasum -a 256 "$(basename "$zip")" > "$(basename "$zip").sha256")
cp macos/Voxt/install-release.sh "$out/install-voxt.sh"
printf 'Packed %s (%s) for %s in %s\n' "$version" "$build" "$tag" "$out"
[[ "${1:-}" == --publish ]] || exit 0

commit=$(git rev-parse HEAD)
[[ -z $(git status --porcelain) ]] || { echo 'Commit the source changes first.' >&2; exit 1; }
[[ "$(gh api "repos/$repo/commits/main" --jq .sha)" == "$commit" ]] ||
    { echo 'Push this commit to main first.' >&2; exit 1; }
gh release create "$tag" --repo "$repo" --target "$commit" --title "Voxt Local $version ($build)" \
    --notes "On-device Mandarin dictation for Apple silicon and macOS 26 or later.

Install the Hugging Face CLI. The installer downloads the [model files](https://huggingface.co/sonicgg/local-speech-engine) without a Hugging Face account, verifies them and stores them outside the app.

    gh release download $tag --repo $repo --pattern install-voxt.sh --output install-voxt.sh
    bash install-voxt.sh $tag

See the [Mac guide](https://github.com/$repo/tree/$tag/macos/Voxt) for permissions, signing and updates." \
    "$zip" "$zip.sha256" "$out/install-voxt.sh"
