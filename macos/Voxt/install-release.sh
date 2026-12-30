#!/bin/bash
# Install Voxt Local and the separate model files with the GitHub CLI.
# The model files are public. No administrator password is required.
#   gh release download --repo nomoat/local-speech-engine --pattern install-voxt.sh --output - | bash
# A release tag as the first argument selects that version.
set -euo pipefail
repo=nomoat/local-speech-engine
identifier=com.nomoat.VoxtLocal
destination="$HOME/Applications/Voxt Local.app"
# The recognizer runs only during a dictation. Wait for the dictation to end,
# then stop the old version. Never stop it while it holds unsaved speech.
quit_idle() {
    local waited=0 pid
    while pgrep -x asr-live > /dev/null || pgrep -x asr-tiny > /dev/null || pgrep -x asr-engine > /dev/null; do
        if (( waited++ >= 120 )); then
            echo 'A dictation is in progress. Finish it, then run this command again.' >&2
            exit 1
        fi
        sleep 1
    done
    for pid in $(pgrep -x "Voxt Local"); do kill "$pid"; done
    for _ in $(seq 50); do
        pgrep -x "Voxt Local" > /dev/null || return 0
        sleep 0.1
    done
    echo 'Voxt Local did not quit. Quit it from its menu, then run this command again.' >&2
    exit 1
}
[[ $(uname -m) == arm64 ]] || { echo 'Voxt Local needs a Mac with Apple silicon.' >&2; exit 1; }
command -v gh > /dev/null || { echo 'Install the GitHub CLI, then run: gh auth login' >&2; exit 1; }
tag=${1:-$(gh release list --repo "$repo" --limit 100 --json tagName,isDraft,isPrerelease \
    --jq '[.[] | select(.isDraft == false and .isPrerelease == false) | .tagName | select(startswith("voxt-v"))][0] // empty')}
[[ -n "$tag" ]] || { echo "No Voxt Local release in $repo." >&2; exit 1; }
mkdir -p "$HOME/Applications"
work=$(mktemp -d "$HOME/Applications/.voxt-install.XXXXXXXX")
cleanup() {
    if [[ -d "$work/previous.app" && ! -e "$destination" ]]; then
        mv "$work/previous.app" "$destination" || return 1
    fi
    rm -rf "$work"
}
trap cleanup EXIT
gh release download "$tag" --repo "$repo" --dir "$work" \
    --pattern 'Voxt-Local-*.zip' --pattern 'Voxt-Local-*.zip.sha256'
(cd "$work" && shasum -a 256 -c Voxt-Local-*.zip.sha256)
ditto -x -k "$work"/Voxt-Local-*.zip "$work"
app="$work/Voxt Local.app"
[[ $(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist") == "$identifier" ]]
codesign --verify --deep --strict "$app"
# Install verified data before quitting or replacing an existing application.
"$app/Contents/Resources/SecondPass/install-models.sh"
if [[ -e "$destination" || -L "$destination" ]]; then
    if [[ -L "$destination" || $(plutil -extract CFBundleIdentifier raw "$destination/Contents/Info.plist") != "$identifier" ]]; then
        echo 'A different app or link is already at the destination. Leaving it untouched.' >&2
        exit 1
    fi
    requirement=$(codesign -dr- "$destination" 2>&1 | sed -En 's/^#? ?designated => //p')
    if [[ -z "$requirement" ]] || ! codesign --verify --strict -R="$requirement" "$app" 2> /dev/null; then
        echo 'This release has another signing identity. Confirm its access in System Settings.' >&2
    fi
    quit_idle
    mv "$destination" "$work/previous.app"
fi
mv "$app" "$destination"
open -g "$destination" --args --setup
printf 'Installed Voxt Local %s (%s) at %s\n' \
    "$(plutil -extract CFBundleShortVersionString raw "$destination/Contents/Info.plist")" \
    "$(plutil -extract CFBundleVersion raw "$destination/Contents/Info.plist")" "$destination"
