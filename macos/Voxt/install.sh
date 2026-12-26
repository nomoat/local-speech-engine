#!/bin/bash
# Install for the current user only. No administrator password or login item.
set -euo pipefail
cd "$(dirname "$0")/../.."
source_app="$PWD/build.voxt/Voxt Local.app"
destination="$HOME/Applications/Voxt Local.app"
identifier=com.nomoat.VoxtLocal
[[ -e "$source_app" ]] || { echo 'Run macos/Voxt/build.sh first.' >&2; exit 1; }
[[ $(plutil -extract CFBundleIdentifier raw "$source_app/Contents/Info.plist") == "$identifier" ]]
codesign --verify --deep --strict "$source_app"
mkdir -p "$HOME/Applications"
if [[ -e "$destination" || -L "$destination" ]]; then
    if [[ -L "$destination" || $(plutil -extract CFBundleIdentifier raw "$destination/Contents/Info.plist") != "$identifier" ]]; then
        echo 'A different app or link is already at the destination. Leaving it untouched.' >&2
        exit 1
    fi
    # Test the actual previous designated requirement, not just the bundle ID.
    # A signing migration is explicit and may require one new consent.
    if ! macos/Voxt/check-update.sh "$destination" "$source_app"; then
        if [[ "${1:-}" != --change-signing-identity ]]; then
            echo 'Update stopped. Use --change-signing-identity only for an intentional migration.' >&2
            exit 1
        fi
        echo 'Migrating signing identity. Confirm access for the new build in System Settings.' >&2
    fi
    if pgrep -x "Voxt Local" > /dev/null; then
        echo 'Quit Voxt Local from its menu before replacing it.' >&2
        exit 1
    fi
fi
work=$(mktemp -d "$HOME/Applications/.voxt-install.XXXXXXXX")
cleanup() {
    if [[ -d "$work/previous.app" && ! -e "$destination" ]]; then
        mv "$work/previous.app" "$destination" || return 1
    fi
    rm -rf "$work"
}
trap cleanup EXIT
ditto "$source_app" "$work/Voxt Local.app"
codesign --verify --deep --strict "$work/Voxt Local.app"
if [[ -d "$destination" ]]; then mv "$destination" "$work/previous.app"; fi
mv "$work/Voxt Local.app" "$destination"
# Use the locally installed optional refinement files.
if [[ -f assets/model/metal/prompt.json ]]; then
    copy="$HOME/Library/Application Support/Voxt Local/SecondPass"
    mkdir -p "$copy"
    cp -n assets/model/metal/*.metal.weight assets/model/metal/prompt.json "$copy/"
fi
open -g "$destination" --args --setup
printf 'Opened %s\n' "$destination"
