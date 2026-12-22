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
open -g "$destination" --args --setup
printf 'Opened %s\n' "$destination"
