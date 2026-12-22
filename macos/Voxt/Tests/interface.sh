#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
v="$PWD/macos/Voxt"
out="$PWD/build.voxt"
mkdir -p "$out/snapshots"
stage=$(mktemp -d "$out/uitest.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
testapp="$stage/VoxtTests.app/Contents"
mkdir -p "$testapp/MacOS" "$testapp/Resources"
cp "$out/Voxt Local.app/Contents/Resources/"{Assets.car,AppIcon.icns,voxt.png} "$testapp/Resources/"
cp "$out/Voxt Local.app/Contents/Info.plist" "$testapp/"
plutil -replace CFBundleIdentifier -string com.nomoat.VoxtLocal.InterfaceTests "$testapp/Info.plist"
plutil -replace CFBundleExecutable -string VoxtTests "$testapp/Info.plist"
xcrun swiftc "$v/Tests/TextFieldFixture.swift" "$out/offline.o" -o "$stage/TextFieldFixture"
xcrun swiftc -swift-version 5 -parse-as-library -DVOXT_UI_TESTS \
    "$v"/Voxt/*/*.swift "$v/Tests/InterfaceTests.swift" "$out/offline.o" -o "$testapp/MacOS/VoxtTests"
"$testapp/MacOS/VoxtTests" "$out/snapshots" "$stage/TextFieldFixture"
