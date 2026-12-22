#!/bin/bash
# Run on a dedicated simulator. The installed model is reused on later runs.
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 <VoiceIME/ios directory> <simulator UDID>" >&2
    exit 2
fi
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
app=$(cd "$1" && pwd)
device=$2
derived="$root/build.apple/VoiceIMETests"
test -e "$app/Tests/LocalSpeechIntegrationTests.swift"
"$here/build.sh" "$app/Vendor/VoiceLocalASR"
cd "$app"
xcodegen generate
xcrun simctl bootstatus "$device" -b
options=(-project VoiceIME.xcodeproj -scheme VoiceIMETests -sdk iphonesimulator
         -destination "platform=iOS Simulator,id=$device" -derivedDataPath "$derived"
         -jobs 4 -parallel-testing-enabled NO -maximum-concurrent-test-simulator-destinations 1
         CODE_SIGN_IDENTITY=- CODE_SIGNING_REQUIRED=YES CODE_SIGNING_ALLOWED=YES)
xcodebuild "${options[@]}" build-for-testing
xcrun simctl install "$device" "$derived/Build/Products/Debug-iphonesimulator/VoiceIME.app"

support() {
    local data
    data=$(xcrun simctl get_app_container "$device" com.rebyte.voiceime data) || return 1
    printf '%s/Library/Application Support\n' "$data"
}
folder=$(support)
fixtures="$folder/SpeechFixtures"
mkdir -p "$fixtures"
python3 "$root/apple/prepare_samples.py" "$fixtures"
if [ ! -d "$folder/VoiceModels/v1.0.0" ]; then
    cleanup_code() {
        local current
        current=$(support) || return 0
        rm -f "$current/SpeechFixtures/download-code"
    }
    trap cleanup_code EXIT
    install -m 600 "$HOME/.config/voiceime-models/download-code" "$fixtures/download-code"
fi
xcodebuild "${options[@]}" test-without-building
