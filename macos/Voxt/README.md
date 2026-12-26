# Voxt Local

Offline Mandarin dictation for Apple silicon. Grant microphone access to record and Accessibility access for Fn and automatic text insertion. Tap Fn to start, speak, then tap Fn again to finish. The menu bar also provides access to dictation and history.

Prepare the [model files](../../assets/model/) and build on a Mac with Xcode.

~~~sh
tools/bootstrap_assets.sh
nonstream/setup.sh --download
macos/Voxt/build.sh
~~~

The app displays the live transcript in an overlay and stops live insertion when focus or the caret moves. Open History to recover the complete text.

The optional [second pass](../../nonstream/) adds punctuation and uses spelling hints from Settings. The live transcript remains available if the second pass fails.

The [live driver](../../live/) handles the voice detector and both recognizers.

The interface includes [Voxt](https://github.com/hehehai/VoxtMini) components under the [MIT license](LICENSE).
