# Voxt Local

Offline Mandarin dictation for Apple silicon. Grant microphone access to record and Accessibility access for Fn and automatic text insertion. Tap Fn to start, speak, then tap Fn again to finish. The menu bar also provides access to dictation and history.

Prepare the [model files](../../assets/model/) and build on a Mac with Xcode.

~~~sh
tools/bootstrap_assets.sh
macos/Voxt/build.sh
~~~

The interface includes [Voxt](https://github.com/hehehai/VoxtMini) components under the [MIT license](LICENSE).
