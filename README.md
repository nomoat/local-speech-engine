# Local Speech Engine

Offline Mandarin speech recognition on Apple silicon. Get access to the [model data](https://huggingface.co/sonicgg/local-speech-engine), sign in with the Hugging Face CLI and run these commands from the repository root.

~~~sh
tools/bootstrap_assets.sh
solution/build.sh
./solution/asr-engine assets/samples/public_01.pcm
~~~

Use headerless mono 16 kHz signed 16-bit little-endian PCM. See the [model guide](assets/model/) for file locations.

## Components

- [C++ speech engine](solution/)
- [MLX and ONNX examples](safetensors-demo/)
- [Voxt Local for macOS](macos/Voxt/)
- [Streaming library for iOS](apple/VoiceLocalASR/)
- [Second pass](nonstream/)
- [Voice activity detection](vad/)
- [On-device library with external data](apple/LocalSpeechTrial/)
- [Core ML experiments](apple/CoreMLEncoder/)
- [Continuous speech recognition](live/)
- [Local entity extraction](tools/context_ner.py)
