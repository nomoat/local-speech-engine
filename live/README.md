# Continuous recognition with asr-live

Read a PCM stream and emit a preview while the speaker talks. At a pause, an optional second recognizer adds punctuation and checks spelling. The [Mac app](../macos/Voxt/) uses the same driver.

## Run

Use an Apple silicon Mac and a C++20 compiler with Accelerate. Run the commands from the project root. Input is raw 16 kHz mono, signed 16-bit little-endian PCM. Omit the file name or use `-` to read standard input.

~~~sh
tools/bootstrap_assets.sh
live/build.sh
live/asr-live --no-second-pass assets/samples/public_01.pcm
live/asr-live --text --no-second-pass < recording.pcm
~~~

To refine each sentence, follow the [second-pass setup](../nonstream/README.md#setup). The driver starts a Python process for the duration of the stream and sends each sentence as the audio arrives.

~~~sh
live/asr-live --hotword "Ada" recording.pcm
ffmpeg -loglevel error -i meeting.m4a -ac 1 -ar 16000 -f s16le - | live/asr-live --text
~~~

| Option | Effect |
| --- | --- |
| `--text` | Print one final line per sentence. The default is a stream of JSON objects. |
| `--no-second-pass` | Use only the voice detector and the streaming engine. |
| `--hotword <word>` | Add a second-pass spelling hint. Repeat for multiple terms, up to 1,024 characters in total including separators. |
| `--second-pass-weights <directory>` | Select a folder containing the Metal shards and prompt tokens. |
| `--second-pass <command>` | Supply a trusted replacement command that implements the [pipe protocol](../nonstream/README.md#pipe-protocol). |
| `--second-pass-timeout <seconds>` | Limit the wait per sentence. The default is ten seconds. |

`ASR_MODEL` selects a folder containing `common/` and `cpu/`. `ASR_ASSETS` selects their parent assets folder. `ASR_VAD_WEIGHTS` selects another copy of the verified VAD weight file.

## Events

Use `sentence` to join events. A fast file reader can receive previews for the next sentence before the previous one has a final result. Times in the audio are in seconds. The latency field `ms` is in milliseconds.

| Event | Meaning |
| --- | --- |
| `ready` | Streaming and VAD are ready. `second_pass` reports whether the helper started. |
| `begin` | A sentence started. `by` identifies `vad` or `text` as the trigger. `start` identifies the earliest sample sent for this sentence. |
| `partial` | Replace the previous preview with the complete current `text`. |
| `end` | The streaming text is complete. The reason is `pause`, `still`, `limit` or `eof`. |
| `final` | Keep this text. `source` identifies `second-pass` or `streaming`. |

With the second pass disabled, a streaming final has no failure reason. Otherwise `unavailable` means the helper could not start, `timeout` means it exceeded the limit, and `failed` means it exited or reported an error. `rejected` means the length fell outside the accepted range. `empty` prevents the second pass from filling a silent segment with new text.

## Sentence boundaries

The voice detector scores frames every 10 ms. At least 24 of 48 scores at or above 0.5 signal speech. At least 193 of 208 scores below 0.5 signal silence. The driver keeps 680 ms of audio before a speech onset. The streaming engine reads every sample. Outside a sentence it restarts after eight seconds without text, retaining the last two seconds. When text arrives before a VAD onset, the driver opens a sentence with up to two seconds of preceding audio. This also preserves short words flushed at the end of input.

A VAD pause ends a sentence when the text has been stable for 0.6 seconds. If VAD misses the speech or the text is still growing at the pause, the driver waits for two seconds without new text. After 30 seconds, 0.6 seconds of stable text is enough to cut speech that VAD missed.

After 30 seconds of speech the driver looks for a 200 ms pause. It cuts at 47 seconds even without a pause, leaving room within the 48-second streaming limit. The second pass splits a longer sentence into pieces of at most 18.5 seconds. A timeout starts at the end of an utterance or when the previous answer arrives, whichever comes later. A failed worker can restart for the next sentence.

A development run on an Apple M5 Pro used three sample clips with three seconds between them. The second pass returned a final result 0.14 to 0.25 seconds after each streaming end. These values describe one recording and hardware setup. They do not predict microphone latency or real-world accuracy.
