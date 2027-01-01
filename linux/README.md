# Recognition on an x86-64 Linux server

Keep the microphone, the voice detector and the pause rules on the Mac. Run both recognizers on the processor of a Linux server. The second pass can also run on an NVIDIA GPU. This is an experiment. The Mac app does not use it.

| Part | Where | Source |
| --- | --- | --- |
| Voice detector, pause rules, choice of the final text | Mac | [client](client/main.cpp) with [live/driver.h](../live/driver.h), shared with [asr-live](../live/) |
| Streaming recognizer | Server | [solution/src](../solution/src/) with AVX512-VNNI or AVX2 [kernels](kernels.cpp) |
| Second pass | Server | [network.cpp](network.cpp) in place of the MLX network, or [gpu](cloud-run/README.md#with-a-gpu) on an NVIDIA GPU |

The model files are the same. The streaming kernels use the same integers as the arm64 kernels. The second pass uses the same 4-bit weights and keeps activations in 32-bit float, where MLX uses 16-bit.

## Run

[Cloud Run](cloud-run/) runs the same server without a machine of your own. The steps below use SSH.

The server needs x86-64 Linux with AVX512-VNNI, or AVX2 with FMA, GCC 13, the OpenSSL headers, Python 3.12 or later with venv, the `hf` command and a systemd user session. On the server, from a checkout of this repository:

~~~sh
linux/setup.sh
~~~

On the Mac, `start.sh` starts the server over SSH and stays open. The folder is the checkout on the server, relative to the home folder there.

~~~sh
tools/bootstrap_assets.sh
linux/client/build.sh
linux/start.sh my-server local-speech-engine
~~~

In a second terminal, send audio at the speed of speech:

~~~sh
ffmpeg -loglevel error -re -i recording.m4a -ac 1 -ar 16000 -f s16le - |
    linux/client/asr-remote --port 18760 --token-file linux/.token --vad vad/weights/model.safetensors
linux/stop.sh
~~~

`--hotword` and `--timeout` work as in asr-live. The events are those of [asr-live](../live/README.md#events). A `partial` also has its position in the audio, `at`. An `end` and a `final` also have the time spent on the server. In a `final`, `second_ms` is when the answer of the second pass arrived. The final text also waits for the end of the streaming text. A last `network` event reports round trips.

## Behavior

- The server listens on 127.0.0.1 only and serves one client at a time. Reach it through SSH. Every start makes a new token, and the server refuses a client without it.
- The server writes no audio and no text to disk. Its log has durations and token counts.
- The client keeps the audio of each sentence until its final text is printed. After a lost connection it sends that audio again.
- If the second pass fails or takes too long, the streaming text stays. A stuck second pass never blocks the streaming text and is replaced.
- If the server stays out of reach for four timeouts, the last preview becomes the final text. It may lack the last words.
- Unlike `nonstream/serve.py` on the Mac, the second pass on Linux does not deny itself network access.

## Measurements

One run with the AVX512-VNNI kernels on 16 cores of an Intel Xeon 8581C, with 4 threads for streaming and 12 for the second pass, over an SSH tunnel with a round trip of 60 to 70 ms. The input was 11 sentences of synthesized Mandarin at the speed of speech. The local column is asr-live on an M4 Pro that also ran other work. Values are medians in milliseconds, with the range.

| From | To | Server | Local |
| --- | --- | ---: | ---: |
| Start of speech | First preview | 616 (462–886) | 573 (432–790) |
| End of speech | Pause found by the VAD | 1950 (1950–1990) | 1950 (1950–1990) |
| Pause found | Final text | 885 (432–1287) | 495 (285–751) |

Ten of the 11 final texts were equal to the local ones. One differed in a punctuation mark. These values describe a small synthetic sample. [Cloud Run](cloud-run/#measurements) has values for two processors and AVX2. They do not cover microphones, noise, slow networks or several clients.
