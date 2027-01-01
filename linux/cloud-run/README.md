# Recognition on Cloud Run

One private service with 4 GiB runs both recognizers for one client at a time. The voice detector and the pause rules stay on the Mac. No instance runs when nobody is connected, unless you ask for one. This is an experiment. The second pass needs 5 to 13 seconds on two virtual processors, and 1.5 to 5.5 seconds on eight. See [Measurements](#measurements).

## Deploy

`deploy.sh` needs `gcloud` with a login that may create the service. It builds the committed files with Cloud Build. The model files come from the public revision in `manifest.json` and are checked.

~~~sh
linux/cloud-run/deploy.sh my-project us-central1 my-asr me@example.com
~~~

It creates a service, an image repository and a service account without roles, all with the name `my-asr`. It stops if one of them exists and is not its own. Only the given account gets the Invoker role, and only on this service. `ASR_CPU=8` gives it eight virtual processors in place of two. `ASR_MIN=1` keeps one instance running, so there is no cold start.

## A name and keys

A Google login expires. `gate-setup.sh` gives the service a name of its own and long-lived keys instead. It runs on a Google Cloud machine with a `cloudflared` login. The service account of that machine needs the Invoker role on this service. The service itself stays private.

Make a key on the Mac. Only its SHA-256 goes to the machine:

~~~sh
umask 077; mkdir -p ~/.config/my-asr; openssl rand -hex 32 > ~/.config/my-asr/key
echo "me $(tr -d '\n' < ~/.config/my-asr/key | shasum -a 256 | cut -d' ' -f1)" > keys
~~~

~~~sh
linux/cloud-run/gate-setup.sh my-asr my-asr.example.com https://my-asr-xyz.a.run.app 18765 < keys
~~~

Then put the name and the key file into `linux/cloud-run/service.json` on the Mac:

~~~json
{"url": "https://my-asr.example.com", "key": "~/.config/my-asr/key"}
~~~

`~/.config/my-asr/keys` on the machine has one line per person. Remove a line to stop the next connection of that person. One client can be connected at a time.

## Use

The client needs [uv](https://docs.astral.sh/uv/), the voice detector weights and one build:

~~~sh
tools/bootstrap_assets.sh
linux/client/build.sh
~~~

Then give it 16 kHz mono 16-bit audio, or a command that writes it. The command starts when the service is ready:

~~~sh
linux/cloud-run/listen.py -- ffmpeg -loglevel error -re -i recording.m4a -ac 1 -ar 16000 -f s16le -
linux/cloud-run/listen.py --hotword Voxt -- ffmpeg -loglevel error -f avfoundation -i :0 -ac 1 -ar 16000 -f s16le -
~~~

The events are those of [asr-live](../../live/README.md#events). `--timeout` is the time to wait for the second pass, 60 seconds by default. After that the streaming text stays.

## With a GPU

[linux/gpu](../gpu/) runs the second pass on one NVIDIA L4. The streaming recognizer stays on the processor. The encoder and the first decoder step use PyTorch with 16-bit weights. [decoder.cu](../gpu/decoder.cu) then does one token at a time on the original 4-bit weights. `NS_DEVICE=cuda` selects it. Without the GPU the server does not start. It never falls back to the processor.

Build `linux/gpu/Dockerfile` from the files that `deploy.sh --pack` selects. `deploy.sh` itself does not deploy this image. The service needs 1 `nvidia-l4` without zonal redundancy, 4 virtual processors, 16 GiB, instance-based billing and the gen2 environment.

One L4 in December 2026, the same 11 sentences, through an SSH tunnel with a round trip of about 80 ms. Median and range in milliseconds, by the clock of the client:

| From | To | L4 | 8 virtual processors | 16 cores |
| --- | --- | ---: | ---: | ---: |
| Pause found | End of the streaming text | 293 (218–481) | 489 (323–665) | 328 (246–532) |
| Pause found | Answer of the second pass | 217 (137–499) | – | – |
| Pause found | Final text | 293 (218–499) | 3069 (1426–5238) | 768 (378–1284) |

Over four runs, 36 of 38 final texts came within 500 ms. The two others were the sentence of 25 seconds. They waited for the streaming text. The final texts were those of the 16 cores. For 14 clips the tokens were also those of the MLX network. The GPU needs about 30 ms for the encoder, 32 ms for the first decoder step and 4.5 ms per token.

An instance was ready 9 to 23 seconds after its start. Cloud Run needed almost 3 minutes more to import the new 10 GB image the first time. At $0.0001867 per second for the GPU, the instance costs about $1.05 per hour, also while it is idle, or about $760 per month if it always runs. **Delete the service to stop the cost.** When the server ended by itself, Cloud Run started a new instance.

## Behavior

- With a gate, the audio passes through Cloudflare and that machine. Neither stores it.
- Cloud Run checks a Google identity token before a request reaches the container. The server itself has no login. Never allow unauthenticated calls.
- An instance listens only after both models are loaded. `GET /ready` is its startup probe. If a model cannot load, the instance ends and the deployment fails.
- Cloud Run guarantees AVX2, not AVX-512. The container has a build for each and picks one when it starts. The first line of its log names it.
- On two processors the streaming recognizer has one thread and the second pass two, at a lower priority. On eight they have two and six.
- A connection lasts at most 60 minutes. The client then connects again and repeats the audio that has no final text yet.
- The server writes no audio, text or token to disk or to its log. Cloud Run logs the time, address and status of each request.

## Cost

Cloud Run bills the time to start an instance and the time a client is connected, also in silence. At the prices of December 2026 in us-central1 that is $0.000024 per virtual processor and $0.0000025 per GiB each second, before the free monthly amount. That makes about $0.21 per hour with two processors and $0.73 with eight. Without a client only the image storage costs money, about $0.10 per GiB and month. An instance that `ASR_MIN=1` keeps costs $0.0000025 per second for each processor and each GiB while it waits. That makes about $39 per month with two processors and $78 with eight.

`linux/cloud-run/remove.sh` deletes the service, its images and its service account.

## Measurements

The 11 sentences of synthesized Mandarin of the [SSH server](../README.md#measurements), at the speed of speech, through a gate with a round trip of about 110 ms. One run for each size. Two processors had the AVX512-VNNI kernels. Eight had the slower AVX2 kernels, because Cloud Run picked a processor without AVX-512. Values are medians in milliseconds, with the range.

| From | To | 2 virtual processors | 8 virtual processors | 16 cores |
| --- | --- | ---: | ---: | ---: |
| Start of speech | First preview | 863 (710–1091) | 729 (593–1052) | 616 (462–886) |
| Pause found | End of the streaming text | 714 (605–1147) | 562 (377–769) | 353 (299–617) |
| Pause found | Final text | 8021 (5308–12664) | 3142 (1468–5352) | 885 (432–1287) |

All 11 final texts of both sizes were equal to those of the 16 cores. With eight threads for the second pass instead of six, the median was 2827 and the slowest sentence 6081. Five of the sentences ran once more with six threads, with a median of 3577. The time goes into the second pass itself. Sentences that follow each other quickly also wait for the one before.

The AVX2 kernels gave the same final texts as the AVX512-VNNI kernels for four public clips. Their second pass took 1.8 times as long.
