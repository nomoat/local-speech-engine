# Recognition on Cloud Run

One private service with 2 virtual processors and 4 GiB runs both recognizers for one client at a time. The voice detector and the pause rules stay on the Mac. No instance runs when nobody is connected. This is an experiment. Its speed on two processors has not been measured.

## Deploy

`deploy.sh` needs `gcloud` with a login that may create the service. It builds the committed files with Cloud Build. The model files come from the public revision in `manifest.json` and are checked.

~~~sh
linux/cloud-run/deploy.sh my-project us-central1 my-asr me@example.com
~~~

It creates a service, an image repository and a service account without roles, all with the name `my-asr`. It stops if one of them exists and is not its own. Only the given account gets the Invoker role, and only on this service.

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

## Behavior

- Cloud Run checks a Google identity token before a request reaches the container. The server itself has no login. Never allow unauthenticated calls.
- An instance listens only after both models are loaded. `GET /ready` is its startup probe. If a model cannot load, the instance ends and the deployment fails.
- Cloud Run guarantees AVX2, not AVX-512. The container has a build for each and picks one when it starts. The first line of its log names it.
- The streaming recognizer has one thread. The second pass has two at a lower priority.
- A connection lasts at most 60 minutes. The client then connects again and repeats the audio that has no final text yet.
- The server writes no audio, text or token to disk or to its log. Cloud Run logs the time, address and status of each request.

## Cost

Cloud Run bills the time to start an instance and the time a client is connected, also in silence. At the prices of December 2026 in us-central1 that is 2 × $0.000024 + 4 × $0.0000025 per second, or about $0.21 per hour, before the free monthly amount. Without a client only the image storage costs money, about $0.10 per GiB and month.

`linux/cloud-run/remove.sh` deletes the service, its images and its service account.
