# Model capabilities

The streaming engine reads 16 kHz mono signed little-endian PCM16 in 20 ms packets. Each response carries the full preview for the current utterance. The [file command](../solution/) accepts 0.1 to 60 seconds.

Install the entity models with `tools/bootstrap_assets.sh --context`. Pipe UTF-8 text to `python3 tools/context_ner.py` for names, places, organizations and specialist terms. Use `--model general` for the general recognizer.

See the [setup guide](../assets/model/) for each model format.
