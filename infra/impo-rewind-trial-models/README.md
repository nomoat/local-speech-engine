# Private data for the Impo on-device speech trial

This Worker lets one person download the data for the local test in an internal Impo build. It is separate from the VoiceIME service: its own name, code, secret and bucket. It reads the five existing shards from `voiceime-models` and changes nothing there.

**Access limits.** Use the files only with permission. Keep model files, vocabulary, calibration and download codes out of public repositories and application bundles. The download code is a bearer credential. Anyone with the code can download the files until it is revoked.

Set `TRIAL_MODEL_ORIGIN` to the HTTPS origin of your deployment before building the SDK or running the operator's verification script. Run `tools/bootstrap_assets.sh` first to obtain the local data.

| File | Bytes | Bucket |
|---|---:|---|
| `v1/parameters.bin` | 1,608 | `impo-rewind-trial-data` |
| `v1/vocab.bin` | 520,327 | `impo-rewind-trial-data` |
| `v1/vad.safetensors` | 1,144,924 | `impo-rewind-trial-data` |
| `v1.0.0/cpu/0_0_0_0_[0-4].static` | 67,108,864 each | `voiceime-models` |

`files.json` is the only list of names, sizes and SHA-256 values. The SDK build turns it into constants. `parameters.bin` holds 402 little-endian floats in the order of `asr::Parameters`: feature means, inverse deviations and activation scales. `vad.safetensors` is an unchanged copy of `vad/weights/model.safetensors`.

## Checks without a network

```sh
node --test infra/impo-rewind-trial-models/worker.test.mjs
python3 infra/impo-rewind-trial-models/test_prepare.py
```

## Prepare and deploy

Only the operator runs these commands, from the repository root. Create the private bucket once, with its public URL and custom domains off.

```sh
umask 077
data=$(mktemp -d)
python3 infra/impo-rewind-trial-models/prepare.py "$data"
wrangler r2 bucket create impo-rewind-trial-data
wrangler r2 bucket dev-url get impo-rewind-trial-data
python3 infra/impo-rewind-trial-models/publish.py "$data"
wrangler deploy --config infra/impo-rewind-trial-models/wrangler.toml
python3 infra/impo-rewind-trial-models/authorize.py
python3 infra/impo-rewind-trial-models/verify.py
rm -rf "$data"
```

A Worker without the secret refuses every request. `authorize.py` creates 32 random bytes in `~/.config/impo-rewind-trial-models/download-code` with mode 0600, or keeps the file that is there, and sends only the SHA-256 to Cloudflare. The person copies that file to their phone themselves.

## Revoke

After the phone reports that the model is ready, delete the secret. The installed data keeps working offline.

```sh
wrangler secret delete ACCESS_SHA256 --config infra/impo-rewind-trial-models/wrangler.toml
```

Paths are immutable. New data needs new paths, a new `version` in `files.json`, a new Worker table and a new SDK.
