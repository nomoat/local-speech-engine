# Private CPU model delivery for VoiceIME

The Worker serves the five 64 MiB CPU shards under immutable `v1.0.0/` paths. The R2 bucket must have its public development URL and custom domains disabled. Keep request headers out of logs.

The Worker checks the access code before each cache lookup. It accepts HTTPS GET and HEAD requests. An internal cache path excludes the authorization header and returns 404 on direct access. Client responses use `private, no-store`. A Worker without a configured secret refuses reads.

## Operator setup

Use an authorized Cloudflare account. Create the private bucket first and set `VOICE_MODEL_ORIGIN` to your deployed HTTPS origin. Run from the repository root. The publisher reads shard names and SHA-256 values from the [model manifest](../../manifest.json).

~~~sh
tools/bootstrap_assets.sh
wrangler r2 bucket dev-url get voiceime-models
wrangler r2 bucket domain list voiceime-models
python3 infra/voiceime-models/publish.py
wrangler deploy --config infra/voiceime-models/wrangler.toml
python3 infra/voiceime-models/authorize.py
~~~

The authorization script stores a random read-only access code in `~/.config/voiceime-models/download-code` with owner-only read and write permissions. It sends the SHA-256 digest to the Worker through standard input. Running it again keeps the existing code. [verify.py](verify.py) checks access rules and file digests against `VOICE_MODEL_ORIGIN`.

## Manage access

Enter the code in **Speech provider → On device**. Keep it out of URLs, source, application packages, command arguments and logs. To rotate the code, move the old file into protected storage and run the authorization script again. Rotation blocks new downloads with the old code. Existing local copies keep working offline.

Use separate short-lived grants for larger deployments. For new weights, change the version path, engine layout, checksums, client manifest and Worker allowlist together. Keep the previous version available to installed clients. Never replace cached objects at existing versioned paths.
