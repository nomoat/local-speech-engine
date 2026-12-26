# Voxt Local

Dictate Mandarin into a text field on an Apple silicon Mac running macOS 26 or later. A menu bar app shows the transcript while you speak. Pauses separate sentences and keep the microphone open until you finish.

## Install or update

1. Install the Hugging Face CLI. The installer uses it to download the [model files](https://huggingface.co/sonicgg/local-speech-engine) without a Hugging Face account.
2. Download the installer from [GitHub Releases](https://github.com/nomoat/local-speech-engine/releases). The commands below use the GitHub CLI. Inspect the script before running it.
3. Open **Voxt Local** in your user Applications folder. Allow recording when prompted.

~~~sh
uv tool install huggingface_hub
gh release download --repo nomoat/local-speech-engine --pattern install-voxt.sh --output install-voxt.sh
bash install-voxt.sh
~~~

The installer verifies the archive checksum and code signature. It puts the app in `~/Applications/Voxt Local.app` and downloads the model files separately to Application Support. Streaming needs about 322 MiB. The optional second pass needs another 1.14 GB. Setup reuses matching files. A failed optional download leaves live dictation available. Run the installer again to complete the download.

The installer prepares the new files before asking the active app to quit. If a dictation is still running after two minutes, it stops the update. Finish dictating and run the installer again. A change in signing identity can require fresh permission in System Settings. The release is ad hoc signed and has no Apple notarization. Review [building from source](#build-from-source) if your Mac requires a different signing identity.

## Dictate

In **System Settings → Privacy & Security → Accessibility**, allow **Voxt Local** to listen for a single key and insert text automatically. Without that permission, start and stop recording from the menu bar and paste the transcript with **⌘V**.

| Control | Action |
| --- | --- |
| Tap Fn | Start dictating. Tap again to finish and insert the text. |
| Return or Enter | Finish without sending Return to the target application. |
| Esc | Cancel insertion and try to undo live text in the original field. The transcript stays in History. |

Return and Esc are active only during recording. To use **Right ⌘**, select the shortcut field in **Settings → Shortcut**, then press and release the right Command key. A click or another key while holding Right ⌘ leaves the combination available to the active app. You can also use a modifier combination or hold the shortcut to talk.

Focus a text field and tap the shortcut. Wait for the waveform and timer before speaking. A Bluetooth microphone can take a few seconds to connect. Tap again during connection to cancel. In **General**, choose the built-in microphone to keep using Bluetooth for playback. The choice affects this app only.

The overlay does not take focus. It grows to about twelve lines and then scrolls to keep the latest words visible.

## Where text goes

- When the field supports live insertion, the app checks focus and the caret before each write. If either moves unexpectedly, it stops writing and keeps the full transcript in History.
- Web and Electron editors, terminals and paste-only fields receive the finished text through the local clipboard. This replaces the previous clipboard contents. The app never sends Return to submit the text.
- If an app reports no focused control, Voxt can send a paste to the app where dictation started. If a control is visible but cannot accept text, Voxt copies the result for manual paste. If the app changes or the field is recognized as a password field, automatic insertion stops. Check the target before dictating sensitive text.
- To recover a transcript, open **History**. Click an entry to copy it or open its details to read a longer passage.

## Second pass

In **Settings → Second Pass**, enter preferred names or terms under **Vocabulary**, one per line or separated by commas. Voxt accepts up to **1,024 characters** after removing duplicates and trimming spaces. Each separator between terms counts as one character. Voxt stops before the first term that would exceed the limit. Put important names first. The recognizer uses these spellings as hints when they match the audio.

After a pause of about two seconds, or when you stop, a [second recognizer](../../nonstream/) adds punctuation, formats numbers, and checks spellings. It replaces only the current sentence after confirming that the field still contains the live text. The corrected transcript remains in History if the field changed. The app keeps the live version if the second pass fails, takes longer than six seconds, or returns a very different amount of text. Turn off the second pass to use only the live version.

The [live driver](../../live/) runs once per dictation. It receives audio through a local pipe. The streaming engine reads all audio. If steady background noise hides a voice from the detector, new text can still open a sentence. Two seconds without a text change can close it. The second pass uses the Python and MLX runtime in the app and releases its memory when dictation ends.

## Recovery and privacy

The app saves audio locally in pieces of up to 20 seconds. Draft storage grows by about 110 MiB per hour. After it saves the complete history entry, the app removes the corresponding draft. If the recognizer fails, the app continues saving audio and can replay the draft through the streaming engine. Recovery can omit second-pass corrections.

After audio starts, a gap of about a second triggers a reconnect, up to three attempts. Silence still delivers samples. Audio lost during a hardware disconnect cannot be recovered. Sleep, a locked screen or failed reconnection stops the session. After an unexpected exit, Voxt tries to recover saved audio at the next launch. Choose **Retry Recording Recovery** for an unfinished entry. Recovered text stays in History.

~~~text
~/Library/Application Support/Voxt Local/
    transcription-history.json
    Drafts/<session>/
    Models/
        common/
        cpu/
        vad/
        metal/
~~~

Draft and history files use owner-only permissions and have no separate encryption. Clearing History keeps unfinished drafts. Vocabulary entries stay in app preferences. The app logs device state, recording duration, average and peak levels, timing, sentence triggers, helper exit status, recovery and delivery status. Audio, transcripts, text field contents and spelling hints are excluded from these logs.

The installer needs a network connection for downloads. During dictation the app and its two helpers deny network access at startup. If a process cannot apply the policy, it exits. See [NetworkPolicy.c](Voxt/Support/NetworkPolicy.c) and [serve.py](../../nonstream/serve.py). The implementation depends on the deprecated macOS `sandbox_init` interface. Clipboard managers and destination apps have their own privacy settings.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Fn opens the emoji panel or changes input source | In **System Settings → Keyboard**, select **Do Nothing** for the Globe key. Remove duplicate shortcuts from other apps. |
| The shortcut stays disconnected | Reconnect it in **General**. If the signature changed, remove the old Accessibility entry and add the installed app again. |
| The waveform never appears | Check the selected input device and microphone permission. Try the built-in microphone. |
| Text appears in the overlay only | Wait for the final paste, or focus the target field and press **⌘V**. History also holds the transcript. |
| Model setup stops | Check your connection and confirm the `hf` command is installed. Move aside any file that fails the integrity check and retry. |

## Build from source

Use an Apple silicon Mac with macOS 26 or later, full Xcode, Python 3, and uv. From the project root, prepare the files for local installation and the Python environment for packaging.

~~~sh
tools/bootstrap_assets.sh
nonstream/setup.sh --download
macos/Voxt/build.sh
macos/Voxt/install.sh
~~~

The build creates `build.voxt/Voxt Local.app`. The build script signs the app, both recognizers and the bundled libraries. Set `VOXT_SIGNING_IDENTITY` if multiple development certificates are installed. Use `-` for ad hoc signing. A source install checks the old signature before replacing an app. Change identity deliberately with `macos/Voxt/install.sh --change-signing-identity`.

For a release, update the version and build number, build the app, commit, and push the source. Run `macos/Voxt/release.sh` to create the archive and its SHA-256 file. Add `--publish` to publish the package, checksum and installer to this repository. [The separate test script](test.sh) covers dictation, input, recovery and network restrictions.

The macOS interface includes components from [Voxt](https://github.com/hehehai/VoxtMini) under the [MIT license](LICENSE). The license accompanies the app. Model files have separate access terms.
