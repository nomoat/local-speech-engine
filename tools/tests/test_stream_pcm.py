"""Test the human-readable streaming demo and its binary pipe protocol."""
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stream_pcm as stream


ROOT = stream.ENGINE.parents[1]


class StreamTests(unittest.TestCase):
    def test_second_pass_reuses_audio_and_finishes_once(self):
        pcm = bytes(range(256)) * 3
        proc = SimpleNamespace(stdin=io.BytesIO(),
                               stdout=io.BytesIO((stream.LENGTH.pack(1) + b"a") * 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.pcm"
            path.write_bytes(pcm)
            with patch.object(stream, "transcribe_again", return_value="b") as second:
                result = list(stream.replay(proc, path, second_pass=True, hotwords=["\u674e\u6c90\u7136"]))
        second.assert_called_once_with(pcm, ["\u674e\u6c90\u7136"])
        self.assertEqual(result, [
            {"audio_ms": 20, "pass": "stream", "final": False, "text": "a"},
            {"audio_ms": 24, "pass": "nonstream", "final": True, "text": "b"},
        ])

    def test_short_last_block_and_delayed_text(self):
        def packet(payload):
            return stream.LENGTH.pack(len(payload)) + payload

        replies = packet("\u4eca".encode()) * 2 + packet("\u4eca\u5929".encode())
        proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(replies))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.pcm"
            path.write_bytes(bytes(672))
            updates = list(stream.replay(proc, path))
        self.assertEqual(proc.stdin.getvalue(), packet(bytes(640)) + packet(bytes(32)) + packet(b""))
        self.assertEqual(updates, [
            {"audio_ms": 20, "final": False, "text": "\u4eca"},
            {"audio_ms": 21, "final": True, "text": "\u4eca\u5929"},
        ])

    def test_invalid_audio_and_truncated_replies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.pcm"
            for payload in (b"", b"x", b"RIFF1234WAVE", bytes(48_000 * 32 + 2)):
                path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    list(stream.replay(None, path))
        for reply in (b"", b"\x01", stream.LENGTH.pack(5) + b"x", stream.LENGTH.pack(2**32 - 1)):
            with self.assertRaises(ValueError):
                stream.exchange(SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(reply)), b"")

    @unittest.skipUnless(sys.platform == "darwin" and platform.machine() == "arm64" and
                         (ROOT / "assets/model/cpu/0_0_0_0_0.static").is_file(),
                         "requires the local Apple Silicon engine and CPU shards")
    def test_three_recordings_in_one_process(self):
        clips = sorted((ROOT / "assets/samples").glob("public_*.pcm"))
        self.assertEqual(len(clips), 3)
        result = subprocess.run([sys.executable, stream.__file__, *clips], text=True,
                                capture_output=True, check=True, timeout=60)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        for i, path in enumerate(clips, 1):
            events = [row for row in rows if row["clip"] == i]
            self.assertGreater(len(events), 2)
            self.assertLess(events[0]["audio_ms"], path.stat().st_size / 64)
            self.assertFalse(any(e["final"] for e in events[:-1]))
            self.assertTrue(events[-1]["final"])
            self.assertEqual(events[-1]["audio_ms"], path.stat().st_size / 32)
            expected = json.loads(path.with_suffix(".expected.json").read_text("utf-8")).strip()
            self.assertEqual(events[-1]["text"], expected)


if __name__ == "__main__":
    unittest.main()
