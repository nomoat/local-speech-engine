"""PCM, output formatting and file validation with no proprietary assets."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from nonstream.recognizer import (MAX_SAMPLES, RATE, InvalidAnnotation, Recognizer,
                                  Segment, join, read_pcm, render)
from nonstream.resources import check_file, verify_weights


class ShortReads(io.BytesIO):
    def read(self, size):
        return super().read(min(size, 1001))


class FileTests(unittest.TestCase):
    def test_invalid_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises(FileNotFoundError):
                verify_weights(path)
            binary = path / "1_0_0_0_0.metal.weight"
            binary.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "size"):
                verify_weights(path)
            with self.assertRaisesRegex(ValueError, "damaged"):
                check_file(binary, {"size": 3, "sha256": "0" * 64})

    def test_rejected_input(self):
        for data in (b"", b"a", b"RIFFxxxxWAVE", b"FORMxxxxAIFF",
                     b"FORMxxxxAIFC", bytes(2 * MAX_SAMPLES + 1)):
            with self.assertRaises(ValueError):
                list(read_pcm(ShortReads(data)))

    def test_no_audio_lost_or_duplicated(self):
        rng = np.random.default_rng(366)
        for length in (1, RATE, MAX_SAMPLES - 1, MAX_SAMPLES, MAX_SAMPLES + 1,
                       4 * MAX_SAMPLES + 53):
            data = rng.integers(-30000, 30000, length, dtype="<i2").tobytes()
            parts = list(read_pcm(ShortReads(data)))
            self.assertEqual(b"".join(s.tobytes() for _, s in parts), data)
            expected = 0
            for i, pcm in parts:
                self.assertEqual(i, expected)
                self.assertLessEqual(len(pcm), MAX_SAMPLES)
                self.assertGreater(len(pcm), 0)
                expected += len(pcm)

    def test_quiet_boundary_in_pause(self):
        data = np.tile(np.array([2500, -2500], dtype="<i2"), 11 * RATE)
        data[15 * RATE:16 * RATE] = 0
        pieces = list(read_pcm(io.BytesIO(data.tobytes())))
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(pieces[1][0] / RATE, 15.5, delta=.02)

    def test_render(self):
        raw = '\u3008\u5443|A\u3009\u4e0a\u5348{"asr":"\u5341\u70b9\u534a","itn":"10:30"}\uff0c{"itn":"50%","asr":"\u767e\u5206\u4e4b\u4e94\u5341"}\u3002'
        self.assertEqual(render(raw), "\u4e0a\u534810:30\uff0c50%\u3002")
        self.assertEqual(render(raw, spoken=True), "\u5443\u4e0a\u5348\u5341\u70b9\u534a\uff0c\u767e\u5206\u4e4b\u4e94\u5341\u3002")
        self.assertEqual(render('{"asr":"\u4e09","itn":""}'), "\u4e09")
        self.assertEqual(render('\u8bf7\u7528 {a} \u548c {"asr":false}'), '\u8bf7\u7528 {a} \u548c {"asr":false}')
        pieces = [Segment(0, 1, "\u7532", ""), Segment(1, 2, "", ""), Segment(2, 3, "\u4e59\u3002", "")]
        self.assertEqual(join(pieces), "\u7532\u3002\u4e59\u3002")

    def test_retry_uses_original_audio(self):
        # Inject failures only at the decode boundary. The actual model tests
        # live in test_network.py and always use the pinned weights.
        for error in (OverflowError(), '{"asr":"\u4e00","itn":'):
            model = Recognizer.__new__(Recognizer)
            model.network = Mock()
            model.network.generate.side_effect = [error, "\u7b2c\u4e00\u6bb5", "\u7b2c\u4e8c\u6bb5"]
            model.tokenizer = Mock()
            model.tokenizer.decode.side_effect = lambda text, **kw: text
            signal = np.tile(np.array([2500, -2500], dtype="<i2"), 2 * RATE)
            parts = list(model._recognize(20, signal, ([], []), True))
            self.assertEqual(join(parts), "\u7b2c\u4e00\u6bb5\u3002\u7b2c\u4e8c\u6bb5")
            self.assertEqual(parts[0].start_sample, 20)
            self.assertEqual(parts[1].start_sample, parts[0].end_sample)
            self.assertEqual(parts[1].end_sample, 20 + len(signal))
            calls = model.network.generate.call_args_list
            np.testing.assert_array_equal(np.concatenate([c.args[0] for c in calls[1:]]), signal)
            model.network.generate.side_effect = ['{"asr":"\u4e00","itn":']
            with self.assertRaises(InvalidAnnotation):
                list(model._recognize(0, signal[:RATE], ([], []), False))
