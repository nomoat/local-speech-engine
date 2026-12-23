"""Regression tests using the shipped VAD weights and public 16 kHz recordings."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from tools.vad_v4_scores import events
from vad.infer import BANDS, HOP, RATE, WIN, VadV4, features, mel_filterbank, probabilities


ROOT = Path(__file__).resolve().parents[2]
PAD = 3 * RATE


def sample(number):
    return np.fromfile(ROOT / f"assets/samples/public_{number:02}.pcm", dtype="<i2")


def pcm(values):
    return np.clip(np.rint(values), -32768, 32767).astype("<i2")


class FrontendTests(unittest.TestCase):
    def test_frames_and_input_scale(self):
        x = sample(1)
        for length, count in [(0, 0), (WIN - 1, 0), (WIN, 1), (WIN + HOP - 1, 1),
                              (WIN + HOP, 2)]:
            self.assertEqual(features(x[:length]).shape, (count, BANDS))
        np.testing.assert_array_equal(features(x), features(x.astype(np.float32)))
        self.assertTrue(np.isfinite(features(np.zeros(RATE, dtype="<i2"))).all())
        with self.assertRaises(ValueError):
            features(x[:1000].reshape(500, 2))

    def test_nyquist_limit(self):
        bank = mel_filterbank()
        self.assertTrue((bank.sum(axis=1) > 0).all())
        np.testing.assert_array_equal(bank, mel_filterbank(fmax=12000))
        with self.assertRaises(ValueError):
            mel_filterbank(fmin=8000, fmax=12000)

    def test_irregular_chunks_and_reset(self):
        tone = pcm(2400 * np.sin(2 * np.pi * 1450 * np.arange(RATE) / RATE))
        x = np.concatenate((tone, sample(1), tone[:391]))
        reference = VadV4()
        expected = np.asarray([reference.step(frame) for frame in features(x)])
        self.assertEqual(len(expected), 1 + (len(x) - WIN) // HOP)
        model = VadV4()
        self.assertEqual(model.process(x[:WIN - 1]).size, 0)
        first = model.process(x[WIN - 1:WIN])
        self.assertEqual(first.size, 1)
        parts = [model.process(x[i:i + 317]) for i in range(WIN, len(x), 317)]
        np.testing.assert_allclose(np.concatenate([first, *parts]), expected, atol=1e-5)
        model.reset()
        np.testing.assert_allclose(model.process(x), expected, atol=1e-5)


class DetectionTests(unittest.TestCase):
    def test_noise_and_tone_at_speech_level(self):
        x = sample(1).astype(np.float64)
        rms = np.sqrt(np.mean(x ** 2))
        white = np.random.default_rng(1234).normal(size=x.size)
        tone = np.sin(2 * np.pi * 440 * np.arange(x.size) / RATE)
        for name, y, level in [('white', white, rms), ('quiet white', white, 32),
                               ('tone', tone, rms), ('silence', white, 0)]:
            with self.subTest(source=name):
                scaled = pcm(y * (level / np.sqrt(np.mean(y ** 2))))
                scores = probabilities(np.pad(scaled, PAD))
                self.assertLess(scores[320:-320].mean(), .2)
                self.assertEqual(list(events(scores)), [])

    def test_steady_harmonics_and_speech_over_hum(self):
        x = np.pad(sample(1), PAD)
        phase = 2 * np.pi * 220 * np.arange(x.size) / RATE
        harmonics = sum(np.sin(k * phase) / k for k in range(1, 7))
        self.assertEqual(list(events(probabilities(pcm(3000 * harmonics)))), [])
        noisy = pcm(x + 700 * np.sin(phase))
        found = list(events(probabilities(noisy)))
        self.assertEqual([e["event"] for e in found], ["begin", "end"])
        self.assertGreaterEqual(found[0]["scores_read"] * HOP, PAD)
        self.assertGreaterEqual(found[1]["scores_read"] * HOP, len(x) - PAD)

    def test_speech_at_two_levels(self):
        for number in (1, 2, 3):
            for gain in (1, .063):
                with self.subTest(sample=number, gain=gain):
                    x = np.pad(pcm(sample(number) * gain), PAD)
                    scores = probabilities(x)
                    detected = list(events(scores))
                    self.assertEqual([e["event"] for e in detected], ["begin", "end"])
                    self.assertGreaterEqual(detected[0]["scores_read"], PAD // HOP)
                    self.assertLess(detected[0]["scores_read"], (len(x) - PAD) // HOP)
                    self.assertGreaterEqual(detected[1]["scores_read"], (len(x) - PAD) // HOP)

    def test_noisy_gap_and_cli(self):
        a, b = sample(1), sample(2)
        gap = 4 * RATE
        x = np.pad(np.concatenate((a, np.zeros(gap), b)), PAD)
        x = pcm(x + np.random.default_rng(1234).normal(0, 32, len(x)))
        detected = list(events(probabilities(x)))
        self.assertEqual([e["event"] for e in detected], ["begin", "end", "begin", "end"])
        boundaries = np.cumsum([PAD, len(a), gap, len(b), PAD])
        for e, start, stop in zip(detected, boundaries, boundaries[1:]):
            self.assertLessEqual(start, e["scores_read"] * HOP)
            self.assertLess(e["scores_read"] * HOP, stop)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pcm"
            x.tofile(path)
            lines = subprocess.check_output([
                sys.executable, ROOT / "vad/infer.py", path, "--events",
                "--weights", ROOT / "vad/weights",
            ], text=True)
            self.assertEqual([json.loads(line) for line in lines.splitlines()], detected)


if __name__ == "__main__":
    unittest.main()
