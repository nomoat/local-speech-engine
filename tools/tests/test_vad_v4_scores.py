"""Test the score smoother with synthetic numbers, not the VAD neural network."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vad_v4_scores import Decisions, TAIL, events


class ScoreTests(unittest.TestCase):
    def test_onset_window_and_threshold(self):
        self.assertEqual(list(events([1] * 47)), [])
        self.assertEqual(list(events([0] * 25 + [1] * 23)), [])
        self.assertEqual(list(events([.499] * 24 + [.5] * 24)), [
            {"scores_read": 48, "event": "begin"},
            {"scores_read": 48, "event": "eof"}])

    def test_offset_window_rolls(self):
        scores = [1] * 48 + [1] * 16 + [0] * 192
        self.assertEqual(list(events(scores))[-1], {"scores_read": 256, "event": "eof"})
        self.assertEqual(list(events(scores + [0]))[-1], {"scores_read": 257, "event": "end"})

    def test_tail_and_restart(self):
        scores = [.2] * 5 + [.9] * 5 + [.1] * 9 + [.6] + [.1] * 10 + [.7] * 10
        self.assertEqual(list(events(scores)), [])
        self.assertEqual(list(events(scores, TAIL)), [
            {"scores_read": 10, "event": "begin"},
            {"scores_read": 30, "event": "end"},
            {"scores_read": 40, "event": "begin"},
            {"scores_read": 40, "event": "eof"}])

    def test_invalid_scores_do_not_advance(self):
        detector = Decisions()
        for p in (-.01, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                detector.push(p)
        self.assertEqual(detector.count, 0)
