"""Tests that execute the real second-pass network, never a substitute model."""
import io
import json
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from nonstream.__main__ import context_words
from nonstream.network import features
from nonstream.recognizer import RATE, Recognizer, join
from nonstream.resources import ROOT, TOKENIZER, WEIGHTS
from nonstream.weights import ENDS, Weights
from tools.evaluate import normalize_text

SAMPLES = ROOT / "assets/samples"


@unittest.skipUnless(WEIGHTS.is_dir() and TOKENIZER.is_file(), "Local Metal cache or tokenizer missing")
class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Recognizer()
        cls.samples = [(SAMPLES / f"public_{i:02}.pcm").read_bytes() for i in range(1, 4)]

    def test_entire_quantized_layout(self):
        data = Weights()
        self.assertEqual(tuple(data.ends), ENDS)
        self.assertEqual(len(data.layers), 311)
        self.assertEqual(data.locations["dec.cos"], (10, 20643840, 40960 * 128))
        self.assertEqual(data.locations["enc.sin"], (14, 56623328, 8192 * 128))
        self.assertEqual(data.locations["logit.weight"], (15, 0, 119144448))
        # Independent byte-wise packing on CPU. Check every input and output
        # code of every projection, including the tied vocabulary table.
        for name, source in data.layers.items():
            with self.subTest(name=name):
                packed = self.model.network.linear[name]
                original = source.tiles.transpose(0, 2, 1, 3).reshape(len(source.bias), -1)
                expected = (original >> 4) | (original << 4)
                self.assertTrue(np.array_equal(np.asarray(packed.weight).view("u1"), expected))
                self.assertTrue(np.array_equal(np.asarray(packed.scale[:, 0]),
                                               source.scales.astype(np.float16)))
        # Check the sign and channel order independently of MLX's pack format.
        table = data.layers["logit"]
        for row in (0, 43, 781, 155135):
            code = table.tiles[row // 4, :, row % 4, :].reshape(-1)
            values = np.stack([code >> 4, code & 15], axis=1).flatten().astype("f") - 8
            actual = self.model.network.linear["logit"].rows([row])
            np.testing.assert_allclose(np.asarray(actual)[0], values * table.scales[row],
                                       rtol=.003, atol=.0001)

    def test_prefill_and_cached_decode_agree(self):
        net = self.model.network
        inputs = net.linear["logit"].rows([0, 121, 71, 523, 53, 1422, 94])
        full = np.asarray(net._decode_step(inputs, []))
        history = []
        mx.eval(net._decode_step(inputs[:-1], history))
        split = np.asarray(net._decode_step(inputs[-1:], history))
        self.assertEqual(len(history), 29)
        self.assertTrue(all(k.shape == v.shape == (1, 2, len(inputs), 128) for k, v in history))
        self.assertEqual(np.argmax(full), np.argmax(split))
        # Matmul and matvec round differently in half precision.
        self.assertGreater(np.corrcoef(full[0].astype("f"), split[0].astype("f"))[0, 1], .999)

    def test_inputs(self):
        for samples in (1, 1600, 10001, RATE):
            x = features(np.zeros(samples, dtype="<i2"))
            self.assertEqual(x.shape[1], 80)
            self.assertEqual(len(x) % 16, 0)
            self.assertTrue(np.isfinite(np.asarray(x)).all())

    def test_public_cases_and_reset(self):
        cases = json.loads((SAMPLES / "cases.json").read_text())["cases"]
        for i in (0, 2, 1, 0):
            expected = json.loads((ROOT / cases[i]["expected"]).read_text())
            self.assertEqual(normalize_text(self.model.transcribe(self.samples[i])),
                             normalize_text(expected))

    def test_silence_noise_and_two_sentences(self):
        rng = np.random.default_rng(1)
        for y in (bytes(RATE * 4), rng.normal(0, 500, 5 * RATE).astype("<i2").tobytes()):
            self.assertEqual(self.model.transcribe(y), "")
        for seconds in (4, 25):
            pcm = self.samples[0] + bytes(RATE * 2 * seconds) + self.samples[1]
            parts = list(self.model.segments(io.BytesIO(pcm)))
            text = join(parts)
            self.assertIn("\u6211\u4eec\u4e00\u8d77\u53bb\u516c\u56ed\u6563\u6b65\u5427", text)
            self.assertIn("\u8bf7\u5e2e\u6211\u6253\u5f00\u660e\u5929\u7684\u4f1a\u8bae\u63d0\u9192", text)
            self.assertEqual(parts[-1].end_sample, len(pcm) // 2)

    def test_prompt(self):
        self.assertEqual(self.model._prompt("\u5f20\u73ca"), self.model._prompt(["\u5f20\u73ca", " \u5f20\u73ca "]))
        for invalid in ("<audio>", "a\nb"):
            with self.assertRaises(ValueError):
                self.model._prompt([invalid])

    def test_hotword_limit(self):
        prefix = "\u5f20" * 1022
        self.assertEqual(self.model._prompt([prefix, " A ", "A"]),
                         self.model._prompt(prefix + "\u3001A"))
        with self.assertRaisesRegex(ValueError, "1024"):
            self.model._prompt([prefix, "AB"])

    def test_context_file(self):
        import tempfile
        from tools.context_ner import default_root

        if not default_root().is_dir():
            self.skipTest("Optional context package missing")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "names.txt"
            path.write_text("\u5f20\u73ca\u8d1f\u8d23\u6574\u7406\u4f1a\u8bae\u7eaa\u8981\u3002\u5f20\u73ca\u53c2\u52a0\u4f1a\u8bae\u3002", encoding="utf-8")
            self.assertEqual(context_words(path), ["\u5f20\u73ca"])
            path.write_text("\u5f20" * 4097, encoding="utf-8")
            with self.assertRaises(ValueError):
                context_words(path)
