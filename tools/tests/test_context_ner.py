"""Offline smoke tests for the context package. No package is downloaded."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import context_ner as ner


class InputTests(unittest.TestCase):
    def test_missing_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, ner.__file__, "--root", tmp, "test"],
                                    capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertIn("context package missing", result.stderr)

    def test_incorrect_model_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ner_model").mkdir()
            (root / "ner_model" / ner.MODELS["med"][0]).write_bytes(b"wrong revision")
            with self.assertRaisesRegex(ValueError, "damaged context model"):
                ner.EntityModel(root, "med")


@unittest.skipUnless(ner.default_root().is_dir(), "optional context package not installed")
class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = ner.default_root()
        cls.models = {name: ner.EntityModel(root, name) for name in ner.MODELS}
        cls.segmenter = ner.Segmenter(root)

    def test_all_six_models(self):
        cases = [
            ("general", "\u4e0a\u6d77\u7684\u674e\u660e\u5728\u5317\u4eac\u5927\u5b66\u5de5\u4f5c", [("LOC", "\u4e0a\u6d77"), ("PER", "\u674e\u660e"), ("ORG", "\u5317\u4eac\u5927\u5b66")]),
            ("general", "\u660e\u5929\u548c\u5f20\u4e09\u53bb\u4e0a\u6d77\u4ea4\u901a\u5927\u5b66\u53c2\u52a0\u4f1a\u8bae", [("PER", "\u5f20\u4e09"), ("ORG", "\u4e0a\u6d77\u4ea4\u901a\u5927\u5b66")]),
            ("video", "\u6211\u6b63\u5728\u770b\u7504\u5b1b\u4f20", [("VIDEO", "\u7504\u5b1b\u4f20")]),
            ("car", "\u6211\u60f3\u4e70\u4e00\u8f86\u7279\u65af\u62c9Model3", [("CAR", "\u7279\u65af\u62c9Model3")]),
            ("digi", "\u6211\u6b63\u5728\u7528iPhone15\u62cd\u7167", [("DigiPro", "iPhone15")]),
            ("food", "\u6211\u559c\u6b22\u5403\u5bab\u4fdd\u9e21\u4e01\u548c\u9ebb\u5a46\u8c46\u8150", [("FOOD", "\u5bab\u4fdd\u9e21\u4e01"), ("FOOD", "\u9ebb\u5a46\u8c46\u8150")]),
            ("med", "\u5e2e\u6211\u67e5\u4e00\u4e0b\u963f\u83ab\u897f\u6797\u548c\u5e03\u6d1b\u82ac", [("MED", "\u963f\u83ab\u897f\u6797"), ("MED", "\u5e03\u6d1b\u82ac")]),
        ]
        self.assertEqual({name for name, *_ in cases}, set(self.models))
        for name, text, expected in cases:
            with self.subTest(name=name, text=text):
                entities = list(self.models[name].entities(self.segmenter.words(text)))
                self.assertEqual([(e["label"], e["text"]) for e in entities], expected)
                for e in entities:
                    self.assertEqual(text[e["start"]:e["end"]], e["text"])

    def test_offsets_and_empty_lines(self):
        text = "🧑‍💻 \u4e0a\u6d77\u7684\u674e\u660e\u5728\u5317\u4eac\u5927\u5b66\u5de5\u4f5c"
        words = list(self.segmenter.words(text))
        self.assertEqual("".join(words), text)
        self.assertEqual(next(self.models["general"].entities(words))["start"], text.index("\u4e0a\u6d77"))
        for model in self.models.values():
            self.assertEqual(list(model.entities([])), [])
            self.assertEqual(len(model.tags(["\u554a"])), 1)

    def test_segmented_cli_reuses_model_between_lines(self):
        result = subprocess.run([sys.executable, ner.__file__, "--model", "med", "--segmented"],
                                input="\u8bf7 \u67e5 \u963f\u83ab\u897f\u6797\n\n\u8bf7 \u67e5 \u5e03\u6d1b\u82ac\n", capture_output=True,
                                check=True, text=True, timeout=10)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(rows[0], [{"model": "med", "label": "MED", "text": "\u963f\u83ab\u897f\u6797",
                                   "start": 2, "end": 6}])
        self.assertEqual(rows[1], [])
        self.assertEqual(rows[2][0]["text"], "\u5e03\u6d1b\u82ac")


if __name__ == "__main__":
    unittest.main()
