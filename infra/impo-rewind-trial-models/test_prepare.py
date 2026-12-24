"""Offline checks for the data preparation. Run with python3 -m unittest."""
from pathlib import Path
import stat
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import authorize  # noqa: E402
import prepare  # noqa: E402


class PrepareTests(unittest.TestCase):
    def test_small_files_match_the_manifest(self):
        files = prepare.small_files()
        self.assertEqual({e["name"] for e in prepare.entries("TRIAL")}, set(files))
        for entry in prepare.entries("TRIAL"):
            self.assertTrue(prepare.matches(files[entry["name"]], entry), entry["name"])
            self.assertFalse(prepare.matches(files[entry["name"]] + b"\0", entry))

    def test_parameters_follow_the_engine_layout(self):
        values = struct.unpack("<402f", prepare.parameters())
        self.assertAlmostEqual(values[0], 10.8741198, places=5)
        self.assertAlmostEqual(values[160], 0.0202107802, places=8)
        self.assertAlmostEqual(values[208], 0.0427744798, places=8)
        self.assertAlmostEqual(values[210], 0.015404542, places=8)
        self.assertTrue(all(value > 0 for value in values))

    def test_the_code_is_private_random_and_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder) / "code"
            first = authorize.load_or_create(folder)
            self.assertEqual(len(first), 43)
            self.assertEqual(first, authorize.load_or_create(folder))
            path = folder / "download-code"
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            path.chmod(0o644)
            with self.assertRaises(SystemExit):
                authorize.load_or_create(folder)


if __name__ == "__main__":
    unittest.main()
