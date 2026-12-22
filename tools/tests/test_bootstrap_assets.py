"""Offline checks for model selection, staging and integrity failures."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap_assets as assets


def record(path, data, **extra):
    return dict(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest(), **extra)


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="speech model ")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.hub = {"repo_id": "owner/model", "revision": "a" * 40}
        self.cpu = self.root / "assets/model/shard"
        self.portable = self.root / "demo/weights/model.safetensors"
        self.remote = {"cpu/part": b"shard", "weights/model.safetensors": b"fp32"}
        entries = [record("assets/model/shard", b"shard", hub_path="cpu/part"),
                   record("demo/weights/model.safetensors", b"fp32", hub_path="weights/model.safetensors")]
        manifest = {"model": {"model_version": "fixture", "huggingface": self.hub},
                    "files": entries}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        self.calls = []
        for mock in (patch.object(assets, "ROOT", self.root),
                     patch.object(assets.shutil, "which", return_value="hf"),
                     patch.object(assets.subprocess, "run", side_effect=self.download)):
            mock.start()
            self.addCleanup(mock.stop)

    def download(self, cmd, check):
        self.assertTrue(check)
        self.assertEqual(cmd[:3], ["hf", "download", self.hub["repo_id"]])
        self.assertEqual(cmd[-4:-1], ["--revision", self.hub["revision"], "--local-dir"])
        self.calls.append(cmd[3:-4])
        for name in self.calls[-1]:
            target = Path(cmd[-1]) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.remote[name])

    def bootstrap(self, *args):
        with patch.object(sys, "argv", ["bootstrap_assets.sh", *args]), patch("builtins.print"):
            assets.main()

    def test_only_missing_files_and_no_network_on_repeat(self):
        self.bootstrap("--portable")
        self.assertFalse(self.cpu.exists())
        self.bootstrap("--all")
        self.bootstrap("--all", "--offline")
        self.bootstrap()
        self.assertEqual(self.calls, [["weights/model.safetensors"], ["cpu/part"]])

    def test_offline_missing_and_bad_revision(self):
        with self.assertRaisesRegex(ValueError, "offline"):
            self.bootstrap("--offline")
        with self.assertRaisesRegex(ValueError, "commit ID"):
            assets.install({"revision": "main"}, [{"path": "missing"}], offline=False)
        self.assertFalse(self.calls)

    def test_same_size_corrupt_download_installs_nothing(self):
        self.remote["weights/model.safetensors"] = b"bad!"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.bootstrap("--all")
        self.assertFalse(self.cpu.exists())
        self.assertFalse(self.portable.exists())
        self.assertFalse(list(self.root.glob("build.hf-*")))

    def test_interrupted_download(self):
        assets.subprocess.run.side_effect = subprocess.CalledProcessError(1, "hf")
        with self.assertRaises(subprocess.CalledProcessError):
            self.bootstrap()
        self.assertFalse(self.cpu.exists())
        self.assertFalse(list(self.root.glob("build.hf-*")))

    def test_preserves_user_files(self):
        self.cpu.parent.mkdir(parents=True)
        self.cpu.write_bytes(b"bad!!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.bootstrap("--all")
        self.assertFalse(self.calls)
        self.assertEqual(self.cpu.read_bytes(), b"bad!!")


class ManifestTests(unittest.TestCase):
    """Check that both consumers use the same model revision without downloading it."""

    def test_pinned_release(self):
        manifest = json.loads((assets.ROOT / "manifest.json").read_text())
        self.assertRegex(manifest["model"]["huggingface"]["revision"], r"^[a-f0-9]{40}$")
        files = [f for f in manifest["files"] if "hub_path" in f]
        self.assertEqual(len(files), len({f["path"] for f in files}))
        remote = {f["hub_path"]: f for f in files}
        self.assertEqual(len(files), len(remote))

        engine = (assets.ROOT / "solution/src/model.cpp").read_text()
        expected = re.findall(r'"([0-9a-f]{64})"', engine)
        self.assertEqual(len(expected), 5)
        for i, digest in enumerate(expected):
            shard = remote.pop(f"cpu/0_0_0_0_{i}.static")
            self.assertEqual(shard["size"], 64 << 20)
            self.assertEqual(shard["sha256"], digest)
            self.assertIn(Path(shard["path"]).parent.name, engine)

        checksums = assets.ROOT / "safetensors-demo/SHA256SUMS"
        for line in checksums.read_text().splitlines():
            digest, path = line.split()
            self.assertEqual(remote.pop(path)["sha256"], digest)
        self.assertIn("network.onnx", remote)
        self.assertEqual(len([p for p in remote if p.endswith(".metal.weight")]), 16)
        for path in ("common/parameters.bin", "common/vocab.bin", "vad/model.safetensors",
                     "metal/tokenizer.json", "metal/prompt.json", "context/lexicon.json.gz"):
            self.assertIn(path, remote)


if __name__ == "__main__":
    unittest.main()
