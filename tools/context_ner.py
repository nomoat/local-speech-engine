#!/usr/bin/env python3
"""Offline entity extraction from the optional v1.1 context package.

Pass text as an argument or pipe one sentence per line. Each result is a JSON
array. Offsets count Unicode code points, with exclusive ends. This tool does
not change transcripts or pass anything to an ASR decoder.
"""
import argparse
from bisect import bisect_left
import hashlib
import gzip
import json
import math
import mmap
from pathlib import Path
import re
import struct
import sys


ASSETS = Path(__file__).resolve().parents[1] / "assets/model"
# These converted CRFs are version-specific. Pin the exact input before
# interpreting the binary node and coefficient arrays.
MODELS = {
    "general": ("general.bin", "ad01a814aefe7faedc0eac52e07bf132463ba73dad4529c102044d0eb697ce7d"),
    "video": ("video.bin", "7c9d58ab016e0780caee086413066f56c4e6137eafd37c813e2600a591497e8f"),
    "car": ("car.bin", "feb5920d8fd42ea3d90e5430726002da81c4bf4ce7e2c582394746ec7b8dc58d"),
    "digi": ("digi.bin", "e3da4c23f49ffae49484b28cfa85e2e709474f3d5d3de166455fac99c4c86759"),
    "food": ("food.bin", "de48bcc52bfb151db66c74f9b6f37f7b2553d660242f8f1b211b8197bd49234d"),
    "med": ("med.bin", "0da3fd06a2d431d5c8467999ae2a05170c685651350a48d1cce8ada121429919"),
}


def default_root():
    return ASSETS / "context"


class Segmenter:
    """Estimate word starts with word frequencies and a best path."""

    def __init__(self, root):
        with gzip.open(root / "lexicon.json.gz", "rt", encoding="utf-8") as f:
            freq = json.load(f)
        total = sum(freq.values())
        if total <= 0:
            raise ValueError("Empty or invalid context dictionary")
        path = root / "user.txt"
        if path.is_file():
            for line in path.read_text("utf-8").splitlines():
                if not line.strip():
                    continue
                word, *rest = line.split()
                freq[word] = int(rest[0]) if rest and rest[0].isdigit() else 3
        self.longest = max(map(len, freq))
        self.logp = freq
        for word, n in freq.items():
            self.logp[word] = math.log(n / total)
        self.unknown = -math.log(total)

    def _chinese(self, s):
        # Keep unknown characters separate. The CRF can still join them into
        # names without treating a following verb as part of the same word.
        n = len(s)
        best = [0.0] * (n + 1)
        ends = [0] * n
        for i in reversed(range(n)):
            best[i] = best[i + 1] + self.logp.get(s[i], self.unknown)
            ends[i] = i + 1
            for j in range(i + 2, min(n, i + self.longest) + 1):
                logp = self.logp.get(s[i:j])
                if logp is not None and logp + best[j] > best[i]:
                    best[i], ends[i] = logp + best[j], j
        i = 0
        while i < n:
            j = ends[i]
            yield s[i:j]
            i = j

    def words(self, text):
        for match in re.finditer(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+|.", text, re.DOTALL):
            s = match.group()
            if "\u3400" <= s[0] <= "\u9fff":
                yield from self._chinese(s)
            else:
                yield s


class EntityModel:
    """Linear-chain CRF with a reduced Cedar trie and sparse weights."""

    def __init__(self, root, name):
        filename, digest = MODELS[name]
        path = root / "ner_model" / filename
        if sys.byteorder != "little":
            raise ValueError("The context model reader requires a little-endian system.")
        with path.open("rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unsupported or damaged context model: {path}")
        self.name = name

        def count():
            return int(data.readline().split(b"#")[-1].split(b"/")[0])

        def field():
            return data.readline().split(b":", 1)[1][:-2].decode("utf-8")

        data.readline()  # #mdl contains the count before pruning.
        self.templates = []
        for _ in range(count()):
            prefix, pattern = field().split(":", 1)
            offsets = re.findall(r"%x\[\s*(-?\d+),(\d+)\]", pattern)
            self.templates.append((prefix + ":", [(int(i), int(c)) for i, c in offsets]))
        self.labels = [field() for _ in range(count())]
        observations = count()
        nodes, = struct.unpack("<I", data.read(4))
        start = data.tell()
        data.seek(start + nodes * 8)
        self.trie = memoryview(data)[start:data.tell()].cast("i")
        weights = count()
        tail = memoryview(data)[data.tell():]
        self.indices = tail.cast("Q")[::2]
        self.values = tail.cast("d")[1::2]

        # Each observation gets Y unary scores. Only '*' observations also
        # have Y² transitions. Rank by observation ID, not by tree position.
        mixed = any(p.startswith("u") for p, _ in self.templates)
        self.stars = sorted(self._leaves(~self.trie[0] ^ ord("*"))) if mixed else None
        pairs = len(self.stars) if mixed else observations
        y = len(self.labels)
        if len(self.indices) != weights or self.indices[-1] >= y * (observations + y * pairs):
            raise ValueError(f"Invalid context model layout: {path}")

    def _leaves(self, pos):
        base = self.trie[2 * pos]
        if base >= 0:
            yield base
            return
        block = ~base & ~255
        for child in range(block, block + 256):
            if self.trie[2 * child + 1] == pos:
                yield from self._leaves(child)

    def _lookup(self, key):
        pos = 0
        for byte in key.encode("utf-8"):
            base = self.trie[2 * pos]
            if base >= 0:
                return None
            child = ~base ^ byte
            if self.trie[2 * child + 1] != pos:
                return None
            pos = child
        value = self.trie[2 * pos]
        if value >= 0:
            return value
        # A key that is a prefix of another key has a zero-byte edge.
        if self.trie[2 * ~value + 1] == pos:
            return self.trie[2 * ~value]
        return None

    def _scores(self, rows, i):
        y = len(self.labels)
        scores = [0.0] * (y + y * y)
        for prefix, offsets in self.templates:
            key = prefix + "/".join(rows[i + delta][col] for delta, col in offsets)
            obs = self._lookup(key)
            if obs is None:
                continue
            rank = obs if self.stars is None else bisect_left(self.stars, obs)
            first = obs * y + rank * y * y
            stop = first + (len(scores) if prefix.startswith("*") else y)
            k = bisect_left(self.indices, first)
            while k < len(self.indices) and self.indices[k] < stop:
                scores[self.indices[k] - first] += self.values[k]
                k += 1
        return scores

    def tags(self, words):
        # The second column appears to mark word starts. Keep this separate
        # from the decoder so callers can also supply explicit boundaries.
        rows = [(c, "1" if i == 0 else "0") for word in words for i, c in enumerate(word)]
        if not rows:
            return []
        n = len(rows)
        rows = [(f"_x{i:+d}",) * 2 for i in (-3, -2, -1)] + rows
        rows += [(f"_x{i:+d}",) * 2 for i in (1, 2, 3)]
        y = len(self.labels)
        scores = self._scores(rows, 3)[:y]
        history = []
        for i in range(4, n + 3):
            local = self._scores(rows, i)
            prev = [max(range(y), key=lambda k: scores[k] + local[y + k * y + j])
                    for j in range(y)]
            history.append(prev)
            scores = [scores[k] + local[y + k * y + j] + local[j] for j, k in enumerate(prev)]
        path = [scores.index(max(scores))]
        for prev in reversed(history):
            path.append(prev[path[-1]])
        return [self.labels[k] for k in reversed(path)]

    def entities(self, words):
        words = tuple(words)
        text = "".join(words)
        active = None
        for i, tag in enumerate(self.tags(words) + ["O"]):
            if active and tag != "I-" + active:
                yield {"model": self.name, "label": active, "text": text[start:i],
                       "start": start, "end": i}
                active = None
            if tag != "O" and not active:
                start, active = i, tag[2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Default: read one line at a time from stdin")
    parser.add_argument("--root", type=Path, help="Local context directory")
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--segmented", action="store_true",
                        help="Use whitespace as word boundaries. Offsets refer to the joined words.")
    args = parser.parse_args()
    try:
        root = args.root or default_root()
        if not (root / "ner_model").is_dir():
            raise ValueError("Optional context package missing. Use --root /path/to/context")
        names = MODELS if args.model == "all" else (args.model,)
        models = [EntityModel(root, name) for name in names]
        segmenter = None if args.segmented else Segmenter(root)
        lines = [args.text] if args.text is not None else sys.stdin
        for line in lines:
            text = line.rstrip("\r\n") if args.text is None else line
            words = tuple(text.split() if args.segmented else segmenter.words(text))
            entities = [entity for model in models for entity in model.entities(words)]
            entities.sort(key=lambda e: (e["start"], e["end"]))
            print(json.dumps(entities, ensure_ascii=False), flush=True)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
