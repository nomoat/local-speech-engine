"""An utterance-oriented, local API for raw 16 kHz mono signed 16-bit PCM."""
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
from typing import BinaryIO, Iterable

import numpy as np
from tokenizers import Tokenizer

from .network import Network
from .resources import TOKENIZER, WEIGHTS, prompt_tokens, verify_tokenizer
from .weights import Weights

RATE = 16_000
MAX_SAMPLES = 18_500 * (RATE // 1000)
MAX_HOTWORD_CHARS = 1024  # Count separators, as in Voxt's Hotwords.limit.


@dataclass(frozen=True)
class Segment:
    start_sample: int
    end_sample: int
    text: str
    raw: str


class InvalidAnnotation(ValueError):
    """The decoder returned unfinished or nested number markup."""


def render(raw: str, *, spoken=False) -> str:
    """Read the two number forms emitted by the model. Preserve unrecognized text."""
    def number(match):
        try:
            value = json.loads(match.group())
        except ValueError:
            return match.group()
        if set(value) != {"asr", "itn"} or not all(isinstance(v, str) for v in value.values()):
            return match.group()
        return value["asr"] if spoken else value["itn"] or value["asr"]

    text = re.sub(r'\{[^{}\n]*"asr"[^{}\n]*\}', number, raw)
    text = re.sub(r'\u3008([^\u3008\u3009|\n]+)\|A\u3009', r'\1' if spoken else '', text)
    return " ".join(text.splitlines()).strip()


def _quiet_boundary(pcm: np.ndarray, limit: int = MAX_SAMPLES) -> int:
    """Cut near the middle of a quiet region. This is not the VAD model."""
    size = RATE // 100
    blocks = pcm[:limit // size * size].astype(np.float32).reshape(-1, size)
    energy = blocks.var(axis=1)
    # Search over the last four seconds. Treat near-silent windows as
    # equivalent, then center the last such pause to leave both sides context.
    smooth = np.convolve(energy, np.ones(20) / 20, mode="valid")
    start = max(50, len(smooth) - 400)
    floor = max(12 ** 2, energy.max() * 1e-5)
    candidates = np.maximum(smooth[start:], floor)
    left = right = len(smooth) - 1 - int(np.argmin(candidates[::-1]))
    quiet = smooth <= max(smooth[left] * 1.7, floor)
    while left > start and quiet[left - 1]:
        left -= 1
    while right + 1 < len(quiet) and quiet[right + 1]:
        right += 1
    return ((left + right) // 2 + 10) * size


def read_pcm(stream: BinaryIO):
    # One segment of lookahead is sufficient even for an unbounded pipe.
    buffered = bytearray()
    offset = 0
    while True:
        chunk = stream.read(2 * MAX_SAMPLES + 2 - len(buffered))
        if chunk:
            buffered.extend(chunk)
            if len(buffered) < 2 * MAX_SAMPLES + 2:
                continue
        elif not buffered:
            if offset == 0:
                raise ValueError("Empty PCM input")
            return
        elif len(buffered) % 2:
            raise ValueError("Incomplete 16-bit PCM sample")
        if not offset and ((buffered[:4] == b"RIFF" and buffered[8:12] == b"WAVE") or
                           (buffered[:4] == b"FORM" and buffered[8:12] in (b"AIFF", b"AIFC"))):
            raise ValueError("Use headerless 16 kHz mono s16le PCM")
        samples = np.frombuffer(bytes(buffered), dtype="<i2")
        count = _quiet_boundary(samples) if len(samples) > MAX_SAMPLES else len(samples)
        yield offset, samples[:count]
        offset += count
        del buffered[:2 * count]
        if not chunk:
            return


def join(segments):
    text = ""
    for segment in segments:
        if segment.text:
            if text and text[-1] not in '\u3002\uff01\uff1f\uff0c\u3001\uff1b\uff1a.!?,;:…' and segment.text[0] not in '\u3002\uff01\uff1f\uff0c\u3001\uff1b\uff1a.!?,;:…':
                text += "\u3002"
            text += segment.text
    return text


class Recognizer:
    """Keep weights loaded between calls. Decoder history is private to each utterance."""
    def __init__(self, weights=WEIGHTS, tokenizer=TOKENIZER):
        self.tokenizer = Tokenizer.from_file(str(verify_tokenizer(Path(tokenizer))))
        self.tokens = prompt_tokens(Path(weights))
        self.network = Network(Weights(Path(weights)))

    def _ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _prompt(self, hotwords):
        if isinstance(hotwords, str):
            hotwords = [hotwords]
        words = "\u3001".join(dict.fromkeys(w.strip() for w in hotwords if w.strip()))
        if len(words) > MAX_HOTWORD_CHARS:
            raise ValueError(f"Hotwords exceed {MAX_HOTWORD_CHARS} characters including separators")
        if any(c in words for c in "\n\r<>"):
            raise ValueError("Hotwords cannot contain line breaks or angle brackets")
        # Keep the model's fixed instruction tokens separate from user text.
        # Retokenize the short context prefix with the spelling hints so a
        # punctuation boundary cannot change the tokenization of a name.
        context = self.tokenizer.decode(self.tokens["context"], skip_special_tokens=False)
        prefix = self.tokens["system"] + self._ids(context + words) + self.tokens["audio"]
        return prefix, list(self.tokens["suffix"])

    def _recognize(self, offset, samples, prompt, spoken):
        pcm = samples.astype(np.float32)
        peak = np.max(np.abs(pcm))
        if 0 < peak < 1000:
            pcm *= 6000 / peak
        try:
            ids = self.network.generate(pcm, *prompt)
            raw = self.tokenizer.decode(ids, skip_special_tokens=False)
            text = render(raw, spoken=spoken)
            if re.search(r'\{\s*"(?:asr|itn)"\s*:', text):
                raise InvalidAnnotation("Incomplete model number annotation")
        except (OverflowError, InvalidAnnotation):
            # Serialized number annotations can exhaust 256 tokens early.
            # Retry shorter pieces from the original PCM, never return a clipped prefix.
            if len(samples) <= 2 * RATE:
                raise
            middle = _quiet_boundary(samples, len(samples) * 2 // 3)
            yield from self._recognize(offset, samples[:middle], prompt, spoken)
            yield from self._recognize(offset + middle, samples[middle:], prompt, spoken)
            return
        yield Segment(offset, offset + len(samples), text, raw)

    def segments(self, stream: BinaryIO, *, hotwords: Iterable[str] = (), spoken=False):
        prompt = self._prompt(hotwords)
        for offset, samples in read_pcm(stream):
            yield from self._recognize(offset, samples, prompt, spoken)

    def transcribe(self, pcm: bytes, *, hotwords=(), spoken=False) -> str:
        return join(self.segments(io.BytesIO(pcm), hotwords=hotwords, spoken=spoken))
