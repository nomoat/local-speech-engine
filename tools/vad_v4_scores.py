#!/usr/bin/env python3
"""Inspect endpoint decisions from precomputed VAD v4 probabilities.

This tool applies smoothing rules to existing scores. It cannot turn audio
into probabilities. Input is one number in [0, 1] per line. Output positions
count scores received, not audio frames, milliseconds or estimated word edges.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
import sys


@dataclass(frozen=True)
class Windows:
    begin: int
    end: int
    voice: float = 0.5
    silence: float = 0.925
    threshold: float = 0.5


# Endpoint windows for normal speech and short tails.
MAIN = Windows(48, 208)
TAIL = Windows(10, 10)


class Decisions:
    """Emit state changes on complete windows, resetting the window at each change."""

    def __init__(self, windows=MAIN):
        self.windows = windows
        self.active = False
        self.count = 0
        self._flags = deque()
        self._matches = 0

    def push(self, probability):
        if not 0 <= probability <= 1:
            raise ValueError("Expected one finite speech probability in [0, 1]")
        self.count += 1
        w = self.windows
        length = w.end if self.active else w.begin
        proportion = w.silence if self.active else w.voice
        # At onset count speech, at offset count silence. Comparisons at the
        # exact thresholds and startup behavior are implementation assumptions.
        match = (probability >= w.threshold) != self.active
        self._flags.append(match)
        self._matches += match
        if len(self._flags) > length:
            self._matches -= self._flags.popleft()
        if len(self._flags) < length or self._matches < math.ceil(length * proportion):
            return None
        self.active = not self.active
        self._flags.clear()
        self._matches = 0
        return "begin" if self.active else "end"


def events(scores, windows=MAIN):
    decisions = Decisions(windows)
    for score in scores:
        state = decisions.push(score)
        if state:
            yield {"scores_read": decisions.count, "event": state}
    if decisions.active:
        # An open segment at EOF is distinct from a detected end of speech.
        yield {"scores_read": decisions.count, "event": "eof"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail", action="store_true", help="Use the short tail probe's windows")
    args = parser.parse_args()
    try:
        for row in events((float(line) for line in sys.stdin), TAIL if args.tail else MAIN):
            print(json.dumps(row), flush=True)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
