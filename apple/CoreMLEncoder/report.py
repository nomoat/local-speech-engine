#!/usr/bin/env python3
"""Compare results of `coreml-asr run`. The first complete native run is the reference.

Exits with 1 if a run is incomplete, or if the segment interface alone changes
the text. A Core ML text difference is reported and is not an error.
"""
import json
from pathlib import Path
import sys


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def text(result):
    return "\n".join(final["text"] for final in result["finals"])


def main(paths):
    runs = [(Path(path).name, json.loads(Path(path).read_text())) for path in paths]
    reference = next((r["passes"][0] for _, r in runs if r["route"] == "native" and r["complete"]), None)
    if not reference:
        raise SystemExit("No complete native run")
    failed = False
    for name, run in runs:
        if not run["complete"]:
            print(f"{name}: FAILED, {run.get('error')}")
            failed = True
            continue
        head = f"{name}: {run['route']}, {run['pace']}"
        if "load" in run:
            head += f", load {run['load']['wallMs']:.0f} ms, first group {run['warmUp']['firstGroupPredictMs']:.1f} ms"
        print(head + ("" if run["passesHaveEqualUpdates"] else ", PASSES DIFFER"))
        for result in run["passes"]:
            memory = result["memory"]
            line = (f"  process CPU {result['processCPUPercentOfAudio']:.1f}% of one core, caller {result['recognizerCallerCPUMs']:.0f} ms, "
                    f"wall {result['recognizerWallMs']:.0f} ms, first text {result['firstTextMs']:.0f} ms, "
                    f"finish max {result['finishCallMs']['max']:.0f} ms, footprint peak {memory.get('footprintPeakMiB', 0):.0f} MiB, "
                    f"neural outside footprint {memory.get('neuralOutsideFootprintMiB', 0):.0f} MiB")
            if "coreML" in result:
                c = result["coreML"]
                line += (f"\n  Core ML {c['predictions']} predictions in {c['groups']} groups, group p50 {c['groupPredictMs']['p50']:.2f} / "
                         f"p95 {c['groupPredictMs']['p95']:.2f} ms, conversion {c['convertWallMs']:.0f} ms, missed backings {c['missedOutputBackings']}")
            print(line)
            expected, actual = text(reference), text(result)
            same = result["updates"] == reference["updates"]
            bounds = [(f["begin"], f["end"]) for f in result["finals"]] == [(f["begin"], f["end"]) for f in reference["finals"]]
            print(f"  text: updates {'equal' if same else 'differ'}, final distance {distance(expected, actual)} of {len(expected)} characters, "
                  f"boundaries {'equal' if bounds else 'DIFFER'}")
            if not same:
                pair = next(((a, b) for a, b in zip(reference["updates"], result["updates"]) if a != b), "a different number of updates")
                print(f"  first difference: {pair}")
            failed |= not bounds or (run["route"] in ("native", "segments") and not same)
    return failed


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raise SystemExit(int(main(sys.argv[1:])))
