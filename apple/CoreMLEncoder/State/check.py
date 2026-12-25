#!/usr/bin/env python3
"""Repeatable check of the stateful encoder on an Apple Silicon Mac.

usage: check.py <coreml-state> <data folder> <new export with 800 or 1280 rows> <pcm> [cpu|ane]

Runs one step at a time, with local files only: pack, restore, damaged
supplements, compile, the history probe, resets, and the whole recording on both
engines. An export with --cache append has no supplement yet, so it is compiled
as it is, with any number of rows. It checks correctness, not speed, and never
prints transcripts. Needs about 400 MB in the
temporary folder, which it removes at the end. Run it with the Python that made
the export.
"""
import hashlib
import json
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import distance

HERE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise SystemExit(f"FAILED: {reason}")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def digests(folder):
    return {str(p.relative_to(folder)): sha256(p.read_bytes()) for p in sorted(folder.rglob("*")) if p.is_file()}


def command(*arguments):
    result = subprocess.run([str(a) for a in arguments], stdout=subprocess.PIPE, text=True)
    require(result.returncode == 0, f"{arguments[1]} ended with {result.returncode}")
    return json.loads(result.stdout)


def damaged(content):
    """Name, bytes, and the digest that the caller expects."""
    size = struct.unpack("<I", content[8:12])[0]
    header, payload = json.loads(content[12:12 + size]), content[12 + size:]

    def rebuilt(change):
        copy = json.loads(json.dumps(header))
        change(copy["files"][2]["matrices"], copy)
        text = json.dumps(copy, sort_keys=True, separators=(",", ":")).encode()
        return content[:8] + struct.pack("<I", len(text)) + text + payload

    def flip(at):
        return content[:at] + bytes([content[at] ^ 1]) + content[at + 1:]

    yield "one changed byte", flip(len(content) - 1), sha256(content)
    # From here on the digest matches, so that the later checks must find the damage.
    cases = {
        "a changed last file": flip(len(content) - 1),
        "a changed weight": flip(len(content) - len(payload) // 2),
        "a truncated file": content[:-1],
        "the magic of the other format": b"ASRSEGS1" + content[8:],
        "a wrong row order": rebuilt(lambda m, _: m[2].update(order="stored")),
        "a missing matrix": rebuilt(lambda m, _: m.pop()),
        "an overlap": rebuilt(lambda m, _: m[1].update(at=m[0]["at"])),
        "an offset outside the shard": rebuilt(lambda m, _: m[0].update(offset=2**31 - 1)),
        "another path": rebuilt(lambda _, h: h["files"][0].update(path="../escape")),
        "another length": rebuilt(lambda _, h: h["settings"].update(rows="64")),
    }
    for name, value in cases.items():
        yield name, value, sha256(value)


def check_restore(tool, data, export, work):
    supplement, restored = work / "encoder.supplement", work / "restored"
    packed = command(sys.executable, HERE / "pack_state.py", data, export, supplement)
    content = supplement.read_bytes()
    require(packed["sha256"] == sha256(content), "the printed digest is wrong")
    report = command(tool, "restore", data, supplement, packed["sha256"], restored)
    expected = digests(export)
    require(digests(restored) == expected, "the restored files differ from the export")
    require((report["matrices"], report["files"]) == (192, len(expected)), "the restore report is wrong")

    bad, folder = work / "bad.supplement", work / "refused"
    folder.mkdir()
    count = 0
    for name, value, digest in damaged(content):
        bad.write_bytes(value)
        result = subprocess.run([tool, "restore", data, bad, digest, folder / "output"], capture_output=True)
        require(result.returncode == 1, f"{name}: ended with {result.returncode}, not with an error")
        require(not any(folder.iterdir()), f"{name}: left files behind")
        count += 1
    print(f"restore: {len(expected)} files equal, supplement {len(content)} bytes, {count} damaged ones refused")
    return restored


def check_history(tool, data, compiled, route, append):
    """Made-up input, no audio: lengths, limits and failures in one process."""
    probes = {reset: command(tool, "probe", data, compiled, route, reset) for reset in ("fresh", "masked")}
    # The probe starts 18 utterances. Nine of them follow a refused group: the
    # first use, a group after the last row, wrong positions, a skipped group and
    # five bad inputs. masked must empty the history for exactly these nine, and
    # fresh for all 18. More means lost work, fewer means that old rows were used.
    resets = {"fresh": 18, "masked": 9}
    for reset, probe in probes.items():
        # "input" and "position" are refusals. Only "history" is about stored rows.
        failed = [f"{c['about']}: {c['check']}" for c in probe["checks"] if not c["passed"]]
        require(probe["passed"] and not failed, f"history probe, {reset}: {failed}, other failures: {probe['otherFailures']}")
        require(not probe["otherFailures"], f"history probe, {reset}: unexpected failures: {probe['otherFailures']}")
        require(len(probe["checks"]) == 29, f"history probe, {reset}: {len(probe['checks'])} checks, not 29")
        require(probe["cache"] == ("append" if append else "shift"), "the tool loaded another kind of history")
        require(probe["utterancesStarted"] == 18 and probe["resets"] == probe["expectedResets"] == resets[reset],
                f"history probe, {reset}: {probe['resets']} resets, not {resets[reset]}")
    require(probes["fresh"]["outputsFNV1a"] == probes["masked"]["outputsFNV1a"], "hidden rows change the result of the probe")
    # Not an error, but each one is a copy that the measurements must show.
    missed = sum(probe["missedOutputBackings"] for probe in probes.values())
    print(f"history: {len(probes['fresh']['checks'])} checks with fresh and with masked, {probes['fresh']['rows']} rows, equal outputs, "
          f"{missed} outputs returned outside the given memory")


def check_speech(tool, data, compiled, pcm, route, append):
    # Exits with an error if old history changes the result after a reset.
    reset = command(tool, "compare", data, compiled, route, pcm, 30, "masked")
    count = reset["historyClears"] if append else reset["states"]
    require(reset["sameAfterReset"] and count == 1, "a reset is not exact")
    other = command(tool, "compare", data, compiled, route, pcm, 30, "fresh")
    require(other["sameAfterReset"] and other["outputsFNV1a"] == reset["outputsFNV1a"], "fresh and masked give other outputs")

    runs = {"native": command(tool, "run", data, "native", "-", pcm, "fast", 1),
            "state": command(tool, "run", data, route, compiled, pcm, "fast", 2, "masked")}
    samples = pcm.stat().st_size // 2
    for name, run in runs.items():
        require(run["complete"] and all(p["samples"] == samples for p in run["passes"]), f"{name}: did not use the whole recording")
    require(runs["state"]["passesHaveEqualUpdates"], "two passes differ")
    require(runs["state"]["state"]["allowedUnits"] == route, "wrong compute units")
    require(runs["state"]["state"]["cache"] == ("append" if append else "shift"), "the run loaded another kind of history")
    native, passes = runs["native"]["passes"][0], runs["state"]["passes"]
    groups = passes[0]["coreML"]["groups"]
    require(groups > 0 and all(p["coreML"]["groups"] == p["coreML"]["predictions"] == groups for p in passes), "missing predictions")

    a, b = native["finals"], passes[0]["finals"]
    require(any(final["text"] for final in a), "the recording has no speech")
    require([(f["begin"], f["end"]) for f in a] == [(f["begin"], f["end"]) for f in b], "the utterances have other boundaries")
    worst = 0
    for i, (x, y) in enumerate(zip(a, b)):
        errors, length = distance(x["text"], y["text"]), len(x["text"])
        # Small differences are normal. A lost sentence is not.
        require(errors <= max(3, length // 5), f"utterance {i}: {errors} of {length} characters differ")
        worst = max(worst, errors)
    print(f"speech: {len(a)} utterances, {groups} groups with one prediction each, at most {worst} characters differ in one utterance")


def main():
    if len(sys.argv) not in (5, 6) or sys.argv[5:] not in ([], ["cpu"], ["ane"]):
        raise SystemExit(__doc__)
    tool, data, export, pcm = (Path(a).resolve() for a in sys.argv[1:5])
    route = sys.argv[5] if len(sys.argv) == 6 else "ane"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # So that the folder is removed.
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        append = json.loads((export / "manifest.json").read_text())["settings"]["cache"] == "append"
        if append:
            print("restore: skipped, an export with --cache append has no supplement yet")
        restored = export if append else check_restore(tool, data, export, work)
        command(tool, "compile", restored, work / "compiled")
        check_history(tool, data, work / "compiled", route, append)
        check_speech(tool, data, work / "compiled", pcm, route, append)
    print(f"PASS, Core ML allowed to use: {route}")


if __name__ == "__main__":
    main()
