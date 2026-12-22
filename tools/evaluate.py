#!/usr/bin/env python3
"""Evaluate a solution for the local speech engine task."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.strip()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[\u3002.]+$", "", s)
    return s


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            ))
        prev = cur
    return prev[-1]


def cer(expected: str, actual: str) -> float:
    if not expected:
        return 0.0 if not actual else 1.0
    return levenshtein(expected, actual) / len(expected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--solution", default=str(ROOT / "solution" / "asr-engine"))
    ap.add_argument("--cases", default=str(ROOT / "assets" / "samples" / "cases.json"))
    ap.add_argument("--report", default=str(ROOT / "evaluation_report.json"))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-cer", type=float, default=0.0,
                    help="Allowed CER per public case (default 0.0 = exact normalized match)")
    args = ap.parse_args()

    solution = Path(args.solution)
    if not solution.is_absolute():
        solution = (Path.cwd() / solution).resolve()
    if not solution.exists():
        print(f"solution not found: {solution}", file=sys.stderr)
        return 2
    if not os.access(solution, os.X_OK):
        print(f"solution is not executable: {solution}", file=sys.stderr)
        return 2

    cases_data = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = cases_data["cases"]

    report = {
        "task": "local-speech-engine-v1",
        "solution": str(solution.relative_to(ROOT) if ROOT in solution.parents else solution),
        "cases": [],
        "summary": {},
    }

    env = os.environ.copy()
    env["ASR_ASSETS"] = str(ROOT / "assets")
    env["ASR_MODEL"] = str(ROOT / "assets" / "model")
    all_ok = True
    for c in cases:
        pcm = ROOT / c["pcm"]
        exp_path = ROOT / c["expected"]
        expected_raw = exp_path.read_text(encoding="utf-8")
        if exp_path.suffix == ".json":
            expected_raw = json.loads(expected_raw)
        expected = normalize_text(expected_raw)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [str(solution), str(pcm)],
                cwd=str(ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=args.timeout,
            )
            wall = round(time.monotonic() - t0, 3)
            stdout = proc.stdout.decode("utf-8", "replace")
            stderr = proc.stderr.decode("utf-8", "replace")
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as e:
            wall = round(time.monotonic() - t0, 3)
            stdout = (e.stdout or b"").decode("utf-8", "replace")
            stderr = (e.stderr or b"").decode("utf-8", "replace")
            exit_code = -999
        except Exception as e:
            wall = round(time.monotonic() - t0, 3)
            stdout = ""
            stderr = str(e)
            exit_code = -998

        actual = normalize_text(stdout)
        c_cer = cer(expected, actual)
        exact = actual == expected
        ok = exit_code == 0 and c_cer <= args.max_cer
        if not ok:
            all_ok = False
        report["cases"].append({
            "id": c["id"],
            "ok": ok,
            "exact": exact,
            "cer": round(c_cer, 6),
            "wall_sec": wall,
            "exit_code": exit_code,
            "expected": expected,
            "actual": actual,
            "stderr_tail": stderr[-500:],
        })

    ok = all_ok
    report["summary"] = {
        "passed": ok,
        "cases_ok": sum(1 for c in report["cases"] if c["ok"]),
        "cases_total": len(report["cases"]),
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    for c in report["cases"]:
        print(f"{c['id']}: {'OK' if c['ok'] else 'FAIL'}  "
              f"exact={c['exact']} cer={c['cer']:.4f} wall={c['wall_sec']}s "
              f"exit={c['exit_code']}")
        if not c["ok"]:
            print(f"  expected: {c['expected']!r}")
            print(f"  actual:   {c['actual']!r}")
    print(f"summary: {'PASS' if ok else 'FAIL'} "
          f"({report['summary']['cases_ok']}/{report['summary']['cases_total']})")
    print(f"report: {args.report}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
