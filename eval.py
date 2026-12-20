"""Recompute every number of the report from results/results.csv and data/testset.jsonl.

Scoring is done by code only (no LLM judge):
- answerable cases (in_docs, multi_step): correct if status == "answered" and the value is
  within the case tolerance (default 1 % relative), or the label matches;
- no_answer cases: correct if status == "abstain";
- ambiguous cases: correct if status == "clarify".

Usage:
    python eval.py                       # latest run of every level/variant
    python eval.py --compare N0 N1       # case-by-case: improved / degraded
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results" / "results.csv"
TESTSET = ROOT / "data" / "testset.jsonl"
ANSWERABLE = {"in_docs", "multi_step"}


def load_testset(path: Path) -> dict[str, dict]:
    return {c["id"]: c for c in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}


def is_correct(row: dict, case: dict) -> bool:
    status = row["status"]
    t = case["type"]
    if t == "no_answer":
        return status == "abstain"
    if t == "ambiguous":
        return status == "clarify"
    if status != "answered":
        return False
    if case.get("expected_label") is not None:
        return (row.get("label") or "").strip().lower() == str(case["expected_label"]).lower()
    if case.get("expected_value") is not None:
        if row.get("value") in ("", None):
            return False
        got, exp = float(row["value"]), float(case["expected_value"])
        tol = float(case.get("tolerance", 0.01))
        if exp == 0:
            return abs(got) <= tol
        return abs(got - exp) / abs(exp) <= tol
    return False


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval for a proportion. With 40 cases at 80 % it is about ±12 points (course 5)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def latest_runs(rows: list[dict]) -> dict[tuple[str, str], str]:
    """Most recent run_id for each (level, variant)."""
    best: dict[tuple[str, str], str] = {}
    for r in rows:
        key = (r["level"], r["variant"])
        if key not in best or r["run_id"] > best[key]:
            best[key] = r["run_id"]
    return best


def per_case(rows: list[dict], cases: dict) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if r["case_id"] in cases:
            out[r["case_id"]].append(is_correct(r, cases[r["case_id"]]))
    return out


def summarize(rows: list[dict], cases: dict) -> dict:
    pc = per_case(rows, cases)
    first = {cid: v[0] for cid, v in pc.items()}
    n, k = len(first), sum(first.values())
    by_type: dict[str, list[bool]] = defaultdict(list)
    for cid, ok in first.items():
        by_type[cases[cid]["type"]].append(ok)
    trials = max((len(v) for v in pc.values()), default=0)
    pass_k = sum(all(v) for v in pc.values()) / n if n else 0.0
    answerable = [r for r in rows if cases.get(r["case_id"], {}).get("type") in ANSWERABLE]
    false_abst = sum(r["status"] == "abstain" for r in answerable) / len(answerable) if answerable else 0.0
    def mean(col):
        vals = [float(r[col]) for r in rows if r.get(col) not in ("", None)]
        return sum(vals) / len(vals) if vals else None
    lo, hi = wilson(k, n)
    return {
        "n_cases": n, "accuracy": k / n if n else 0.0, "ci95": (lo, hi),
        "by_type": {t: (sum(v), len(v)) for t, v in by_type.items()},
        f"pass^{trials}": pass_k, "false_abstention": false_abst,
        "invalid_or_error": sum(r["status"] in ("invalid", "error") for r in rows),
        "mean_input_tokens": mean("input_tokens"), "mean_output_tokens": mean("output_tokens"),
        "mean_latency_s": mean("latency_s"), "mean_cost_eur": mean("cost_eur"),
    }


def compare(rows_a: list[dict], rows_b: list[dict], cases: dict) -> dict:
    a = {c: v[0] for c, v in per_case(rows_a, cases).items()}
    b = {c: v[0] for c, v in per_case(rows_b, cases).items()}
    common = sorted(set(a) & set(b))
    return {
        "improved": [c for c in common if not a[c] and b[c]],
        "degraded": [c for c in common if a[c] and not b[c]],
        "unchanged_ok": sum(a[c] and b[c] for c in common),
        "unchanged_ko": sum(not a[c] and not b[c] for c in common),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--testset", type=Path, default=TESTSET)
    ap.add_argument("--compare", nargs=2, metavar=("LEVEL_A", "LEVEL_B"))
    args = ap.parse_args()

    cases = load_testset(args.testset)
    rows = list(csv.DictReader(args.results.open(encoding="utf-8")))
    latest = latest_runs(rows)
    selected = {key: [r for r in rows if r["run_id"] == rid] for key, rid in latest.items()}

    for (level, variant), rs in sorted(selected.items()):
        s = summarize(rs, cases)
        print(f"\n== {level} / {variant}  (run {latest[(level, variant)]})")
        print(f"accuracy {s['accuracy']:.1%}  CI95 [{s['ci95'][0]:.0%}, {s['ci95'][1]:.0%}]  on {s['n_cases']} cases")
        for t, (ok, tot) in sorted(s["by_type"].items()):
            print(f"  {t:<11} {ok}/{tot}")
        for key, val in s.items():
            if key.startswith("pass^"):
                print(f"{key} {val:.1%}")
        print(f"false abstention on answerable cases {s['false_abstention']:.1%}")
        print(f"invalid/error rows {s['invalid_or_error']}")
        print(f"tokens in/out {s['mean_input_tokens']} / {s['mean_output_tokens']}  latency {s['mean_latency_s']}s  cost {s['mean_cost_eur']} EUR")

    if args.compare:
        la, lb = args.compare
        ra = next(rs for (lv, _), rs in selected.items() if lv == la)
        rb = next(rs for (lv, _), rs in selected.items() if lv == lb)
        c = compare(ra, rb, cases)
        print(f"\n== {la} -> {lb}: improved {len(c['improved'])}, degraded {len(c['degraded'])}, "
              f"still correct {c['unchanged_ok']}, still wrong {c['unchanged_ko']}")
        print("improved:", ", ".join(c["improved"]) or "-")
        print("degraded:", ", ".join(c["degraded"]) or "-")


if __name__ == "__main__":
    main()
