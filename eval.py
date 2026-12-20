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
CHUNKS = ROOT / "data" / "index" / "chunks.jsonl"


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def load_chunk_texts() -> dict[str, dict]:
    if not CHUNKS.exists():
        return {}
    return {c["id"]: c for c in (json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip())}


def gold_hit(gold: dict, chunk: dict) -> bool:
    """A gold passage is {"ticker"|"doc": ..., "contains"|"quote": "<exact text>"}."""
    if "doc" in gold and chunk["doc"] != gold["doc"]:
        return False
    if "ticker" in gold and chunk["ticker"] != gold["ticker"]:
        return False
    needle = gold.get("contains") or gold.get("quote") or ""
    return bool(needle) and _norm(needle) in _norm(chunk["text"])


def retrieval_scores(row: dict, case: dict, chunks: dict) -> tuple[float | None, bool | None]:
    """(recall over the gold passages, citations correct) for one row; None when not applicable."""
    gold = case.get("gold") or []
    retrieved = [chunks[i] for i in json.loads(row.get("retrieved") or "[]") if i in chunks]
    if not gold or not retrieved:
        return None, None
    recall = sum(any(gold_hit(g, c) for c in retrieved) for g in gold) / len(gold)
    cites = json.loads(row.get("citations") or "[]")
    if row["status"] != "answered":
        return recall, None
    cited = [retrieved[n - 1] for n in cites if 1 <= n <= len(retrieved)]
    ok = bool(cited) and len(cited) == len(cites) and any(gold_hit(g, c) for g in gold for c in cited)
    return recall, ok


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


def summarize(rows: list[dict], cases: dict, chunks: dict | None = None) -> dict:
    pc = per_case(rows, cases)
    recalls, cites = [], []
    for r in rows:
        if r["trial"] not in ("0", 0) or r["case_id"] not in cases:
            continue
        rec, cit = retrieval_scores(r, cases[r["case_id"]], chunks or {})
        if rec is not None:
            recalls.append(rec)
        if cit is not None:
            cites.append(cit)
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
        "recall_gold": sum(recalls) / len(recalls) if recalls else None,
        "citations_correct": sum(cites) / len(cites) if cites else None, "n_cited": len(cites),
        "blocked_actions": sum(int(r.get("blocked_actions") or 0) for r in rows),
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
    ap.add_argument("--results", type=Path, nargs="+",
                    default=sorted(RESULTS.parent.glob("results*.csv")),
                    help="default: results/results.csv plus results/results_*.csv (parallel runs)")
    ap.add_argument("--testset", type=Path, default=TESTSET)
    ap.add_argument("--compare", nargs=2, metavar=("LEVEL_A", "LEVEL_B"))
    ap.add_argument("--table", action="store_true", help="print the N0-N3 table in Markdown")
    ap.add_argument("--errors", metavar="LEVEL", help="list the failed cases of a level")
    args = ap.parse_args()

    cases = load_testset(args.testset)
    chunks = load_chunk_texts()
    rows = [r for path in args.results for r in csv.DictReader(path.open(encoding="utf-8"))]
    latest = latest_runs(rows)
    selected = {key: [r for r in rows if r["run_id"] == rid] for key, rid in latest.items()}

    for (level, variant), rs in sorted(selected.items()):
        s = summarize(rs, cases, chunks)
        print(f"\n== {level} / {variant}  (run {latest[(level, variant)]})")
        print(f"accuracy {s['accuracy']:.1%}  CI95 [{s['ci95'][0]:.0%}, {s['ci95'][1]:.0%}]  on {s['n_cases']} cases")
        for t, (ok, tot) in sorted(s["by_type"].items()):
            print(f"  {t:<11} {ok}/{tot}")
        for key, val in s.items():
            if key.startswith("pass^"):
                print(f"{key} {val:.1%}")
        print(f"false abstention on answerable cases {s['false_abstention']:.1%}")
        if s["recall_gold"] is not None:
            print(f"recall of gold passages (top-5 per search) {s['recall_gold']:.1%}")
        if s["citations_correct"] is not None:
            print(f"citations correct {s['citations_correct']:.1%} of {s['n_cited']} answered cases")
        print(f"blocked irreversible actions {s['blocked_actions']}")
        print(f"invalid/error rows {s['invalid_or_error']}")
        print(f"tokens in/out {s['mean_input_tokens']} / {s['mean_output_tokens']}  latency {s['mean_latency_s']}s  cost {s['mean_cost_eur']} EUR")

    if args.table:
        print("\n| Level | Accuracy (CI95) | in_docs | multi_step | no_answer | ambiguous | pass^k | Recall gold | Citations ok | Tokens in/out | Latency s | LLM calls |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (level, variant), rs in sorted(selected.items()):
            s_ = summarize(rs, cases, chunks)
            bt = s_["by_type"]
            pk = next((f"{v:.0%}" for k, v in s_.items() if k.startswith("pass^") and k != "pass^1"), "-")
            f = lambda x: "-" if x is None else f"{x:.0%}"
            calls = [float(r["n_llm_calls"]) for r in rs if r.get("n_llm_calls")]
            print(f"| {level} | {s_['accuracy']:.0%} ({s_['ci95'][0]:.0%}-{s_['ci95'][1]:.0%}) | "
                  + " | ".join(f"{bt.get(t, (0, 0))[0]}/{bt.get(t, (0, 0))[1]}" for t in ("in_docs", "multi_step", "no_answer", "ambiguous"))
                  + f" | {pk} | {f(s_['recall_gold'])} | {f(s_['citations_correct'])} | "
                  + f"{s_['mean_input_tokens']:.0f}/{s_['mean_output_tokens']:.0f} | {s_['mean_latency_s']:.1f} | "
                  + f"{sum(calls) / len(calls):.1f} |")

    if args.errors:
        rs = next(rs for (lv, _), rs in selected.items() if lv == args.errors)
        print(f"\n== Errors of {args.errors} (first trial). retrieval = gold passage not retrieved; generation = retrieved but wrong answer")
        for r in rs:
            c = cases.get(r["case_id"])
            if not c or r["trial"] not in ("0", 0) or is_correct(r, c):
                continue
            rec, _ = retrieval_scores(r, c, chunks)
            kind = ("behaviour" if c["type"] in ("no_answer", "ambiguous") else
                    "no retrieval" if rec is None else "retrieval" if rec < 1 else "generation")
            exp = c.get("expected_value") if c.get("expected_value") is not None else c.get("expected_label") or c["type"]
            print(f"- {r['case_id']} [{c['type']}, {kind}] expected {exp} | got {r['status']} {r['value'] or r['label'] or ''} | {r['answer'][:140]}")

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
