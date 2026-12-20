"""Run one level on the test set and append one row per trial to results/results.csv.

Examples:
    python run.py --level 0                 # every case, 1 trial
    python run.py --level 0 --trials 3      # pass^3
    python run.py --level 0 --cases q01 q02 # a few cases while debugging
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from finagent.config import RESULTS_PATH, TESTSET_PATH, LLMSettings  # noqa: E402
from finagent.llm import LLM  # noqa: E402
from finagent.prompts import PROMPT_VERSION  # noqa: E402

FIELDS = [
    "run_id", "timestamp_utc", "git_commit", "level", "variant", "case_id", "case_type",
    "trial", "seed", "model", "temperature", "prompt_version",
    "status", "value", "unit", "label", "citations", "answer",
    "retrieved", "tool_calls", "blocked_actions", "n_llm_calls",
    "input_tokens", "output_tokens", "latency_s", "cost_eur", "error",
]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def load_cases(path: Path, only: list[str] | None) -> list[dict]:
    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [c for c in cases if not only or c["id"] in only]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--variant", default="base", help="name of a variant of the level")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="base seed, recorded per trial")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--testset", type=Path, default=TESTSET_PATH)
    ap.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = ap.parse_args()

    level = importlib.import_module(f"finagent.levels.n{args.level}")
    settings = LLMSettings()
    llm = LLM(settings)
    cases = load_cases(args.testset, args.cases)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4]
    commit = git_commit()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists() or args.out.stat().st_size == 0
    with args.out.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for case in cases:
            for trial in range(args.trials):
                row = {"run_id": run_id, "git_commit": commit, "level": level.NAME,
                       "variant": args.variant, "case_id": case["id"], "case_type": case["type"],
                       "trial": trial, "seed": args.seed + trial, "model": settings.model,
                       "temperature": settings.temperature, "prompt_version": PROMPT_VERSION,
                       "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                try:
                    ans, usage, trace = level.run(case["question"], llm)
                    row.update({
                        "status": ans.status, "value": ans.value, "unit": ans.unit,
                        "label": ans.label, "citations": json.dumps(ans.citations),
                        "answer": ans.answer, "retrieved": json.dumps(trace.get("retrieved", [])),
                        "tool_calls": json.dumps(trace.get("tool_calls", []), ensure_ascii=False),
                        "blocked_actions": trace.get("blocked_actions", 0),
                        "n_llm_calls": usage.calls, "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "latency_s": round(usage.latency_s, 3),
                        "cost_eur": usage.cost_eur(settings), "model": trace.get("model", settings.model),
                        "error": ans.parse_error or "",
                    })
                except Exception as e:  # one failing case must not stop the run
                    row.update({"status": "error", "error": f"{type(e).__name__}: {e}"})
                w.writerow(row)
                f.flush()
                print(f"{row['case_id']} t{trial}: {row['status']} {row.get('value')}")
    print(f"\nrun_id = {run_id}  ->  {args.out}")


if __name__ == "__main__":
    main()
