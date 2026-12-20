"""Check data/testset.jsonl before freezing it: counts per type, required fields, unique ids.

The subject requires at least 20 in_docs, 10 multi_step, 5 no_answer and 5 ambiguous cases,
written BEFORE level 1. Run this, then commit the file with a dated message.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[1] / "data" / "testset.jsonl"
MINIMUM = {"in_docs": 20, "multi_step": 10, "no_answer": 5, "ambiguous": 5}
REQUIRED = ["id", "type", "question", "added_on"]

errors: list[str] = []
cases = []
for i, line in enumerate(PATH.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    try:
        c = json.loads(line)
    except json.JSONDecodeError as e:
        errors.append(f"line {i}: invalid JSON ({e})")
        continue
    cases.append(c)
    for f in REQUIRED:
        if not c.get(f):
            errors.append(f"{c.get('id', f'line {i}')}: missing {f}")
    t = c.get("type")
    if t not in MINIMUM:
        errors.append(f"{c.get('id')}: unknown type {t!r}")
    if t in ("in_docs", "multi_step"):
        if c.get("expected_value") is None and c.get("expected_label") is None:
            errors.append(f"{c['id']}: needs expected_value or expected_label")
        if not c.get("gold"):
            errors.append(f"{c['id']}: needs at least one gold passage")
        if c.get("needs_check"):
            errors.append(f"{c['id']}: needs_check is still true (verify in the 10-K, then set it to false)")
        if "EXAMPLE" in (c.get("notes") or "") or "<" in json.dumps(c.get("gold")):
            errors.append(f"{c['id']}: still contains example placeholders")

ids = Counter(c.get("id") for c in cases)
errors += [f"duplicate id {k}" for k, v in ids.items() if v > 1]
counts = Counter(c.get("type") for c in cases)
for t, m in MINIMUM.items():
    flag = "ok" if counts[t] >= m else f"MISSING {m - counts[t]}"
    print(f"{t:<11} {counts[t]:>3} / {m}  {flag}")
    if counts[t] < m:
        errors.append(f"not enough {t} cases")

print(f"total {len(cases)}")
if errors:
    print("\n".join(["", "Problems:"] + [f"- {e}" for e in errors]))
    sys.exit(1)
print("Test set is valid. Commit it now, before any level-1 code.")
