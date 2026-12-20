"""Retrieval-only ablation (no LLM call): recall@5 of the gold figures for each retriever.

Isolates the retrieval component that changes between levels: BM25 alone, dense alone,
hybrid RRF (N1/N2) and hybrid RRF + cross-encoder reranking (N3), on the 30 answerable cases,
with and without the company/fiscal-year filter the agent can pass to search_filings.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from finagent.retriever import CANDIDATES, KEEP, _reranker, embed, get_retriever  # noqa: E402
from finagent.rrf import rrf  # noqa: E402
from eval import gold_hit, load_testset  # noqa: E402

cases = [c for c in load_testset(ROOT / "data" / "testset.jsonl").values() if c.get("gold")]
R = get_retriever()


def rankings(question, allowed):
    sims = R.emb @ embed([question])[0]
    if allowed is not None:
        m = np.full(len(R.chunks), -np.inf, dtype=np.float32)
        idx = np.fromiter(allowed, dtype=int)
        m[idx] = sims[idx]
        sims = m
    dense = [int(i) for i in np.argsort(-sims)[:CANDIDATES] if np.isfinite(sims[i])]
    sparse = R.bm25.top(question, CANDIDATES, allowed)
    fused = rrf([dense, sparse])[:CANDIDATES]
    scores = _reranker().predict([(question, R.chunks[i]["text"]) for i in fused])
    reranked = [fused[j] for j in sorted(range(len(fused)), key=lambda j: -float(scores[j]))]
    return {"BM25": sparse, "dense": dense, "hybrid RRF (N1, N2)": fused, "hybrid + rerank (N3)": reranked}


def recall(case, ids):
    got = [R.chunks[i] for i in ids[:KEEP]]
    return sum(any(gold_hit(g, c) for c in got) for g in case["gold"]) / len(case["gold"])


rows = {}
for filtered in (False, True):
    for c in cases:
        allowed = R._allowed(c["company"], c["fiscal_year"]) if filtered else None
        for name, ids in rankings(c["question"], allowed).items():
            rows.setdefault((name, filtered), []).append(recall(c, ids))

print(f"Recall@{KEEP} of the gold figures over {len(cases)} answerable cases\n")
print("| Retriever | No filter | Company + fiscal year filter |")
print("|---|---|---|")
for name in ["BM25", "dense", "hybrid RRF (N1, N2)", "hybrid + rerank (N3)"]:
    a, b = rows[(name, False)], rows[(name, True)]
    print(f"| {name} | {sum(a) / len(a):.0%} | {sum(b) / len(b):.0%} |")
out = ROOT / "results" / "retrieval_ablation.json"
out.write_text(json.dumps({f"{k[0]}|{'filter' if k[1] else 'nofilter'}": sum(v) / len(v) for k, v in rows.items()}, indent=2))
print(f"\n-> {out}")
