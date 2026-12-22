# finagent — a financial-filings assistant, measured level by level

Generative AI course project (ECE Paris, ING5, Dr Issam Falih) — Saifeddine Sayah & Éloïse Henry.

An assistant that answers numeric questions about the annual reports (Form 10-K) of five
US companies, cites the exact passage and computes ratios. It is built in four levels and
every level is measured with the same protocol:

| Level | What changes | Status |
|---|---|---|
| N0 | LLM alone (gpt-6-luna), same system prompt, no documents, no tools | `levels/n0.py` |
| N1 | Hybrid RAG: hand-written BM25 + local embeddings (all-MiniLM-L6-v2), hand-written RRF fusion, 5 numbered passages, citations, abstention | `levels/n1.py` |
| N2 | Agent: hand-written ReAct loop, tools `search_filings`, `get_financial_fact`, `compute_ratio`, `export_note` (irreversible, human confirmation) | `agent.py` |
| N3 | Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) of the 50 fused candidates — the only change vs N2 | `levels/n3.py` |

## Results (40 test cases, gpt-6-luna)

| Level | Accuracy (95% CI) | pass^3 | Gold passages retrieved | Citations correct | Tokens in / out per request | Latency |
|---|---|---|---|---|---|---|
| N0 — LLM alone | 78% (62–88) | – | – | – | 251 / 192 | 2.4 s |
| N1 — hybrid RAG | 52% (37–67) | – | 40% | 79% | 1,014 / 112 | 1.8 s |
| N2 — agent + tools | 100% (91–100) | 98% | 83% | 83% | 2,159 / 147 | 3.6 s |
| N3 — + reranking | 98% (87–100) | 98% | 94% | 100% | 2,065 / 142 | 3.5 s |

Key findings: retrieval is the bottleneck of N1 (17 of its 19 errors are retrieval errors: the model
abstains when the right passage is missing, although N0 knew the answer); the agent fixes all of them,
mostly through the structured XBRL tool (75 of 120 runs did not search the reports at all); reranking
raises the share of retrieved gold passages from 83% to 94%, but on few cases. The only N2/N3 failure
(q34, 1 trial in 3) comes from the XBRL tool reaching filings older than the corpus.
Every number is recomputed by `python eval.py --table`.

Retrieval-only ablation (`python scripts/retrieval_ablation.py`, no LLM call), recall@5 of the gold figures on the 30 answerable cases:

| Retriever | No filter | Company + fiscal year filter |
|---|---|---|
| BM25 (hand-written) | 52% | 60% |
| Dense (all-MiniLM-L6-v2) | 27% | 30% |
| Hybrid RRF (N1, N2) | 40% | 63% |
| Hybrid RRF + cross-encoder reranking (N3) | 73% | 77% |


## Reproduce everything

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then fill in OPENAI_API_KEY and SEC_USER_AGENT
python scripts/download_edgar.py  # 10 reports + XBRL facts, frozen, checked against data/manifest.json
python scripts/validate_testset.py
python scripts/build_index.py     # chunks + embeddings (CPU, a few minutes)
python run.py --level 0
python run.py --level 1
python run.py --level 2 --trials 3
python run.py --level 3 --trials 3
python eval.py                    # recomputes every number in the report
python eval.py --compare N0 N1    # case by case: improved / degraded
python ask.py --level 2 "What was Nvidia's total revenue for fiscal year 2025?"   # demo
```

Offline smoke test (no key, no network): `FINAGENT_FAKE_LLM=1 python -m pytest -q`.

## Data

- **SEC EDGAR 10-K filings**: AAPL, MSFT, NVDA, NKE, KO, fiscal years 2024 and 2025
  (fiscal year = calendar year of the period end date). EDGAR filing content is free to access
  and reuse (SEC Webmaster FAQ). Automated access respects the SEC fair-access policy
  (≤ 10 requests/s, declared User-Agent).
- **SEC XBRL companyfacts** (data.sec.gov): structured figures from the same filings.
- Raw files are not committed; `data/manifest.json` records URL, date and SHA-256 of each file.

## Test set (`data/testset.jsonl`)

40 cases written **before level 1** and frozen (any later addition is dated and justified):
20 `in_docs`, 10 `multi_step`, 5 `no_answer`, 5 `ambiguous`. One JSON object per line:

| Field | Meaning |
|---|---|
| `id`, `type`, `question` | the request |
| `expected_value`, `unit`, `tolerance` | numeric answer (USD millions or percent), relative tolerance (default 1 %) |
| `expected_label` | categorical answer instead of a number (e.g. `yes` / `no`) |
| `gold` | passages containing the answer: `{"doc": "NKE_2025", "quote": "<exact text>"}` |
| `added_on` | date the case was written |

Gold passages are stored as **exact quotes, not chunk ids**, so recall@k stays valid if the
chunking changes. See `data/testset.example.jsonl`.

## Scoring (code only, no LLM judge)

The model must reply with a fixed JSON object (`status`, `value`, `unit`, `label`,
`citations`). `eval.py` then scores: answerable cases are correct when the value is within
tolerance; `no_answer` cases when the model abstains; `ambiguous` cases when it asks for
clarification. It also reports pass^k (all k trials correct), false abstentions, tokens,
latency, cost, a 95 % interval, and the number of cases improved / degraded between levels.

`results/results.csv` has one row per trial with run id, date, git commit, seed, model,
temperature and prompt version.

## Design decisions (from the course)

- Same model and system prompt at every level; higher levels only add context or tools
  (one change at a time).
- With 40 cases, the 95 % interval at 80 % accuracy is about ±12 points: small differences
  between levels are reported case by case, not as wins.
- Errors are classified as **retrieval errors** (gold passage not retrieved) or **generation
  errors** (passage retrieved, wrong answer).
- Financial tables are chunked one row per chunk with headers repeated; arithmetic is done
  by a Python tool, not by the LLM.
- The irreversible action is gated in code (human confirmation + idempotency key), never by
  a rule in the prompt.

## Use of AI assistants

Declared in the report (what for, where). The initial repository skeleton was drafted with
Claude and reviewed by the team.


## Demo video
[Watch the demo video](https://drive.google.com/file/d/12bJv_AQfmJtK-MXzB6IcFyCHdVv-5nch/view?usp=sharing) https://drive.google.com/file/d/12bJv_AQfmJtK-MXzB6IcFyCHdVv-5nch/view?usp=drive_link
