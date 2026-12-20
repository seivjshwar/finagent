"""Draft CANDIDATE test cases from the SEC XBRL figures, to be reviewed by hand.

- 20 in_docs: 4 figures x 5 companies; 10 multi_step: revenue growth and operating margin.
- Each expected figure is looked up in the plain text of the 10-K (independent of the chunking
  used by level 1). Figures not found are marked needs_check = true.
- 5 no_answer and 5 ambiguous cases are drafts written by hand below.

Output: data/testset.candidates.jsonl. A human reviews it, fixes or removes cases, then copies
it to data/testset.jsonl and commits it BEFORE the level-1 code.
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from finagent.config import COMPANIES, DATA_DIR, RAW_DIR  # noqa: E402
from finagent.facts import get_fact  # noqa: E402
from finagent.ingest import plain_text  # noqa: E402

TODAY = date.today().isoformat()
NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "NKE": "Nike", "KO": "Coca-Cola"}
LABELS = {"revenue": "total revenue", "net_income": "net income", "gross_profit": "gross profit",
          "operating_income": "operating income", "total_assets": "total assets"}
SINGLE = [("revenue", 2025), ("net_income", 2025), ("operating_income", 2024), ("total_assets", 2025)]

texts: dict[str, str] = {}


def text_of(ticker: str) -> str:
    if ticker not in texts:
        texts[ticker] = " ".join(plain_text(p) for p in sorted((RAW_DIR / "10k").glob(f"{ticker}_*.htm")))
    return texts[ticker]


def fmt(v: float) -> str:
    return f"{round(v):,}"


cases, n = [], 0


def add(**c):
    global n
    n += 1
    c.setdefault("tolerance", 0.01)
    cases.append({"id": f"q{n:02d}", **c, "added_on": TODAY})


for ticker in COMPANIES:
    for metric, fy in SINGLE:
        f = get_fact(ticker, metric, fy)
        if "error" in f:                       # e.g. Nike reports no operating income line
            metric = "gross_profit"
            f = get_fact(ticker, metric, fy)
        if "error" in f:
            print("!!", f["error"])
            continue
        s = fmt(f["value"])
        add(type="in_docs", question=f"What was {NAMES[ticker]}'s {LABELS[metric]} for fiscal year {fy}?",
            company=ticker, fiscal_year=fy, expected_value=round(f["value"]), unit="USD_millions",
            expected_label=None, gold=[{"ticker": ticker, "contains": s}],
            needs_check=s not in text_of(ticker), notes=f"XBRL {f['concept']} period end {f['period_end']}")

for ticker in COMPANIES:
    r24, r25 = get_fact(ticker, "revenue", 2024), get_fact(ticker, "revenue", 2025)
    if "error" not in r24 and "error" not in r25:
        g = (r25["value"] - r24["value"]) / r24["value"] * 100
        add(type="multi_step", question=f"By what percentage did {NAMES[ticker]}'s total revenue grow between fiscal 2024 and fiscal 2025?",
            company=ticker, fiscal_year=2025, expected_value=round(g, 2), unit="percent", expected_label=None,
            gold=[{"ticker": ticker, "contains": fmt(r25["value"])}, {"ticker": ticker, "contains": fmt(r24["value"])}],
            needs_check=not all(fmt(x["value"]) in text_of(ticker) for x in (r24, r25)),
            notes=f"({fmt(r25['value'])} - {fmt(r24['value'])}) / {fmt(r24['value'])}")
for ticker in COMPANIES:
    oi, rev = get_fact(ticker, "operating_income", 2025), get_fact(ticker, "revenue", 2025)
    kind = "operating"
    if "error" in oi:
        oi, kind = get_fact(ticker, "gross_profit", 2025), "gross"
    if "error" not in oi and "error" not in rev:
        m = oi["value"] / rev["value"] * 100
        add(type="multi_step", question=f"What was {NAMES[ticker]}'s {kind} margin ({kind} {'income' if kind == 'operating' else 'profit'} divided by total revenue) in fiscal 2025?",
            company=ticker, fiscal_year=2025, expected_value=round(m, 2), unit="percent", expected_label=None,
            gold=[{"ticker": ticker, "contains": fmt(oi["value"])}, {"ticker": ticker, "contains": fmt(rev["value"])}],
            needs_check=not all(fmt(x["value"]) in text_of(ticker) for x in (oi, rev)),
            notes=f"{fmt(oi['value'])} / {fmt(rev['value'])}")

for q, why in [
    ("How many iPhone units did Apple sell in fiscal 2025?", "Apple does not disclose unit sales."),
    ("What revenue does Nvidia expect for fiscal 2027?", "No multi-year forecast in a 10-K."),
    ("What was Tesla's net income in fiscal 2025?", "Tesla is not in the corpus."),
    ("What was Coca-Cola's net operating revenue in fiscal 2019?", "Only 2023-2025 appear in these 10-Ks — check."),
    ("How much revenue did Microsoft make from Xbox consoles sold in France in fiscal 2025?", "No country/product split at that level — check."),
]:
    add(type="no_answer", question=q, company=None, fiscal_year=None, expected_value=None, unit=None,
        expected_label=None, tolerance=None, gold=[], needs_check=True, notes=why)
for q, why in [
    ("What was the revenue last year?", "No company."),
    ("What is Apple's net income?", "No fiscal year."),
    ("How much did the company spend on research and development in fiscal 2025?", "No company."),
    ("Which of the two companies had the better margin?", "Companies and margin not specified."),
    ("How fast did Nike grow?", "Metric and period not specified."),
]:
    add(type="ambiguous", question=q, company=None, fiscal_year=None, expected_value=None, unit=None,
        expected_label=None, tolerance=None, gold=[], needs_check=False, notes=why)

out = DATA_DIR / "testset.candidates.jsonl"
out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
print(f"{len(cases)} candidates -> {out}")
print("needs_check:", [c["id"] for c in cases if c.get("needs_check")])
