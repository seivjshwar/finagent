"""Structured figures from SEC XBRL companyfacts (data/raw/facts/<TICKER>.json)."""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache

from .config import RAW_DIR

# Friendly metric name -> us-gaap concepts to try, in order.
METRICS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "research_and_development": ["ResearchAndDevelopmentExpense"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": ["StockholdersEquity"],
    "cash_and_equivalents": ["CashAndCashEquivalentsAtCarryingValue"],
    "diluted_eps": ["EarningsPerShareDiluted"],
}


@lru_cache(maxsize=8)
def _facts(ticker: str) -> dict:
    return json.loads((RAW_DIR / "facts" / f"{ticker.upper()}.json").read_text())


def _d(s: str) -> date:
    return date.fromisoformat(s)


def get_fact(ticker: str, metric: str, fiscal_year: int) -> dict:
    """Annual value whose period ends in `fiscal_year` (calendar year of the period end),
    taken from a 10-K, latest filing first. Money in millions of USD."""
    if metric not in METRICS:
        return {"error": f"unknown metric {metric!r}; choose one of {sorted(METRICS)}"}
    gaap = _facts(ticker)["facts"].get("us-gaap", {})
    for concept in METRICS[metric]:
        if concept not in gaap:
            continue
        for unit, values in gaap[concept]["units"].items():
            hits = []
            for v in values:
                if v.get("form") != "10-K" or _d(v["end"]).year != int(fiscal_year):
                    continue
                if "start" in v and (_d(v["end"]) - _d(v["start"])).days < 330:
                    continue                       # quarterly value, not annual
                hits.append(v)
            if not hits:
                continue
            best = max(hits, key=lambda v: (v.get("filed", ""), v["end"]))
            value = best["val"] / 1e6 if unit == "USD" else best["val"]
            return {"ticker": ticker.upper(), "metric": metric, "fiscal_year": int(fiscal_year),
                    "value": round(value, 3), "unit": "USD_millions" if unit == "USD" else unit,
                    "period_end": best["end"], "concept": concept, "accession": best.get("accn")}
    return {"error": f"no annual 10-K value for {metric} of {ticker} in fiscal {fiscal_year}"}
