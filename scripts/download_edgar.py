"""Download the corpus once from SEC EDGAR and freeze it.

For each company in config.COMPANIES and each fiscal year in config.FISCAL_YEARS:
- the 10-K primary document (inline XBRL HTML) -> data/raw/10k/<TICKER>_<FY>.htm
- the XBRL "companyfacts" JSON (structured figures) -> data/raw/facts/<TICKER>.json
and writes data/manifest.json (URLs, dates, SHA-256) — the manifest is committed, so the
corpus can be checked and re-downloaded identically.

SEC fair access: max 10 requests/second and a declared User-Agent (SEC_USER_AGENT in .env).
EDGAR filing content is free to access and reuse (SEC Webmaster FAQ).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from finagent.config import COMPANIES, DATA_DIR, FISCAL_YEARS, RAW_DIR, SEC_USER_AGENT  # noqa: E402

PAUSE_S = 0.25  # 4 requests/second, well under the 10/s limit


def get(url: str) -> bytes:
    if not SEC_USER_AGENT or "example.com" in SEC_USER_AGENT:
        sys.exit("Set SEC_USER_AGENT in .env to your name and real email (SEC requirement).")
    r = requests.get(url, headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"},
                     timeout=60)
    r.raise_for_status()
    time.sleep(PAUSE_S)
    return r.content


def main() -> None:
    (RAW_DIR / "10k").mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "facts").mkdir(parents=True, exist_ok=True)
    manifest = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "fiscal_year_rule": "calendar year of reportDate", "documents": [], "facts": []}

    for ticker, cik in COMPANIES.items():
        subs = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik}.json"))
        recent = subs["filings"]["recent"]
        found = {}
        for form, acc, report_date, doc, filed in zip(recent["form"], recent["accessionNumber"],
                                                      recent["reportDate"], recent["primaryDocument"],
                                                      recent["filingDate"]):
            fy = int(report_date[:4]) if report_date else None
            if form == "10-K" and fy in FISCAL_YEARS and fy not in found:  # most recent first
                found[fy] = (acc, report_date, doc, filed)
        for fy in FISCAL_YEARS:
            if fy not in found:
                print(f"!! {ticker} FY{fy}: no 10-K found")
                continue
            acc, report_date, doc, filed = found[fy]
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"
            content = get(url)
            out = RAW_DIR / "10k" / f"{ticker}_{fy}.htm"
            out.write_bytes(content)
            manifest["documents"].append({
                "doc": f"{ticker}_{fy}", "ticker": ticker, "fiscal_year": fy, "period_end": report_date,
                "filed": filed, "accession": acc, "url": url, "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest()})
            print(f"{ticker} FY{fy}: {len(content)/1e6:.1f} MB  (period end {report_date})")

        facts = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
        (RAW_DIR / "facts" / f"{ticker}.json").write_bytes(facts)
        manifest["facts"].append({"ticker": ticker, "bytes": len(facts),
                                  "sha256": hashlib.sha256(facts).hexdigest()})

    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n{len(manifest['documents'])} reports. Manifest: data/manifest.json")


if __name__ == "__main__":
    main()
