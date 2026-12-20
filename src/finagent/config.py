"""Central configuration. Everything that can change a number in the report lives here or in .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TESTSET_PATH = DATA_DIR / "testset.jsonl"
RESULTS_PATH = ROOT / "results" / "results.csv"

# Corpus: 5 companies x 2 fiscal years = 10 annual reports (10-K).
# Fiscal year = calendar year of the period end date ("reportDate" on EDGAR);
# this matches how these five companies name their fiscal years.
COMPANIES = {
    "AAPL": "0000320193",  # Apple
    "MSFT": "0000789019",  # Microsoft
    "NVDA": "0001045810",  # Nvidia
    "NKE": "0000320187",   # Nike
    "KO": "0000021344",    # Coca-Cola
}
FISCAL_YEARS = [2024, 2025]
COMPANY_NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA",
                 "NKE": "Nike", "KO": "Coca-Cola"}


def _float_or_none(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class LLMSettings:
    model: str = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    temperature: float | None = _float_or_none("OPENAI_TEMPERATURE")
    max_output_tokens: int = 4000
    price_in_eur_per_mtok: float | None = _float_or_none("PRICE_INPUT_EUR_PER_MTOK")
    price_out_eur_per_mtok: float | None = _float_or_none("PRICE_OUTPUT_EUR_PER_MTOK")
    fake: bool = os.getenv("FINAGENT_FAKE_LLM", "0") == "1"


SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")
