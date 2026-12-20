"""Parse the model's JSON reply into a fixed structure that eval.py can score with code."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

VALID_STATUS = {"answered", "abstain", "clarify"}


@dataclass
class Answer:
    status: str = "invalid"          # answered | abstain | clarify | invalid
    answer: str = ""
    value: float | None = None
    unit: str | None = None
    label: str | None = None
    citations: list[int] = field(default_factory=list)
    parse_error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _to_number(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_answer(text: str) -> Answer:
    """Robust to code fences and extra text around the JSON object."""
    m = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not m:
        return Answer(answer=text or "", parse_error="no JSON object found")
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return Answer(answer=text, parse_error=f"invalid JSON: {e}")
    status = str(d.get("status", "")).strip().lower()
    cites = []
    for c in d.get("citations") or []:
        n = _to_number(c)
        if n is not None:
            cites.append(int(n))
    label = d.get("label")
    return Answer(
        status=status if status in VALID_STATUS else "invalid",
        answer=str(d.get("answer", "")),
        value=_to_number(d.get("value")),
        unit=d.get("unit"),
        label=str(label).strip().lower() if label not in (None, "") else None,
        citations=cites,
        parse_error=None if status in VALID_STATUS else f"unknown status {status!r}",
    )
