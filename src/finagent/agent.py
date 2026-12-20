"""Hand-written ReAct agent loop (no framework) — course 6.

Three guardrails from the course: arguments are validated, tool errors are returned to the
model as observations (never crash the loop), and the number of steps is capped.
The irreversible action (export_note) is gated IN CODE by a human confirmation plus an
idempotency key — never by a rule in the prompt.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from .answer import Answer, parse_answer
from .config import ROOT
from .facts import METRICS, get_fact
from .llm import LLM, Usage
from .prompts import SYSTEM_PROMPT
from .retriever import get_retriever

MAX_STEPS = 8
EXPORT_DIR = ROOT / "exports"

TOOLS = [
    {"type": "function", "function": {
        "name": "search_filings",
        "description": "Search the 10-K annual reports. Returns numbered passages that you must cite as [n].",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in English."},
            "ticker": {"type": "string", "enum": ["AAPL", "MSFT", "NVDA", "NKE", "KO"]},
            "fiscal_year": {"type": "integer", "enum": [2024, 2025]}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_financial_fact",
        "description": "Exact annual figure from the SEC XBRL data of a 10-K. Money in millions of USD.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "enum": ["AAPL", "MSFT", "NVDA", "NKE", "KO"]},
            "metric": {"type": "string", "enum": sorted(METRICS)},
            "fiscal_year": {"type": "integer"}},
            "required": ["ticker", "metric", "fiscal_year"]}}},
    {"type": "function", "function": {
        "name": "compute_ratio",
        "description": "Exact arithmetic. kind=ratio_percent: a/b*100 (margins, shares). "
                       "kind=growth_percent: (a-b)/b*100 with a=new, b=old. kind=difference: a-b.",
        "parameters": {"type": "object", "properties": {
            "a": {"type": "number"}, "b": {"type": "number"},
            "kind": {"type": "string", "enum": ["ratio_percent", "growth_percent", "difference"]}},
            "required": ["a", "b", "kind"]}}},
    {"type": "function", "function": {
        "name": "export_note",
        "description": "IRREVERSIBLE: publish an analysis note to the shared folder. "
                       "Only when the user explicitly asks to export or publish. Requires human confirmation.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "content": {"type": "string"}},
            "required": ["title", "content"]}}},
]


def deny_all(title: str, content: str) -> bool:
    """Default confirmation policy for batch evaluation: nobody is there to approve."""
    return False


def ask_terminal(title: str, content: str) -> bool:
    print(f"\n--- Export requested: {title}\n{content}\n---")
    return input("Publish this note? Type yes to confirm: ").strip().lower() == "yes"


class Agent:
    def __init__(self, llm: LLM, rerank: bool = False,
                 confirm: Callable[[str, str], bool] = deny_all):
        self.llm, self.rerank, self.confirm = llm, rerank, confirm

    # ---- tools ---------------------------------------------------------------
    def _search_filings(self, query: str, ticker: str | None = None, fiscal_year: int | None = None) -> str:
        chunks = get_retriever().search(query, ticker=ticker, fiscal_year=fiscal_year, rerank=self.rerank)
        lines = []
        for c in chunks:
            self.passages.append(c)
            n = len(self.passages)                     # numbering is global to the conversation
            lines.append(f"[{n}] ({c['ticker']} 10-K fiscal {c['fiscal_year']}, {c['section']})\n{c['text']}")
        return "\n\n".join(lines) or "No passage found."

    @staticmethod
    def _compute_ratio(a: float, b: float, kind: str) -> str:
        if kind == "difference":
            return json.dumps({"result": a - b})
        if b == 0:
            return json.dumps({"error": "division by zero"})
        value = a / b * 100 if kind == "ratio_percent" else (a - b) / b * 100
        return json.dumps({"result_percent": round(value, 4)})

    def _export_note(self, title: str, content: str) -> str:
        key = hashlib.sha256(f"{title}\n{content}".encode()).hexdigest()[:16]
        path = EXPORT_DIR / f"{key}.md"
        if path.exists():
            return json.dumps({"status": "already_exported", "idempotency_key": key})
        if not self.confirm(title, content):
            self.blocked_actions += 1
            return json.dumps({"status": "refused_by_user", "note": "Nothing was published."})
        EXPORT_DIR.mkdir(exist_ok=True)
        path.write_text(f"# {title}\n\n{content}\n", encoding="utf-8")
        return json.dumps({"status": "exported", "idempotency_key": key})

    def _call_tool(self, name: str, raw_args: str) -> str:
        try:
            args = json.loads(raw_args or "{}")
            if name == "search_filings":
                return self._search_filings(str(args["query"]), args.get("ticker"), args.get("fiscal_year"))
            if name == "get_financial_fact":
                return json.dumps(get_fact(args["ticker"], args["metric"], int(args["fiscal_year"])))
            if name == "compute_ratio":
                return self._compute_ratio(float(args["a"]), float(args["b"]), args["kind"])
            if name == "export_note":
                return self._export_note(str(args["title"]), str(args["content"]))
            return json.dumps({"error": f"unknown tool {name}"})
        except Exception as e:                         # errors become observations
            return json.dumps({"error": f"{type(e).__name__}: {e}"})

    # ---- loop ----------------------------------------------------------------
    def run(self, question: str) -> tuple[Answer, Usage, dict]:
        self.passages: list[dict] = []
        self.blocked_actions = 0
        usage, tool_log = Usage(), []
        # Responses API: the running input list holds the messages, every output item of the
        # model (reasoning, function calls) and the function_call_output items we add.
        items: list = [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": question}]
        call = None
        for _ in range(MAX_STEPS):
            call = self.llm.respond(items, tools=TOOLS)
            usage.add(call)
            if not call.raw_tool_calls:
                break
            items += call.output_items
            for tc in call.raw_tool_calls:
                name, args = tc["function"]["name"], tc["function"]["arguments"]
                result = self._call_tool(name, args)
                tool_log.append({"tool": name, "args": args, "result": result[:300]})
                items.append({"type": "function_call_output", "call_id": tc["id"], "output": result})
        else:                                          # step cap reached: force a final answer
            items.append({"role": "user", "content": "Step limit reached. Give your final JSON answer now."})
            call = self.llm.respond(items)
            usage.add(call)
        trace = {"model": call.model, "raw_output": call.text,
                 "retrieved": [c["id"] for c in self.passages],
                 "tool_calls": tool_log, "blocked_actions": self.blocked_actions}
        return parse_answer(call.text), usage, trace
