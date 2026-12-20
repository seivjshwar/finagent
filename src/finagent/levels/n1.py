"""Level 1 — hybrid RAG: BM25 + embeddings fused by RRF, 5 numbered passages, citations.
Same system prompt as N0; the passages are added to the user message."""
from __future__ import annotations

from ..answer import Answer, parse_answer
from ..llm import LLM, Usage
from ..prompts import SYSTEM_PROMPT
from ..retriever import get_retriever

NAME = "N1"
RERANK = False


def format_passages(chunks: list[dict], start: int = 1) -> str:
    return "\n\n".join(f"[{start + i}] ({c['ticker']} 10-K fiscal {c['fiscal_year']}, {c['section']})\n{c['text']}"
                       for i, c in enumerate(chunks))


def run(question: str, llm: LLM) -> tuple[Answer, Usage, dict]:
    usage = Usage()
    passages = get_retriever().search(question, rerank=RERANK)
    user = (f"Documents:\n\n{format_passages(passages)}\n\n"
            f"Question: {question}")
    call = llm.chat([{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": user}])
    usage.add(call)
    trace = {"model": call.model, "raw_output": call.text,
             "retrieved": [c["id"] for c in passages], "tool_calls": []}
    return parse_answer(call.text), usage, trace
