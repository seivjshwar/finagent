"""Level 0 — the LLM alone: same system prompt, no documents, no tools. The baseline."""
from __future__ import annotations

from ..answer import Answer, parse_answer
from ..llm import LLM, Usage
from ..prompts import SYSTEM_PROMPT

NAME = "N0"


def run(question: str, llm: LLM) -> tuple[Answer, Usage, dict]:
    usage = Usage()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    call = llm.chat(messages)
    usage.add(call)
    answer = parse_answer(call.text)
    trace = {"model": call.model, "raw_output": call.text, "retrieved": [], "tool_calls": []}
    return answer, usage, trace
