"""Thin wrapper around the OpenAI API that records tokens, latency and cost for every call.

Course 6 (traces): every call logs its inputs, outputs, tokens, latency, cost and versions,
so that each number in the report can be recomputed from results.csv.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .config import LLMSettings


@dataclass
class LLMCall:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    raw_tool_calls: list = field(default_factory=list)
    output_items: list = field(default_factory=list)


@dataclass
class Usage:
    """Accumulates usage over several calls (an agent makes many per question)."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    def add(self, call: LLMCall) -> None:
        self.calls += 1
        self.input_tokens += call.input_tokens
        self.output_tokens += call.output_tokens
        self.latency_s += call.latency_s

    def cost_eur(self, s: LLMSettings) -> float | None:
        if s.price_in_eur_per_mtok is None or s.price_out_eur_per_mtok is None:
            return None
        return (self.input_tokens * s.price_in_eur_per_mtok
                + self.output_tokens * s.price_out_eur_per_mtok) / 1e6


class LLM:
    def __init__(self, settings: LLMSettings | None = None):
        self.s = settings or LLMSettings()
        self._client = None
        if not self.s.fake:
            from openai import OpenAI  # imported lazily so offline tests need no key
            self._client = OpenAI()

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = True) -> LLMCall:
        if self.s.fake:
            return self._fake(messages)
        kwargs: dict = {"model": self.s.model, "messages": messages,
                        "max_completion_tokens": self.s.max_output_tokens}
        if self.s.temperature is not None:
            kwargs["temperature"] = self.s.temperature
        if tools:
            kwargs["tools"] = tools
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        usage = resp.usage
        return LLMCall(
            text=msg.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
            model=resp.model,
            raw_tool_calls=[{"id": tc.id, "type": "function",
                             "function": {"name": tc.function.name,
                                          "arguments": tc.function.arguments}}
                            for tc in (msg.tool_calls or [])],
        )

    def respond(self, items: list, tools: list[dict] | None = None) -> LLMCall:
        """One call to the Responses API (/v1/responses), used by the agent: gpt-6-luna only
        accepts function tools there. `items` is the running input list (messages, previous
        output items, function_call_output items). The new output items are returned in
        `output_items`, to be appended to `items` by the caller."""
        if self.s.fake:
            call = self._fake([i for i in items if isinstance(i, dict) and "content" in i])
            call.output_items = [{"role": "assistant", "content": call.text}]
            return call
        kwargs: dict = {"model": self.s.model, "input": items,
                        "max_output_tokens": self.s.max_output_tokens}
        if self.s.temperature is not None:
            kwargs["temperature"] = self.s.temperature
        if tools:
            kwargs["tools"] = [{"type": "function", "name": t["function"]["name"],
                                "description": t["function"]["description"],
                                "parameters": t["function"]["parameters"]} for t in tools]
        t0 = time.perf_counter()
        resp = self._client.responses.create(**kwargs)
        latency = time.perf_counter() - t0
        calls = [{"id": o.call_id, "type": "function",
                  "function": {"name": o.name, "arguments": o.arguments}}
                 for o in resp.output if getattr(o, "type", "") == "function_call"]
        usage = resp.usage
        out = LLMCall(text=getattr(resp, "output_text", "") or "",
                      input_tokens=getattr(usage, "input_tokens", 0) or 0,
                      output_tokens=getattr(usage, "output_tokens", 0) or 0,
                      latency_s=latency, model=resp.model, raw_tool_calls=calls)
        out.output_items = list(resp.output)
        return out

    def _fake(self, messages: list[dict]) -> LLMCall:
        """Offline stand-in: always abstains. Lets you test the whole pipeline without a key."""
        text = json.dumps({"status": "abstain", "answer": "I don't know (fake LLM).",
                           "value": None, "unit": None, "label": None, "citations": []})
        n_in = sum(len(m.get("content") or "") for m in messages) // 4
        return LLMCall(text=text, input_tokens=n_in, output_tokens=len(text) // 4,
                       latency_s=0.0, model="fake")
