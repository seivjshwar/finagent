"""Ask one question at one level and show what happens — used for the demo video.

    python ask.py --level 2 "What was Nvidia's total revenue for fiscal year 2025?"

At levels 2 and 3 an export request asks for confirmation in the terminal.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from finagent.agent import Agent, ask_terminal  # noqa: E402
from finagent.config import LLMSettings  # noqa: E402
from finagent.levels import n0, n1  # noqa: E402
from finagent.llm import LLM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--level", type=int, choices=[0, 1, 2, 3], required=True)
ap.add_argument("question")
args = ap.parse_args()

llm = LLM(LLMSettings())
if args.level == 0:
    ans, usage, trace = n0.run(args.question, llm)
elif args.level == 1:
    ans, usage, trace = n1.run(args.question, llm)
else:
    ans, usage, trace = Agent(llm, rerank=args.level == 3, confirm=ask_terminal).run(args.question)

print(f"\n=== N{args.level}")
for t in trace.get("tool_calls", []):
    print(f"  tool {t['tool']}({t['args']}) -> {t['result'][:120]}")
if trace.get("retrieved"):
    print("  passages:", ", ".join(f"[{i + 1}] {cid}" for i, cid in enumerate(trace["retrieved"])))
print(f"\nstatus: {ans.status}   value: {ans.value} {ans.unit or ''}   citations: {ans.citations}")
print(f"answer: {ans.answer}")
print(f"\n{usage.calls} LLM call(s), {usage.input_tokens} in / {usage.output_tokens} out tokens, {usage.latency_s:.1f} s")
