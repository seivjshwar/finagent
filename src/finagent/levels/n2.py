"""Level 2 — tool-using agent (hand-written ReAct loop). Search without reranking."""
from ..agent import Agent
from ..llm import LLM

NAME = "N2"


def run(question: str, llm: LLM):
    return Agent(llm, rerank=False).run(question)
