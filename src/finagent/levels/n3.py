"""Level 3 — N2 + cross-encoder reranking of the 50 fused candidates. The only change vs N2."""
from ..agent import Agent
from ..llm import LLM

NAME = "N3"


def run(question: str, llm: LLM):
    return Agent(llm, rerank=True).run(question)
