"""Hybrid retrieval: dense (local embeddings) + hand-written BM25, fused with hand-written RRF.
Optional cross-encoder reranking (level 3 only — the single change between N2 and N3).

Course 5 settings: top 50 from each retriever, RRF with k = 60, keep 5 passages.
Metadata filters (company, fiscal year) are applied BEFORE ranking.
Exhaustive search over ~10^4 vectors is fast enough: no approximate index needed.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .config import DATA_DIR
from .rrf import rrf

INDEX_DIR = DATA_DIR / "index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
EMB_PATH = INDEX_DIR / "embeddings.npy"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 50
KEEP = 5


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    return _embedder().encode(texts, batch_size=64, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 200).astype(np.float32)


class Retriever:
    def __init__(self):
        self.chunks = load_chunks()
        self.emb = np.load(EMB_PATH)
        self.bm25 = BM25([c["text"] for c in self.chunks])

    def _allowed(self, ticker: str | None, fiscal_year: int | None) -> set[int] | None:
        if not ticker and not fiscal_year:
            return None
        return {i for i, c in enumerate(self.chunks)
                if (not ticker or c["ticker"] == ticker.upper())
                and (not fiscal_year or c["fiscal_year"] == int(fiscal_year))}

    def search(self, query: str, ticker: str | None = None, fiscal_year: int | None = None,
               rerank: bool = False, keep: int = KEEP) -> list[dict]:
        allowed = self._allowed(ticker, fiscal_year)
        sims = self.emb @ embed([query])[0]
        if allowed is not None:
            mask = np.full(len(self.chunks), -np.inf, dtype=np.float32)
            idx = np.fromiter(allowed, dtype=int)
            mask[idx] = sims[idx]
            sims = mask
        dense = [int(i) for i in np.argsort(-sims)[:CANDIDATES] if np.isfinite(sims[i])]
        sparse = self.bm25.top(query, CANDIDATES, allowed)
        fused = rrf([dense, sparse])[:CANDIDATES]
        if rerank and fused:
            scores = _reranker().predict([(query, self.chunks[i]["text"]) for i in fused])
            order = sorted(range(len(fused)), key=lambda j: -float(scores[j]))
            fused = [fused[j] for j in order]
        return [self.chunks[i] for i in fused[:keep]]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
