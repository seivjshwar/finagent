"""Reciprocal Rank Fusion written by hand — course 5.

score(d) = sum over ranked lists of 1 / (k + rank(d)), rank starting at 1, k = 60.
We fuse RANKS, not scores, because cosine similarity and BM25 are not on the same scale.
A passage ranked 2nd in both lists beats one ranked 1st in a single list.
"""
from __future__ import annotations


def rrf(ranked_lists: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))
