"""Hybrid retrieval: fuse BM25 and dense rankings with Reciprocal Rank Fusion.

RRF (Cormack et al., 2009) scores a document by sum(1 / (k + rank)) over the
rankings it appears in. It needs no score calibration between methods.
"""

from __future__ import annotations

from app.models import Hit
from app.retrieval.base import Retriever


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    scores: dict[str, float] = {}
    papers = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.paper.id] = scores.get(hit.paper.id, 0.0) + 1.0 / (k + rank)
            papers[hit.paper.id] = hit.paper
    ordered = sorted(scores, key=lambda pid: scores[pid], reverse=True)
    return [Hit(paper=papers[pid], score=scores[pid]) for pid in ordered]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], depth: int = 50) -> None:
        self.retrievers = retrievers
        self.depth = depth

    def search(self, query: str, k: int = 10) -> list[Hit]:
        rankings = [r.search(query, k=max(k, self.depth)) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings)[:k]
