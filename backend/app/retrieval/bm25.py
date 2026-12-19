"""Keyword baseline: BM25 (Okapi) over title + abstract."""

from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from app.models import Hit
from app.retrieval.base import tokenize
from app.retrieval.corpus import Corpus


class BM25Retriever:
    name = "bm25"

    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self._bm25 = BM25Okapi([tokenize(p.text()) for p in corpus.papers])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        terms = tokenize(query)
        if not terms:
            return []
        scores = self._bm25.get_scores(terms)
        top = np.argsort(-scores)[:k]
        return [
            Hit(paper=self.corpus.papers[i], score=float(scores[i])) for i in top if scores[i] > 0
        ]
