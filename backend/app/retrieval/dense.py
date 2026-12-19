"""Dense retrieval: cosine similarity between embeddings.

The default embedder is fastembed's ONNX build of BAAI/bge-small-en-v1.5,
which runs on a laptop CPU. Corpus embeddings are cached to disk.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from app.models import Hit
from app.retrieval.base import tokenize
from app.retrieval.corpus import Corpus


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


class FastEmbedEmbedder:
    """Needs `pip install fastembed`; downloads the model on first use."""

    # bge models expect this prefix on queries (not on documents).
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # optional dependency

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed(texts, batch_size=64))))

    def embed_query(self, text: str) -> np.ndarray:
        prefix = self.QUERY_PREFIX if "bge" in self.name.lower() else ""
        return _normalize(np.array(list(self._model.embed([prefix + text])))[0])


class HashingEmbedder:
    """Tiny bag-of-words embedder with no downloads. Used in tests only:
    it shows the plumbing works, not how good dense retrieval is."""

    name = "hashing-test-embedder"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


class DenseRetriever:
    name = "dense"

    def __init__(self, corpus: Corpus, embedder: Embedder, cache_path: Path | None = None) -> None:
        self.corpus = corpus
        self.embedder = embedder
        self.matrix = self._load_or_build(cache_path)

    def _load_or_build(self, cache_path: Path | None) -> np.ndarray:
        ids_path = cache_path.with_suffix(".ids.txt") if cache_path else None
        ids = [p.id for p in self.corpus.papers]
        cached = cache_path and cache_path.exists() and ids_path and ids_path.exists()
        if cached and ids_path.read_text(encoding="utf-8").split("\n") == ids:
            return np.load(cache_path)
        matrix = self.embedder.embed_documents([p.text() for p in self.corpus.papers])
        if cache_path and ids_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, matrix)
            ids_path.write_text("\n".join(ids), encoding="utf-8")
        return matrix

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self.embedder.embed_query(query)
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [Hit(paper=self.corpus.papers[i], score=float(scores[i])) for i in top]
