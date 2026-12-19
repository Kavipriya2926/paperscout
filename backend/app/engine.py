"""One place that builds the retrievers and runs any search method by name.

Methods, from cheapest to most expensive:
  bm25    keyword search                                  no LLM
  dense   embedding search                                no LLM
  hybrid  BM25 + dense, fused with Reciprocal Rank Fusion no LLM
  hyde    LLM writes a hypothetical abstract, then hybrid one LLM call
  agent   LLM plans searches, reads abstracts, answers    several LLM calls
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from functools import cached_property

from app.agent.agent import PaperAgent
from app.agent.prompts import HYDE_SYSTEM
from app.agent.tools import Toolbox
from app.core.config import Settings
from app.llm.base import LLMBackend
from app.models import AgentStep, SearchResult
from app.retrieval import (
    BM25Retriever,
    Corpus,
    DenseRetriever,
    Embedder,
    FastEmbedEmbedder,
    HashingEmbedder,
    HybridRetriever,
)

RETRIEVAL_METHODS = ("bm25", "dense", "hybrid")
LLM_METHODS = ("hyde", "agent")
ALL_METHODS = RETRIEVAL_METHODS + LLM_METHODS


class Engine:
    def __init__(
        self,
        settings: Settings,
        corpus: Corpus | None = None,
        embedder: Embedder | None = None,
        backend: LLMBackend | None = None,
    ) -> None:
        self.settings = settings
        self._corpus = corpus
        self._embedder = embedder
        self._backend = backend

    # Built on first use, so the API starts fast and the no-LLM methods
    # never need an API key.
    @cached_property
    def corpus(self) -> Corpus:
        return self._corpus or Corpus.load(self.settings.CORPUS_PATH)

    @cached_property
    def bm25(self) -> BM25Retriever:
        return BM25Retriever(self.corpus)

    @cached_property
    def dense(self) -> DenseRetriever:
        embedder = self._embedder
        if embedder is None:
            name = self.settings.EMBEDDING_MODEL
            # "hashing" is a no-download toy embedder for offline development only.
            embedder = HashingEmbedder() if name == "hashing" else FastEmbedEmbedder(name)
        cache = None if self._corpus is not None else self.settings.EMBEDDING_CACHE
        return DenseRetriever(self.corpus, embedder, cache_path=cache)

    @cached_property
    def hybrid(self) -> HybridRetriever:
        return HybridRetriever([self.bm25, self.dense])

    @cached_property
    def backend(self) -> LLMBackend:
        if self._backend is not None:
            return self._backend
        from app.llm import make_backend

        return make_backend(self.settings)

    def agent(self) -> PaperAgent:
        toolbox = Toolbox(self.corpus, self.hybrid, k=self.settings.AGENT_SEARCH_K)
        return PaperAgent(self.backend, toolbox, max_tool_calls=self.settings.AGENT_MAX_STEPS)

    def stream(self, method: str, question: str, k: int = 10) -> Iterator[AgentStep | SearchResult]:
        if method == "agent":
            yield from self.agent().stream(question)
            return
        yield self.run(method, question, k=k)

    def run(self, method: str, question: str, k: int = 10) -> SearchResult:
        if method not in ALL_METHODS:
            raise ValueError(f"Unknown method {method!r}. Choose one of {', '.join(ALL_METHODS)}.")
        if method == "agent":
            return self.agent().run(question)
        start = time.perf_counter()
        if method == "hyde":
            fake_abstract, usage = self.backend.complete(HYDE_SYSTEM, question)
            hits = self.hybrid.search(f"{question}\n{fake_abstract}", k=k)
            steps = [AgentStep(kind="thinking", content=fake_abstract)]
        else:
            hits = getattr(self, method).search(question, k=k)
            usage, steps = None, []
        result = SearchResult(
            method=method,
            question=question,
            ranked_ids=[h.paper.id for h in hits],
            steps=steps,
            seconds=time.perf_counter() - start,
        )
        if usage is not None:
            result.usage = usage
        return result
