from pathlib import Path

import pytest

from app.core.config import Settings
from app.engine import Engine
from app.retrieval import Corpus, HashingEmbedder

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def corpus() -> Corpus:
    return Corpus.load(FIXTURES / "mini_corpus.jsonl")


@pytest.fixture
def test_settings(tmp_path) -> Settings:
    return Settings(
        CORPUS_PATH=FIXTURES / "mini_corpus.jsonl",
        TESTSET_PATH=FIXTURES / "mini_testset.jsonl",
        RESULTS_DIR=tmp_path / "results",
        AGENT_MAX_STEPS=4,
        AGENT_SEARCH_K=3,
    )


@pytest.fixture
def make_engine(corpus, test_settings):
    def _make(backend=None) -> Engine:
        return Engine(test_settings, corpus=corpus, embedder=HashingEmbedder(), backend=backend)

    return _make
