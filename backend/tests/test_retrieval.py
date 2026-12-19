from app.models import Hit, Paper
from app.retrieval import BM25Retriever, DenseRetriever, HashingEmbedder, HybridRetriever
from app.retrieval.hybrid import reciprocal_rank_fusion


def test_bm25_finds_keyword_match(corpus):
    hits = BM25Retriever(corpus).search("low-rank adapters frozen weights", k=3)
    assert hits[0].paper.id == "0000.00003"


def test_bm25_empty_query(corpus):
    assert BM25Retriever(corpus).search("the of and", k=3) == []


def test_dense_returns_k_sorted(corpus):
    hits = DenseRetriever(corpus, HashingEmbedder()).search("image patches transformer", k=5)
    assert len(hits) == 5
    assert hits[0].paper.id == "0000.00014"
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)


def test_dense_cache_roundtrip(corpus, tmp_path):
    cache = tmp_path / "emb.npy"
    a = DenseRetriever(corpus, HashingEmbedder(), cache_path=cache)
    assert cache.exists()
    b = DenseRetriever(corpus, HashingEmbedder(), cache_path=cache)
    assert (a.matrix == b.matrix).all()


def _hit(pid: str) -> Hit:
    return Hit(paper=Paper(id=pid, title=pid, abstract=""), score=0.0)


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[_hit("a"), _hit("b"), _hit("c")], [_hit("b"), _hit("c")]])
    assert [h.paper.id for h in fused] == ["b", "c", "a"]


def test_hybrid_combines(corpus):
    h = HybridRetriever([BM25Retriever(corpus), DenseRetriever(corpus, HashingEmbedder())])
    ids = [x.paper.id for x in h.search("dual encoder passage retrieval question answering", k=3)]
    assert "0000.00005" in ids
