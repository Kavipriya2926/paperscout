from app.models import SearchResult
from eval.metrics import mentions, recall_at_k, reciprocal_rank, score


def test_recall_and_mrr():
    ranked = ["x", "a", "y", "b"]
    assert recall_at_k(ranked, ["a", "b"], 2) == 0.5
    assert recall_at_k(ranked, ["a", "b"], 4) == 1.0
    assert reciprocal_rank(ranked, ["a"]) == 0.5
    assert reciprocal_rank(ranked, ["z"]) == 0.0


def test_mentions_groups_and_alternatives():
    assert mentions("Uses QLoRA with 4-bit weights", ["qlora", "4-bit|four-bit"]) == 1.0
    assert mentions("Uses LoRA", ["qlora", "lora"]) == 0.5


def test_score_answer_fields():
    r = SearchResult(
        method="agent",
        question="q",
        ranked_ids=["a", "b"],
        answer="A [arXiv:a]",
        cited_ids=["a", "c"],
    )
    row = score(r, {"id": "1", "type": "multi", "gold": ["a", "b"], "must_mention": []})
    assert row["citation_precision"] == 0.5
    assert row["citation_recall"] == 0.5
    assert row["recall@5"] == 1.0


def test_score_retrieval_only_has_no_answer_fields():
    r = SearchResult(method="bm25", question="q", ranked_ids=["a"])
    assert "citation_precision" not in score(r, {"id": "1", "type": "named", "gold": ["a"]})
