"""Scoring. Every method returns a ranked list of arXiv ids; methods that write
an answer are also scored on their citations and on what the answer says."""

from __future__ import annotations

import re

from app.models import SearchResult


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """Share of the gold papers that appear in the top k."""
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def reciprocal_rank(ranked: list[str], gold: list[str], k: int = 10) -> float:
    """1 / rank of the first gold paper in the top k, else 0."""
    for i, pid in enumerate(ranked[:k], start=1):
        if pid in gold:
            return 1.0 / i
    return 0.0


def mentions(answer: str, groups: list[str]) -> float:
    """Share of keyword groups the answer mentions. Each group is
    alternatives separated by '|', matched case-insensitively."""
    if not groups:
        return 1.0
    text = answer.lower()
    hit = sum(any(re.search(re.escape(alt.lower()), text) for alt in g.split("|")) for g in groups)
    return hit / len(groups)


def score(result: SearchResult, item: dict) -> dict:
    gold = item["gold"]
    row = {
        "id": item["id"],
        "type": item["type"],
        "method": result.method,
        "recall@1": recall_at_k(result.ranked_ids, gold, 1),
        "recall@5": recall_at_k(result.ranked_ids, gold, 5),
        "recall@10": recall_at_k(result.ranked_ids, gold, 10),
        "mrr@10": reciprocal_rank(result.ranked_ids, gold, 10),
        "llm_calls": result.usage.llm_calls,
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
        "seconds": round(result.seconds, 3),
    }
    if result.answer is not None:
        cited = result.cited_ids
        row.update(
            {
                "citation_precision": (len(set(cited) & set(gold)) / len(cited)) if cited else 0.0,
                "citation_recall": len(set(cited) & set(gold)) / len(gold),
                "answer_mentions": mentions(result.answer, item.get("must_mention", [])),
                "unsupported_citations": len(result.unsupported_citations),
            }
        )
    return row
