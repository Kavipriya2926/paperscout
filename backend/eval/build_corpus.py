"""Build the frozen corpus that every method searches.

The corpus is the gold papers from the test set plus thousands of distractor
papers from broad topic searches. The topics are written independently of the
test questions, so no method gets the question's wording for free. Freezing
the corpus makes the comparison fair and repeatable: arXiv's live index keeps
changing, a saved file does not.

Run from backend/:  uv run python -m eval.build_corpus
Takes about 3 to 5 minutes, because arXiv asks for 3 seconds between calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import settings
from app.retrieval.corpus import Corpus
from app.sources.arxiv_client import ArxivClient

TOPICS = [
    "large language models",
    "retrieval augmented generation",
    "dense retrieval",
    "information retrieval neural ranking",
    "question answering",
    "language model agents",
    "tool use language models",
    "reasoning in language models",
    "prompting",
    "instruction tuning",
    "reinforcement learning from human feedback",
    "preference optimization",
    "parameter efficient fine-tuning",
    "quantization of neural networks",
    "efficient attention",
    "transformer architecture",
    "state space models",
    "scaling laws",
    "pretraining language models",
    "sentence embeddings",
    "text embedding benchmark",
    "contrastive learning",
    "vision transformer",
    "image classification deep networks",
    "diffusion models",
    "vision language models",
    "optimization deep learning",
    "knowledge graphs language models",
    "long context language models",
    "evaluation of language models",
    "AI safety alignment",
    "scientific literature question answering",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-topic", type=int, default=100)
    ap.add_argument("--out", default=str(settings.CORPUS_PATH))
    args = ap.parse_args()

    client = ArxivClient()
    gold_ids = []
    with open(settings.TESTSET_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                gold_ids.extend(json.loads(line)["gold"])
    gold_ids = list(dict.fromkeys(gold_ids))

    papers = client.fetch(gold_ids)
    missing = set(gold_ids) - {p.id for p in papers}
    print(f"gold papers: {len(papers)} fetched, missing: {sorted(missing) or 'none'}")

    for i, topic in enumerate(TOPICS, 1):
        got = client.search(topic, max_results=args.per_topic, phrase=True)
        papers.extend(got)
        print(f"[{i}/{len(TOPICS)}] {topic!r}: {len(got)} papers")

    corpus = Corpus(papers)
    corpus.save(Path(args.out))
    print(f"saved {len(corpus)} unique papers to {args.out}")


if __name__ == "__main__":
    main()
