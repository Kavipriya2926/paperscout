"""The frozen paper corpus: one JSON object per line."""

from __future__ import annotations

import json
from pathlib import Path

from app.models import Paper
from app.sources.arxiv_client import normalize_id


class Corpus:
    def __init__(self, papers: list[Paper]) -> None:
        # Keep the first copy of any duplicate id, in file order.
        seen: dict[str, Paper] = {}
        for p in papers:
            seen.setdefault(p.id, p)
        self.papers = list(seen.values())
        self.by_id = seen

    def __len__(self) -> int:
        return len(self.papers)

    def get(self, paper_id: str) -> Paper | None:
        """Look up a paper by id, also accepting 'arXiv:' prefixes, versions and abs URLs."""
        return self.by_id.get(normalize_id(paper_id))

    @classmethod
    def load(cls, path: Path) -> Corpus:
        papers = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    papers.append(Paper.model_validate_json(line))
        return cls(papers)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p.model_dump(), ensure_ascii=False) + "\n" for p in self.papers)
