"""Retriever interface shared by every search method."""

from __future__ import annotations

import re
from typing import Protocol

from app.models import Hit

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in into is it its of on or that the "
    "this to was were which with what who why when where does do did can we our their "
    "they".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[Hit]: ...
