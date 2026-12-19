"""Minimal client for the public arXiv API (https://info.arxiv.org/help/api/).

arXiv asks API users to wait about 3 seconds between calls, so this client
sleeps between requests. It is used to build the frozen corpus and for the
optional live search mode, never inside the scored evaluation.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET

import httpx

from app.models import Paper

API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
_VERSION = re.compile(r"v\d+$")
_PREFIX = re.compile(r"^arxiv:\s*", re.IGNORECASE)


def normalize_id(raw: str) -> str:
    """'http://arxiv.org/abs/1706.03762v7' or 'arXiv:1706.03762v7' -> '1706.03762'."""
    raw = raw.strip().rsplit("/abs/", 1)[-1]
    raw = _PREFIX.sub("", raw)
    return _VERSION.sub("", raw)


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def parse_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id") or ""
        if "/abs/" not in raw_id:  # arXiv returns an error entry for bad queries
            continue
        papers.append(
            Paper(
                id=normalize_id(raw_id),
                title=_clean(entry.findtext(f"{ATOM}title")),
                abstract=_clean(entry.findtext(f"{ATOM}summary")),
                authors=[_clean(a.findtext(f"{ATOM}name")) for a in entry.findall(f"{ATOM}author")],
                published=(entry.findtext(f"{ATOM}published") or "")[:10],
                categories=[c.get("term", "") for c in entry.findall(f"{ATOM}category")],
            )
        )
    return papers


_STOP = set(
    "a an and are as at be by did do does for from how in into is it its of on or that "
    "the their them these this to was what when where which who why with paper papers "
    "proposed propose introduced introduce model models method approach using use used".split()
)


def build_query(text: str, phrase: bool = False) -> str:
    if phrase:
        return f'all:"{_clean(text)}"'
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", text.lower()) if w not in _STOP]
    if not words:
        words = [_clean(text)]
    return " OR ".join(f"all:{w}" for w in dict.fromkeys(words))


class ArxivClient:
    def __init__(self, delay_seconds: float = 3.0, timeout: float = 30.0) -> None:
        self.delay = delay_seconds
        self._last_call = 0.0
        self._http = httpx.Client(timeout=timeout, headers={"User-Agent": "paperscout/0.1"})

    def _get(self, params: dict) -> list[Paper]:
        wait = self.delay - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        resp = self._http.get(API_URL, params=params)
        self._last_call = time.monotonic()
        resp.raise_for_status()
        return parse_feed(resp.text)

    def search(
        self, query: str, max_results: int = 50, start: int = 0, phrase: bool = False
    ) -> list[Paper]:
        """Search all fields, ranked by arXiv's own relevance.

        phrase=True searches the exact phrase. Otherwise the content words are
        OR-ed together, which is how a plain keyword box behaves.
        """
        return self._get(
            {
                "search_query": build_query(query, phrase=phrase),
                "start": start,
                "max_results": max_results,
                "sortBy": "relevance",
            }
        )

    def fetch(self, ids: list[str]) -> list[Paper]:
        """Fetch papers by id, in batches of 50."""
        out: list[Paper] = []
        for i in range(0, len(ids), 50):
            batch = ids[i : i + 50]
            out.extend(self._get({"id_list": ",".join(batch), "max_results": len(batch)}))
        return out
