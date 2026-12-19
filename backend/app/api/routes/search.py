"""Search and ask endpoints."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.deps import get_engine
from app.engine import Engine
from app.models import Paper, SearchResult

router = APIRouter(tags=["search"])

Method = Literal["bm25", "dense", "hybrid", "hyde", "agent"]


class SearchResponse(BaseModel):
    result: SearchResult
    papers: list[Paper]


def _papers(engine: Engine, ids: list[str]) -> list[Paper]:
    return [p for pid in ids if (p := engine.corpus.get(pid)) is not None]


@router.get("/search", response_model=SearchResponse)
def search(
    engine: Annotated[Engine, Depends(get_engine)],
    q: Annotated[str, Query(min_length=3, max_length=500)],
    method: Method = "hybrid",
    k: Annotated[int, Query(ge=1, le=50)] = 10,
) -> SearchResponse:
    try:
        result = engine.run(method, q, k=k)
    except FileNotFoundError as exc:
        raise HTTPException(503, f"Corpus not built yet: {exc}") from exc
    return SearchResponse(result=result, papers=_papers(engine, result.ranked_ids[:k]))


@router.get("/ask/stream")
def ask_stream(
    engine: Annotated[Engine, Depends(get_engine)],
    q: Annotated[str, Query(min_length=3, max_length=500)],
    method: Method = "agent",
) -> StreamingResponse:
    """Server-Sent Events: one 'step' event per agent step, then a 'result' event."""

    def events() -> Iterator[str]:
        try:
            for item in engine.stream(method, q):
                if isinstance(item, SearchResult):
                    payload = {
                        "result": item.model_dump(),
                        "papers": [p.model_dump() for p in _papers(engine, item.ranked_ids[:10])],
                    }
                    yield f"event: result\ndata: {json.dumps(payload)}\n\n"
                else:
                    yield f"event: step\ndata: {item.model_dump_json()}\n\n"
        except Exception as exc:  # surface errors to the UI instead of dropping the stream
            yield f"event: failure\ndata: {json.dumps({'message': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get("/papers/{paper_id}", response_model=Paper)
def get_paper(paper_id: str, engine: Annotated[Engine, Depends(get_engine)]) -> Paper:
    paper = engine.corpus.get(paper_id)
    if paper is None:
        raise HTTPException(404, "Paper not in the corpus")
    return paper
