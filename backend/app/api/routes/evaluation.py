"""Read-only access to the benchmark: the test set and the latest results."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException

from app.core.config import settings

router = APIRouter(prefix="/eval", tags=["evaluation"])


@router.get("/results")
def results() -> dict:
    path = settings.RESULTS_DIR / "summary.json"
    if not path.exists():
        raise HTTPException(404, "No results yet. Run: uv run python -m eval.run_eval")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/testset")
def testset() -> list[dict]:
    with open(settings.TESTSET_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
