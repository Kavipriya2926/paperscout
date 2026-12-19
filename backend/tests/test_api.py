import json

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_engine
from app.llm.base import ToolCall, Turn
from app.llm.scripted import ScriptedBackend
from app.main import app


@pytest.fixture
def client(make_engine, test_settings, monkeypatch):
    steps = [
        lambda _: Turn(
            text="", tool_calls=[ToolCall("c0", "search_papers", {"query": "late interaction"})]
        ),
        lambda _: Turn(text="Late interaction [arXiv:0000.00006]."),
    ]
    engine = make_engine(ScriptedBackend(steps))
    app.dependency_overrides[get_engine] = lambda: engine
    monkeypatch.setattr("app.api.routes.evaluation.settings", test_settings)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/api/v1/health").json()["status"] == "ok"


def test_search(client):
    r = client.get(
        "/api/v1/search", params={"q": "image patches transformer", "method": "bm25", "k": 3}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["result"]["ranked_ids"][0] == "0000.00014"
    assert body["papers"][0]["title"] == "Image Patches as Words"


def test_bad_method(client):
    assert client.get("/api/v1/search", params={"q": "abc", "method": "magic"}).status_code == 422


def test_ask_stream(client):
    r = client.get("/api/v1/ask/stream", params={"q": "late interaction search"})
    events = [b for b in r.text.split("\n\n") if b]
    names = [e.split("\n")[0].removeprefix("event: ") for e in events]
    assert names[-1] == "result"
    assert "step" in names
    result = json.loads(events[-1].split("data: ", 1)[1])
    assert result["result"]["cited_ids"] == ["0000.00006"]


def test_paper_lookup(client):
    assert client.get("/api/v1/papers/0000.00002").json()["title"].startswith("Masked")
    assert client.get("/api/v1/papers/nope").status_code == 404


def test_eval_results_missing(client):
    assert client.get("/api/v1/eval/results").status_code == 404


def test_testset(client):
    assert len(client.get("/api/v1/eval/testset").json()) == 3
