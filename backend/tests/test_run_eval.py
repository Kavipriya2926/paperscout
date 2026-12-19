"""The whole evaluation pipeline on the made-up corpus. Checks the plumbing
(files written, table built), not how good any method is."""

import json
import sys

from app.llm.base import Turn
from app.llm.scripted import ScriptedBackend
from eval import run_eval


def test_pipeline_writes_results(make_engine, test_settings, monkeypatch, tmp_path):
    def answer(_):
        return Turn(text="Attention-only translation [arXiv:0000.00001].")

    backend = ScriptedBackend([answer] * 3, completion="a made-up abstract")
    monkeypatch.setattr(run_eval, "settings", test_settings)
    monkeypatch.setattr(run_eval, "Engine", lambda s: make_engine(backend))
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["run_eval", "--out", str(out), "--no-readme"])
    run_eval.main()

    summary = json.loads((out / "summary.json").read_text())
    assert list(summary["methods"]) == ["bm25", "dense", "hybrid", "hyde", "agent"]
    assert summary["meta"]["questions"] == 3
    assert summary["methods"]["bm25"]["llm_calls"] == 0
    assert summary["methods"]["agent"]["citation_precision"] is not None
    table = (out / "results.md").read_text(encoding="utf-8")
    assert "| agent |" in table and "Recall@5 by question type" in table


def test_rerun_keeps_other_methods(make_engine, test_settings, monkeypatch, tmp_path):
    monkeypatch.setattr(run_eval, "settings", test_settings)
    monkeypatch.setattr(run_eval, "Engine", lambda s: make_engine(ScriptedBackend([])))
    out = tmp_path / "results"
    for methods in ("bm25,dense", "hybrid"):
        monkeypatch.setattr(
            sys, "argv", ["run_eval", "--out", str(out), "--no-readme", "--methods", methods]
        )
        run_eval.main()
    summary = json.loads((out / "summary.json").read_text())
    assert list(summary["methods"]) == ["bm25", "dense", "hybrid"]


def test_readme_markers(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{run_eval.START}\nold\n{run_eval.END}\noutro\n")
    monkeypatch.setattr(run_eval, "README", readme)
    run_eval.update_readme("NEW TABLE")
    assert readme.read_text() == f"intro\n{run_eval.START}\nNEW TABLE\n{run_eval.END}\noutro\n"


def test_readme_stays_utf8(tmp_path, monkeypatch):
    # The results table uses an en dash, which Windows would otherwise write as cp1252.
    readme = tmp_path / "README.md"
    readme.write_text(f"Café\n{run_eval.START}\n{run_eval.END}\n", encoding="utf-8")
    monkeypatch.setattr(run_eval, "README", readme)
    run_eval.update_readme(run_eval.fmt(None))
    expected = f"Café\n{run_eval.START}\n–\n{run_eval.END}\n"
    assert readme.read_text(encoding="utf-8") == expected
