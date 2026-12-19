"""Run every method on the test set and write the results table.

Run from backend/:
  uv run python -m eval.run_eval                         # all methods
  uv run python -m eval.run_eval --methods bm25,hybrid   # no LLM, free
  uv run python -m eval.run_eval --limit 5               # quick check

Writes eval/results/<method>.jsonl (one row per question, with answers),
eval/results/summary.json and eval/results/results.md, and copies the table
into the README between the RESULTS markers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
from pathlib import Path

from app.core.config import settings
from app.engine import ALL_METHODS, LLM_METHODS, Engine
from eval.metrics import score

# USD per million tokens (input, output), from Anthropic's price list, Dec 2026.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

RETRIEVAL_COLS = ["recall@1", "recall@5", "recall@10", "mrr@10"]
ANSWER_COLS = ["citation_precision", "citation_recall", "answer_mentions"]
README = Path(__file__).resolve().parents[2] / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def load_testset(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(rows: list[dict], col: str) -> float | None:
    vals = [r[col] for r in rows if col in r]
    return statistics.mean(vals) if vals else None


def fmt(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}"


def model_label(engine: Engine, method: str) -> str:
    if method not in LLM_METHODS:
        return "none"
    if settings.LLM_PROVIDER == "ollama":
        return settings.OLLAMA_MODEL
    return settings.ANTHROPIC_MODEL


def cost(rows: list[dict]) -> float | None:
    price = PRICES.get(settings.ANTHROPIC_MODEL) if settings.LLM_PROVIDER == "anthropic" else None
    if not price or not any(r["llm_calls"] for r in rows):
        return None
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    return (tin * price[0] + tout * price[1]) / 1e6 / len(rows)


def build_table(summary: dict) -> str:
    meta = summary["meta"]
    lines = [
        f"Test set: {meta['questions']} questions ({meta['by_type']}). "
        f"Corpus: {meta['corpus_size']:,} arXiv papers. Run on {meta['date']}.",
        "",
        "| Method | LLM | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Citation precision "
        "| Answer mentions key facts | LLM calls / question | Cost / question (USD) | "
        "Seconds / question |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary["methods"].items():
        c = s.get("cost_per_question")
        lines.append(
            f"| {m} | {s['model']} | {fmt(s['recall@1'])} | {fmt(s['recall@5'])} | "
            f"{fmt(s['recall@10'])} | {fmt(s['mrr@10'])} | {fmt(s.get('citation_precision'))} | "
            f"{fmt(s.get('answer_mentions'))} | {s['llm_calls']:.1f} | "
            f"{'–' if c is None else f'{c:.4f}'} | {s['seconds']:.2f} |"
        )
    lines += [
        "",
        "Recall@5 by question type:",
        "",
        "| Method | " + " | ".join(meta["types"]) + " |",
    ]
    lines.append("|---|" + "---|" * len(meta["types"]))
    for m, s in summary["methods"].items():
        lines.append(
            f"| {m} | " + " | ".join(fmt(s["by_type"].get(t)) for t in meta["types"]) + " |"
        )
    return "\n".join(lines)


def update_readme(table: str) -> None:
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        README.write_text(f"{head}{START}\n{table}\n{END}{tail}", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--out", default=str(settings.RESULTS_DIR))
    ap.add_argument("--no-readme", action="store_true", help="don't update README.md")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    items = load_testset(settings.TESTSET_PATH)
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    engine = Engine(settings)
    types = sorted({i["type"] for i in items})
    summary = {
        "meta": {
            "questions": len(items),
            "types": types,
            "by_type": ", ".join(f"{sum(i['type'] == t for i in items)} {t}" for t in types),
            "corpus_size": len(engine.corpus),
            "date": dt.date.today().isoformat(),
            "agent_max_tool_calls": settings.AGENT_MAX_STEPS,
        },
        "methods": {},
    }
    # Keep earlier results for methods not re-run, if they used the same questions.
    previous = out / "summary.json"
    if previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))
        if old.get("meta", {}).get("questions") == len(items):
            summary["methods"] = {
                m: v for m, v in old.get("methods", {}).items() if m not in methods
            }

    for method in methods:
        rows = []
        with open(out / f"{method}.jsonl", "w", encoding="utf-8") as f:
            for n, item in enumerate(items, 1):
                result = engine.run(method, item["question"])
                row = score(result, item)
                rows.append(row)
                f.write(
                    json.dumps(
                        {
                            **row,
                            "question": item["question"],
                            "gold": item["gold"],
                            "ranked_ids": result.ranked_ids[:10],
                            "answer": result.answer,
                            "cited_ids": result.cited_ids,
                        }
                    )
                    + "\n"
                )
                print(f"[{method}] {n}/{len(items)} {item['id']} recall@5={row['recall@5']:.2f}")
        s = {col: mean(rows, col) for col in RETRIEVAL_COLS + ANSWER_COLS}
        s.update(
            model=model_label(engine, method),
            llm_calls=mean(rows, "llm_calls") or 0.0,
            seconds=mean(rows, "seconds") or 0.0,
            cost_per_question=cost(rows),
            unsupported_citations=sum(r.get("unsupported_citations", 0) for r in rows),
            by_type={t: mean([r for r in rows if r["type"] == t], "recall@5") for t in types},
        )
        summary["methods"][method] = s

    order = {m: i for i, m in enumerate(ALL_METHODS)}
    summary["methods"] = dict(
        sorted(summary["methods"].items(), key=lambda kv: order.get(kv[0], 99))
    )

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = build_table(summary)
    (out / "results.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    if not args.no_readme:
        update_readme(table)


if __name__ == "__main__":
    main()
