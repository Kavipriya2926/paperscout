"""Command line: paperscout "your question" --method agent"""

from __future__ import annotations

import argparse

from app.core.config import settings
from app.engine import ALL_METHODS, Engine
from app.models import SearchResult


def main() -> None:
    ap = argparse.ArgumentParser(description="Search arXiv papers with PaperScout.")
    ap.add_argument("question")
    ap.add_argument("--method", choices=ALL_METHODS, default="agent")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    engine = Engine(settings)
    for item in engine.stream(args.method, args.question, k=args.k):
        if isinstance(item, SearchResult):
            if item.answer:
                print(f"\n{item.answer}\n")
            print("Top papers:")
            for pid in item.ranked_ids[: args.k]:
                p = engine.corpus.get(pid)
                print(f"  [{pid}] {p.title if p else '?'}")
            u = item.usage
            print(
                f"\n{u.llm_calls} LLM calls, {u.input_tokens + u.output_tokens} tokens, "
                f"{item.seconds:.1f}s"
            )
        elif item.kind == "tool_call":
            print(f"> {item.content} {item.data}")


if __name__ == "__main__":
    main()
