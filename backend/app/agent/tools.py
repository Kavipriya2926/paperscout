"""The agent's tools, and the state they update.

The design follows PaperQA's agent: small tools with clear descriptions,
and a status line after every tool result so the model knows its budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.llm.base import ToolCall, ToolOutput, ToolSpec
from app.retrieval.base import Retriever
from app.retrieval.corpus import Corpus

SEARCH_SPEC = ToolSpec(
    name="search_papers",
    description=(
        "Search the arXiv collection. Returns the best matching papers with id, title, year "
        "and the start of the abstract. Try different phrasings and technical terms if the "
        "first search does not find what you need."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keywords, a technical phrase or a full question.",
            }
        },
        "required": ["query"],
    },
)

READ_SPEC = ToolSpec(
    name="read_paper",
    description="Show the full abstract, authors and date of one paper by its arXiv id.",
    parameters={
        "type": "object",
        "properties": {"arxiv_id": {"type": "string", "description": "An id such as 1706.03762."}},
        "required": ["arxiv_id"],
    },
)

TOOLS = [SEARCH_SPEC, READ_SPEC]


@dataclass
class AgentState:
    max_tool_calls: int
    tool_calls: int = 0
    searches: list[str] = field(default_factory=list)
    seen: list[str] = field(default_factory=list)  # ids in the order first shown
    read: list[str] = field(default_factory=list)

    @property
    def calls_left(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls)

    def status(self) -> str:
        return (
            f"Status: searches={len(self.searches)} | papers seen={len(self.seen)} | "
            f"papers read={len(self.read)} | tool calls left={self.calls_left}"
        )

    def mark_seen(self, pid: str) -> None:
        if pid not in self.seen:
            self.seen.append(pid)


class Toolbox:
    def __init__(self, corpus: Corpus, retriever: Retriever, k: int = 8) -> None:
        self.corpus = corpus
        self.retriever = retriever
        self.k = k

    def run(self, call: ToolCall, state: AgentState) -> ToolOutput:
        state.tool_calls += 1
        try:
            if call.name == "search_papers":
                body = self._search(str(call.input.get("query", "")), state)
            elif call.name == "read_paper":
                body = self._read(str(call.input.get("arxiv_id", "")), state)
            else:
                return ToolOutput(call, f"Unknown tool {call.name!r}.", is_error=True)
        except Exception as exc:  # report tool failures to the model instead of crashing
            return ToolOutput(call, f"Tool failed: {exc}", is_error=True)
        return ToolOutput(call, f"{body}\n\n{state.status()}")

    def _search(self, query: str, state: AgentState) -> str:
        if not query.strip():
            raise ValueError("query is empty")
        state.searches.append(query)
        hits = self.retriever.search(query, k=self.k)
        if not hits:
            return f"No papers found for {query!r}."
        lines = []
        for h in hits:
            p = h.paper
            state.mark_seen(p.id)
            snippet = p.abstract[:240].rsplit(" ", 1)[0] + "..."
            lines.append(f"[arXiv:{p.id}] {p.title} ({p.year})\n    {snippet}")
        return f"Results for {query!r}:\n" + "\n".join(lines)

    def _read(self, arxiv_id: str, state: AgentState) -> str:
        paper = self.corpus.get(arxiv_id)
        if paper is None:
            raise ValueError(f"No paper with id {arxiv_id.strip()!r} in the collection.")
        # Record the corpus id, so citations and metrics match however it was typed.
        state.mark_seen(paper.id)
        if paper.id not in state.read:
            state.read.append(paper.id)
        authors = ", ".join(paper.authors[:6]) + (" et al." if len(paper.authors) > 6 else "")
        return (
            f"[arXiv:{paper.id}] {paper.title}\nAuthors: {authors}\n"
            f"Published: {paper.published}\nAbstract: {paper.abstract}"
        )
