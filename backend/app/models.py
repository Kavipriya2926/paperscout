"""Shared data types."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Paper(BaseModel):
    """One arXiv paper, as stored in the corpus."""

    id: str = Field(description="arXiv id without version, e.g. 1706.03762")
    title: str
    abstract: str
    authors: list[str] = Field(default_factory=list)
    published: str = ""  # ISO date of v1
    categories: list[str] = Field(default_factory=list)

    @property
    def year(self) -> str:
        return self.published[:4]

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.id}"

    def text(self) -> str:
        """Text that retrievers index."""
        return f"{self.title}. {self.abstract}"


class Hit(BaseModel):
    paper: Paper
    score: float


class AgentStep(BaseModel):
    """One event in an agent run, streamed to the frontend."""

    kind: str  # "thinking" | "tool_call" | "tool_result" | "answer" | "error"
    content: str
    data: dict = Field(default_factory=dict)


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


class SearchResult(BaseModel):
    """What every method returns, so they can be scored the same way."""

    method: str
    question: str
    ranked_ids: list[str]  # best first
    answer: str | None = None  # only methods that write an answer
    cited_ids: list[str] = Field(default_factory=list)
    # Ids the answer cited that never appeared in a tool result (made up).
    unsupported_citations: list[str] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    seconds: float = 0.0
