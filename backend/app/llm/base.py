"""Provider-neutral chat interface used by the agent.

Each backend keeps the conversation in its own native format, so the agent
loop never has to know how Anthropic or Ollama encode tool calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from app.models import Usage


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema for the tool input


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class ToolOutput:
    call: ToolCall
    content: str
    is_error: bool = False


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"  # end_turn | tool_use | max_tokens | refusal | error
    usage: Usage = field(default_factory=Usage)


class ChatSession(Protocol):
    def send_user(self, text: str) -> Turn: ...

    def send_tool_outputs(self, outputs: list[ToolOutput]) -> Turn: ...


class LLMBackend(Protocol):
    name: str

    def start(self, system: str, tools: list[ToolSpec]) -> ChatSession: ...

    def complete(self, system: str, prompt: str) -> tuple[str, Usage]:
        """One call, no tools. Used by the HyDE method."""
        ...
