"""A fake backend that replays a fixed script. Used by the tests so the agent
loop can be checked without a model or an API key."""

from __future__ import annotations

from collections.abc import Callable

from app.llm.base import ToolOutput, ToolSpec, Turn
from app.models import Usage

# Each script step gets the outputs of the previous tool calls (empty on the
# first step) and returns the model's next turn.
Step = Callable[[list[ToolOutput]], Turn]


class ScriptedSession:
    def __init__(self, steps: list[Step]) -> None:
        self.steps = list(steps)
        self.received: list[list[ToolOutput]] = []

    def _next(self, outputs: list[ToolOutput]) -> Turn:
        self.received.append(outputs)
        if not self.steps:
            return Turn(text="(script ended)", usage=Usage(llm_calls=1))
        turn = self.steps.pop(0)(outputs)
        turn.usage = Usage(llm_calls=1, input_tokens=100, output_tokens=20)
        return turn

    def send_user(self, text: str) -> Turn:
        return self._next([])

    def send_tool_outputs(self, outputs: list[ToolOutput]) -> Turn:
        return self._next(outputs)


class ScriptedBackend:
    name = "scripted"

    def __init__(self, steps: list[Step], completion: str = "") -> None:
        self.steps = steps
        self.completion = completion
        self.last_session: ScriptedSession | None = None

    def start(self, system: str, tools: list[ToolSpec]) -> ScriptedSession:
        self.last_session = ScriptedSession(self.steps)
        return self.last_session

    def complete(self, system: str, prompt: str) -> tuple[str, Usage]:
        return self.completion, Usage(llm_calls=1, input_tokens=50, output_tokens=50)
