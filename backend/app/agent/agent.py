"""The agent loop: the model decides what to search and read, then answers."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator

from app.agent.prompts import BUDGET_EXHAUSTED, SYSTEM_PROMPT
from app.agent.tools import TOOLS, AgentState, Toolbox
from app.llm.base import LLMBackend, ToolOutput, Turn
from app.models import AgentStep, SearchResult, Usage

_CITE = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})", re.IGNORECASE)


def extract_citations(text: str) -> list[str]:
    """Ids cited as [arXiv:ID], in order of first mention."""
    return list(dict.fromkeys(m.group(1) for m in _CITE.finditer(text or "")))


class PaperAgent:
    def __init__(self, backend: LLMBackend, toolbox: Toolbox, max_tool_calls: int = 8) -> None:
        self.backend = backend
        self.toolbox = toolbox
        self.max_tool_calls = max_tool_calls

    def stream(self, question: str) -> Iterator[AgentStep | SearchResult]:
        """Yield each step as it happens, then the final SearchResult."""
        start = time.perf_counter()
        state = AgentState(max_tool_calls=self.max_tool_calls)
        usage = Usage()
        steps: list[AgentStep] = []

        def emit(step: AgentStep) -> AgentStep:
            steps.append(step)
            return step

        session = self.backend.start(SYSTEM_PROMPT, TOOLS)
        turn: Turn = session.send_user(question)
        usage.add(turn.usage)
        answer = ""
        refused_rounds = 0

        while True:
            if turn.text and turn.tool_calls:
                yield emit(AgentStep(kind="thinking", content=turn.text))
            if turn.stop_reason == "refusal":
                yield emit(AgentStep(kind="error", content="The model declined this request."))
                break
            if not turn.tool_calls:
                answer = turn.text
                break
            if state.calls_left == 0:
                # Budget spent but the model wants more tools. Refuse once and ask
                # for the answer; if it still calls tools, stop with what it said.
                refused_rounds += 1
                if refused_rounds > 1:
                    answer = turn.text
                    break

            outputs: list[ToolOutput] = []
            for call in turn.tool_calls:
                yield emit(AgentStep(kind="tool_call", content=call.name, data=call.input))
                if state.calls_left == 0:
                    out = ToolOutput(call, BUDGET_EXHAUSTED, is_error=True)
                else:
                    out = self.toolbox.run(call, state)
                yield emit(
                    AgentStep(
                        kind="tool_result",
                        content=out.content,
                        data={"tool": call.name, "is_error": out.is_error},
                    )
                )
                outputs.append(out)

            if state.calls_left == 0 and refused_rounds == 0:
                outputs[-1] = ToolOutput(
                    outputs[-1].call,
                    f"{outputs[-1].content}\n\n{BUDGET_EXHAUSTED}",
                    outputs[-1].is_error,
                )
            turn = session.send_tool_outputs(outputs)
            usage.add(turn.usage)

        cited = extract_citations(answer)
        # Only count citations of papers the agent actually saw.
        valid_cited = [c for c in cited if c in state.seen]
        ranked = list(dict.fromkeys(valid_cited + state.read + state.seen))
        if answer:
            yield emit(AgentStep(kind="answer", content=answer, data={"cited": valid_cited}))
        yield SearchResult(
            method="agent",
            question=question,
            ranked_ids=ranked,
            answer=answer,
            cited_ids=valid_cited,
            unsupported_citations=[c for c in cited if c not in state.seen],
            steps=steps,
            usage=usage,
            seconds=time.perf_counter() - start,
        )

    def run(self, question: str) -> SearchResult:
        result = None
        for item in self.stream(question):
            if isinstance(item, SearchResult):
                result = item
        assert result is not None
        return result
