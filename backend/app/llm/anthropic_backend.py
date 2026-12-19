"""Claude backend, using the official Anthropic Python SDK and a manual tool loop.

Credentials: run `ant auth login`, or set ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import anthropic

from app.llm.base import ToolCall, ToolOutput, ToolSpec, Turn
from app.models import Usage

# Server-side fallback: if the model declines a request on policy grounds,
# the API retries it on the model's default fallback inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _tool_param(spec: ToolSpec) -> dict:
    schema = {**spec.parameters, "additionalProperties": False}
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": schema,
        "strict": True,
    }


def _usage(resp) -> Usage:
    return Usage(
        llm_calls=1,
        input_tokens=resp.usage.input_tokens or 0,
        output_tokens=resp.usage.output_tokens or 0,
    )


class AnthropicSession:
    def __init__(self, backend: AnthropicBackend, system: str, tools: list[ToolSpec]) -> None:
        self.b = backend
        self.system = system
        self.tools = [_tool_param(t) for t in tools]
        self.messages: list[dict] = []

    def _call(self) -> Turn:
        resp = self.b.client.beta.messages.create(
            model=self.b.model,
            max_tokens=16000,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.b.effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        # Keep every block (thinking included) unchanged in the history.
        self.messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "refusal":
            return Turn(text="", stop_reason="refusal", usage=_usage(resp))
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, input=dict(b.input))
            for b in resp.content
            if b.type == "tool_use"
        ]
        return Turn(text=text, tool_calls=calls, stop_reason=resp.stop_reason, usage=_usage(resp))

    def send_user(self, text: str) -> Turn:
        self.messages.append({"role": "user", "content": text})
        return self._call()

    def send_tool_outputs(self, outputs: list[ToolOutput]) -> Turn:
        # All results for one assistant turn go back in a single user message.
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": o.call.id,
                        "content": o.content,
                        "is_error": o.is_error,
                    }
                    for o in outputs
                ],
            }
        )
        return self._call()


class AnthropicBackend:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic()
        self.name = f"anthropic:{model}"

    def start(self, system: str, tools: list[ToolSpec]) -> AnthropicSession:
        return AnthropicSession(self, system, tools)

    def complete(self, system: str, prompt: str) -> tuple[str, Usage]:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive"},
            output_config={"effort": "low"},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            return "", _usage(resp)
        return "".join(b.text for b in resp.content if b.type == "text"), _usage(resp)
