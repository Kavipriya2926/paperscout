"""Local, free backend: a model served by Ollama (https://ollama.com).

Uses Ollama's native /api/chat endpoint, which supports tool calling for
models such as qwen2.5 and llama3.1.
"""

from __future__ import annotations

import json
import uuid

import httpx

from app.llm.base import ToolCall, ToolOutput, ToolSpec, Turn
from app.models import Usage


def _usage(data: dict) -> Usage:
    return Usage(
        llm_calls=1,
        input_tokens=int(data.get("prompt_eval_count") or 0),
        output_tokens=int(data.get("eval_count") or 0),
    )


class OllamaSession:
    def __init__(self, backend: OllamaBackend, system: str, tools: list[ToolSpec]) -> None:
        self.b = backend
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]
        self.messages: list[dict] = [{"role": "system", "content": system}]

    def _call(self) -> Turn:
        data = self.b.chat(self.messages, self.tools)
        msg = data.get("message", {})
        self.messages.append(msg)
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(id=uuid.uuid4().hex[:8], name=fn.get("name", ""), input=args))
        return Turn(
            text=msg.get("content") or "",
            tool_calls=calls,
            stop_reason="tool_use" if calls else "end_turn",
            usage=_usage(data),
        )

    def send_user(self, text: str) -> Turn:
        self.messages.append({"role": "user", "content": text})
        return self._call()

    def send_tool_outputs(self, outputs: list[ToolOutput]) -> Turn:
        for o in outputs:
            self.messages.append({"role": "tool", "tool_name": o.call.name, "content": o.content})
        return self._call()


class OllamaBackend:
    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        host: str = "http://localhost:11434",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.name = f"ollama:{model}"
        self._http = http_client or httpx.Client(timeout=300)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "stream": False}
        if tools:
            body["tools"] = tools
        resp = self._http.post(f"{self.host}/api/chat", json=body)
        resp.raise_for_status()
        return resp.json()

    def start(self, system: str, tools: list[ToolSpec]) -> OllamaSession:
        return OllamaSession(self, system, tools)

    def complete(self, system: str, prompt: str) -> tuple[str, Usage]:
        data = self.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        )
        return data.get("message", {}).get("content", ""), _usage(data)
