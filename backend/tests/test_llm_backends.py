"""Both real backends, run against fake HTTP servers (no network, no key).
They check the request we send and how we read the reply."""

import json

import anthropic
import httpx
import httpx2  # the Anthropic SDK's own HTTP library

from app.agent.tools import TOOLS
from app.llm.anthropic_backend import FALLBACK_BETA, AnthropicBackend
from app.llm.base import ToolOutput
from app.llm.ollama_backend import OllamaBackend


def _anthropic_reply(content, stop_reason):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }


def test_anthropic_tool_round_trip():
    sent = []
    replies = [
        _anthropic_reply(
            [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "search_papers",
                    "input": {"query": "lora"},
                },
            ],
            "tool_use",
        ),
        _anthropic_reply([{"type": "text", "text": "LoRA [arXiv:2106.09685]"}], "end_turn"),
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append((request, json.loads(request.content)))
        return httpx2.Response(200, json=replies[len(sent) - 1])

    client = anthropic.Anthropic(
        api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
    )
    session = AnthropicBackend(client=client).start("system prompt", TOOLS)

    turn = session.send_user("What is LoRA?")
    assert [c.name for c in turn.tool_calls] == ["search_papers"]
    assert turn.usage.input_tokens == 120

    turn = session.send_tool_outputs([ToolOutput(turn.tool_calls[0], "results...")])
    assert turn.text == "LoRA [arXiv:2106.09685]"

    request, body = sent[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in request.headers["anthropic-beta"]
    assert all(
        t["strict"] and t["input_schema"]["additionalProperties"] is False for t in body["tools"]
    )
    assert "tool_choice" not in body

    _, body2 = sent[1]
    # The assistant turn goes back unchanged, thinking block included.
    assert body2["messages"][1]["content"][0]["type"] == "thinking"
    assert body2["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": "results...",
        "is_error": False,
    }


def test_anthropic_refusal():
    def handler(request):
        return httpx2.Response(200, json=_anthropic_reply([], "refusal"))

    client = anthropic.Anthropic(
        api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
    )
    turn = AnthropicBackend(client=client).start("s", TOOLS).send_user("q")
    assert turn.stop_reason == "refusal"
    assert turn.tool_calls == []


def test_ollama_tool_round_trip():
    sent = []
    replies = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "read_paper", "arguments": {"arxiv_id": "1706.03762"}}}
                ],
            },
            "prompt_eval_count": 50,
            "eval_count": 10,
        },
        {
            "message": {"role": "assistant", "content": "Done [arXiv:1706.03762]"},
            "prompt_eval_count": 80,
            "eval_count": 12,
        },
    ]

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(sent) - 1])

    backend = OllamaBackend(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    session = backend.start("system", TOOLS)
    turn = session.send_user("q")
    assert turn.tool_calls[0].input == {"arxiv_id": "1706.03762"}
    turn = session.send_tool_outputs([ToolOutput(turn.tool_calls[0], "abstract...")])
    assert turn.text == "Done [arXiv:1706.03762]"
    assert sent[0]["tools"][0]["function"]["name"] == "search_papers"
    assert sent[1]["messages"][-1] == {
        "role": "tool",
        "tool_name": "read_paper",
        "content": "abstract...",
    }
