import pytest

from app.agent.agent import extract_citations
from app.agent.tools import AgentState
from app.llm.base import ToolCall, Turn
from app.llm.scripted import ScriptedBackend


def call(name: str, i: int = 0, **inp) -> ToolCall:
    return ToolCall(id=f"c{i}", name=name, input=inp)


def test_extract_citations():
    text = "See [arXiv:1706.03762] and [arXiv: 2005.11401], again [arXiv:1706.03762]; cs/0101001."
    assert extract_citations(text) == ["1706.03762", "2005.11401"]
    assert extract_citations("[arXiv:hep-th/9901001]") == ["hep-th/9901001"]


def test_agent_searches_reads_and_cites(make_engine):
    steps = [
        lambda _: Turn(
            text="Let me search.",
            tool_calls=[call("search_papers", query="4-bit fine-tuning one GPU")],
        ),
        lambda outs: Turn(text="", tool_calls=[call("read_paper", 1, arxiv_id="0000.00004")]),
        lambda outs: Turn(
            text="Four-bit fine-tuning on one GPU [arXiv:0000.00004]. Also [arXiv:9999.99999]."
        ),
    ]
    backend = ScriptedBackend(steps)
    result = make_engine(backend).run("agent", "How to fine-tune a 65B model on one GPU?")

    assert result.answer.startswith("Four-bit")
    assert result.cited_ids == ["0000.00004"]
    assert result.unsupported_citations == ["9999.99999"]
    assert result.ranked_ids[0] == "0000.00004"
    assert result.usage.llm_calls == 3
    kinds = [s.kind for s in result.steps]
    assert kinds == ["thinking", "tool_call", "tool_result", "tool_call", "tool_result", "answer"]
    # the model sees its budget after every tool result
    first_result = backend.last_session.received[1][0].content
    assert "tool calls left=3" in first_result


def test_tool_errors_go_back_to_the_model(make_engine):
    steps = [
        lambda _: Turn(text="", tool_calls=[call("read_paper", arxiv_id="nope")]),
        lambda outs: Turn(text="Error seen" if outs[0].is_error else "no error"),
    ]
    result = make_engine(ScriptedBackend(steps)).run("agent", "anything at all")
    assert result.answer == "Error seen"


def test_budget_is_enforced(make_engine):
    # AGENT_MAX_STEPS is 4 in the test settings; the script never stops searching.
    steps = [
        lambda _, i=i: Turn(text="", tool_calls=[call("search_papers", i, query="attention")])
        for i in range(10)
    ]
    backend = ScriptedBackend(steps)
    result = make_engine(backend).run("agent", "never stops")
    tool_calls = [s for s in result.steps if s.kind == "tool_call"]
    assert len(tool_calls) == 5  # 4 allowed, then one refused call ends the loop
    assert result.usage.llm_calls == 6


def test_refusal_stops_the_loop(make_engine):
    steps = [lambda _: Turn(text="", stop_reason="refusal")]
    result = make_engine(ScriptedBackend(steps)).run("agent", "something")
    assert result.answer == ""
    assert result.steps[-1].kind == "error"


def test_hyde_uses_one_llm_call(make_engine):
    backend = ScriptedBackend([], completion="We freeze weights and train low-rank adapters.")
    result = make_engine(backend).run("hyde", "cheap way to adapt a big model", k=3)
    assert result.usage.llm_calls == 1
    assert "0000.00003" in result.ranked_ids


@pytest.mark.parametrize(
    "typed",
    [
        "0000.00004v2",
        "arxiv:0000.00004",
        "arXiv: 0000.00004",
        "https://arxiv.org/abs/0000.00004v1",
    ],
)
def test_read_paper_accepts_common_id_forms(make_engine, typed):
    toolbox = make_engine().agent().toolbox
    state = AgentState(max_tool_calls=8)
    out = toolbox.run(call("read_paper", arxiv_id=typed), state)
    assert not out.is_error, out.content
    assert state.read == state.seen == ["0000.00004"]
