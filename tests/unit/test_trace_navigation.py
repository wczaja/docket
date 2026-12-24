"""Navigation helpers and `to_trace_like` bridge — §7 Phase 3 acceptance #2."""

import json
from pathlib import Path

import pytest

from docket.models.otlp import from_otlp
from docket.models.trace import OpenInferenceTrace, Span


@pytest.fixture
def simple_trace(traces_dir: Path):  # type: ignore[no-untyped-def]
    return from_otlp(json.loads((traces_dir / "simple_llm_call.json").read_text()))


@pytest.fixture
def tool_trace(traces_dir: Path):  # type: ignore[no-untyped-def]
    return from_otlp(json.loads((traces_dir / "tool_calling_agent.json").read_text()))


@pytest.fixture
def rag_trace(traces_dir: Path):  # type: ignore[no-untyped-def]
    return from_otlp(json.loads((traces_dir / "retrieval_augmented.json").read_text()))


@pytest.fixture
def multi_agent_trace(traces_dir: Path):  # type: ignore[no-untyped-def]
    return from_otlp(json.loads((traces_dir / "multi_agent.json").read_text()))


@pytest.fixture
def embedding_trace(traces_dir: Path):  # type: ignore[no-untyped-def]
    return from_otlp(json.loads((traces_dir / "embedding_trace.json").read_text()))


@pytest.fixture
def error_trace(traces_dir: Path):  # type: ignore[no-untyped-def]
    return from_otlp(json.loads((traces_dir / "error_trace.json").read_text()))


def test_get_llm_spans_simple(simple_trace) -> None:  # type: ignore[no-untyped-def]
    llm = simple_trace.get_llm_spans()
    assert len(llm) == 1
    assert llm[0].kind == "LLM"


def test_get_llm_spans_multi_agent(multi_agent_trace) -> None:  # type: ignore[no-untyped-def]
    llm = multi_agent_trace.get_llm_spans()
    assert len(llm) == 3
    assert all(s.kind == "LLM" for s in llm)


def test_get_tool_call_spans(tool_trace) -> None:  # type: ignore[no-untyped-def]
    tools = tool_trace.get_tool_call_spans()
    assert len(tools) == 1
    assert tools[0].tool_name == "get_weather"


def test_get_retriever_spans(rag_trace) -> None:  # type: ignore[no-untyped-def]
    retr = rag_trace.get_retriever_spans()
    assert len(retr) == 1
    docs = retr[0].retrieval_documents
    assert [d.id for d in docs] == ["doc-policy-01", "doc-policy-02"]


def test_get_embedding_spans(embedding_trace) -> None:  # type: ignore[no-untyped-def]
    emb = embedding_trace.get_embedding_spans()
    assert len(emb) == 1
    assert emb[0].embeddings[0].text == "What is the return policy?"


def test_get_final_response_returns_last_llm_output(tool_trace) -> None:  # type: ignore[no-untyped-def]
    final = tool_trace.get_final_response()
    assert final == "It's sunny in Paris with a temperature of 21C."


def test_get_final_response_orders_by_end_time(multi_agent_trace) -> None:  # type: ignore[no-untyped-def]
    final = multi_agent_trace.get_final_response()
    assert final is not None
    assert "Day 1" in final


def test_get_final_response_none_when_no_llm_spans(simple_trace) -> None:  # type: ignore[no-untyped-def]

    empty = OpenInferenceTrace(trace_id="t1", spans=[])
    assert empty.get_final_response() is None


def test_to_trace_like_basic(simple_trace) -> None:  # type: ignore[no-untyped-def]
    trace_like = simple_trace.to_trace_like()
    assert trace_like.trace_id == "trace-simple-001"
    assert "What is 2+2?" in trace_like.full_text
    assert "2 plus 2 equals 4." in trace_like.full_text
    assert trace_like.final_response == "2 plus 2 equals 4."
    assert trace_like.metrics["span_count"] == 1.0
    assert trace_like.metrics["total_tokens"] == 21.0
    assert trace_like.metrics["error_count"] == 0.0
    assert trace_like.metrics["latency_ms"] == 1000.0


def test_to_trace_like_includes_tool_calls(tool_trace) -> None:  # type: ignore[no-untyped-def]
    trace_like = tool_trace.to_trace_like()
    assert len(trace_like.tool_calls) == 1
    tc = trace_like.tool_calls[0]
    assert tc.name == "get_weather"
    assert tc.arguments == {"city": "Paris"}
    assert "[tool:get_weather] input: {'city': 'Paris'}" in trace_like.full_text
    assert "[tool:get_weather] output: Sunny, 21C" in trace_like.full_text


def test_to_trace_like_includes_retrieved_documents(rag_trace) -> None:  # type: ignore[no-untyped-def]
    trace_like = rag_trace.to_trace_like()
    assert "Returns accepted within 30 days" in trace_like.full_text
    assert "Original receipt required" in trace_like.full_text


def test_to_trace_like_counts_errors(error_trace) -> None:  # type: ignore[no-untyped-def]
    trace_like = error_trace.to_trace_like()
    assert trace_like.metrics["error_count"] == 2.0


def test_to_trace_like_empty_spans() -> None:

    empty = OpenInferenceTrace(trace_id="t1", spans=[])
    trace_like = empty.to_trace_like()
    assert trace_like.full_text == ""
    assert trace_like.metrics["span_count"] == 0.0
    assert trace_like.metrics["latency_ms"] == 0.0


def _span(
    span_id: str, start: int, kind: str = "LLM", parent: str | None = None, **attrs: str
) -> Span:
    return Span(
        span_id=span_id,
        trace_id="t",
        parent_span_id=parent,
        name=span_id,
        start_time_unix_nano=start,
        end_time_unix_nano=start + 1,
        attributes={"openinference.span.kind": kind, **attrs},
    )


def _llm(span_id: str, start: int, inputs: list[str], output: str) -> Span:
    """An LLM call; "user: hi" is a message with a role."""
    attrs: dict[str, str] = {}
    for group, messages in (("input", inputs), ("output", [f"assistant: {output}"])):
        for i, message in enumerate(messages):
            role, _, content = message.partition(": ")
            attrs[f"llm.{group}_messages.{i}.message.role"] = role
            attrs[f"llm.{group}_messages.{i}.message.content"] = content
    return _span(span_id, start, **attrs)


def _text(*spans: Span) -> str:
    return OpenInferenceTrace(trace_id="t", spans=list(spans)).to_trace_like().full_text


def test_resent_history_appears_once() -> None:
    history = ["system: be nice"]
    spans = []
    for turn in range(20):
        history.append(f"user: question {turn}")
        spans.append(_llm(f"s{turn}", turn * 10, list(history), f"answer {turn}"))
        history.append(f"assistant: answer {turn}")
    expected = ["[system] be nice"]
    for turn in range(20):
        expected += [f"[user] question {turn}", f"[assistant] answer {turn}"]
    assert _text(*spans).splitlines() == expected


def test_messages_that_really_repeat_are_kept() -> None:
    text = _text(
        _llm("a", 0, ["user: yes"], "again?"),
        _llm("b", 1, ["user: yes", "assistant: again?", "user: yes"], "again?"),
        _llm("c", 2, ["user: yes", "assistant: again?", "user: yes"], "again?"),
    )
    assert text.splitlines() == [
        "[user] yes",
        "[assistant] again?",
        "[user] yes",
        "[assistant] again?",
        "[assistant] again?",
    ]


def test_call_that_lost_its_history_shows_what_it_saw() -> None:
    text = _text(
        _llm("a", 0, ["system: s", "user: my name is Ada"], "hi Ada"),
        _llm("b", 1, ["system: s", "user: what is my name?"], "no idea"),
    )
    assert text.splitlines()[-3:] == [
        "[system] s",
        "[user] what is my name?",
        "[assistant] no idea",
    ]


def test_spans_are_read_in_time_order() -> None:
    first = _llm("a", 10, ["user: q1"], "a1")
    tool = _span("t", 20, "TOOL", **{"tool.name": "look", "output.value": "found"})
    last = _llm("b", 30, ["user: q1", "assistant: a1", "user: q2"], "a2")
    expected = ["[user] q1", "[assistant] a1", "[tool:look] output: found"]
    expected += ["[user] q2", "[assistant] a2"]
    assert _text(last, tool, first).splitlines() == expected


def test_multi_part_message_text_is_read() -> None:
    prefix = "llm.input_messages.0.message."
    attrs = {
        prefix + "role": "user",
        prefix + "contents.0.message_content.type": "text",
        prefix + "contents.0.message_content.text": "what is this?",
        prefix + "contents.1.message_content.type": "image",
    }
    assert _text(_span("a", 0, **attrs)) == "[user] what is this?"


def test_input_and_output_values_are_the_fallback() -> None:
    values = {"input.value": "the question", "output.value": "the answer"}
    expected = "[input] the question\n[output] the answer"
    assert _text(_span("llm", 0, **values)) == expected
    # Without any LLM or tool text, read the outermost span and not its children.
    assert _text(
        _span("kid", 1, "CHAIN", "root", **values), _span("root", 0, "CHAIN", **values)
    ) == (expected)
    # With LLM text, a wrapping chain adds nothing but repetition.
    chain = _span("root", 0, "CHAIN", **values)
    assert _text(chain, _llm("a", 1, ["user: q"], "a")) == "[user] q\n[assistant] a"
