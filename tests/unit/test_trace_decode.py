"""Payload shapes that real SDKs record, and the text docket reads from them.

Each of these used to reach the judge empty or incomplete, without a warning.
"""

from typing import Any

import pytest

from docket.adapters.trace._decode import (
    attach_payload,
    decode_messages,
    iso_to_unix_nano,
    parse_json,
)
from docket.models.trace import OpenInferenceTrace, Span


def _langchain(class_name: str, **kwargs: Any) -> dict[str, Any]:
    """What `langchain_core.load.dumpd` makes of a message."""
    path = ["langchain", "schema", "messages", class_name]
    return {"lc": 1, "type": "constructor", "id": path, "kwargs": kwargs}


_WEATHER_CALL = {"name": "weather", "args": {"city": "Oslo"}, "id": "c1", "type": "tool_call"}

_INPUTS: dict[str, tuple[Any, list[tuple[str, str]]]] = {
    "langchain_tracer": (
        # Recorded from a real LangChainTracer: one list per prompt in the batch.
        {
            "messages": [
                [
                    _langchain("SystemMessage", content="Be helpful", type="system"),
                    _langchain(
                        "HumanMessage",
                        content=[
                            {"type": "text", "text": "What is this?"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                        ],
                        type="human",
                    ),
                    _langchain("AIMessage", content="", type="ai", tool_calls=[_WEATHER_CALL]),
                    _langchain("ToolMessage", content="Sunny", type="tool", tool_call_id="c1"),
                ]
            ]
        },
        [
            ("system", "Be helpful"),
            ("user", "What is this?\n[image_url]"),
            ("assistant", '[calls weather({"city": "Oslo"})]'),
            ("tool", "Sunny"),
        ],
    ),
    "langchain_without_type": (
        {"messages": [_langchain("AIMessageChunk", content="hi")]},
        [("assistant", "hi")],
    ),
    "langchain_data": (
        [{"type": "human", "data": {"content": "hi"}}],
        [("user", "hi")],
    ),
    "langchain_tuples": (
        [["system", "Be brief"], ["human", "hi"]],
        [("system", "Be brief"), ("user", "hi")],
    ),
    "completion_prompts": ({"prompts": ["prompt in"]}, [("user", "prompt in")]),
    "plain_string": ("hello", [("user", "hello")]),
    "wrapped_string": ({"input": "hello"}, [("user", "hello")]),
    "openai_chat": (
        {
            "model": "m",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}
                    ],
                },
            ],
        },
        [("user", "a\nb"), ("assistant", '[calls f({"x": 1})]')],
    ),
    "openai_responses": (
        {
            "instructions": "Be brief",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "function_call", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "1", "output": "42"},
            ],
        },
        [("system", "Be brief"), ("user", "hi"), ("user", "[calls f({})]\n42")],
    ),
    "anthropic": (
        {
            "system": [{"type": "text", "text": "Be kind"}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "1",
                            "content": [{"type": "text", "text": "found it"}],
                        }
                    ],
                }
            ],
        },
        [("system", "Be kind"), ("user", "found it")],
    ),
    "gemini": (
        {
            "systemInstruction": {"parts": [{"text": "Be kind"}]},
            "contents": [{"role": "model", "parts": [{"text": "hi"}, {"text": "there"}]}],
        },
        [("system", "Be kind"), ("assistant", "hi\nthere")],
    ),
    "content_blocks_only": (
        [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        [("user", "a\nb")],
    ),
    "unknown_shape_is_kept_as_json": (
        {"frage": "Wo ist München?"},
        [("user", '{"frage": "Wo ist München?"}')],
    ),
    "number": (7, [("user", "7")]),
    "nothing": (None, []),
    "empty": ({}, []),
}

_OUTPUTS: dict[str, tuple[Any, list[tuple[str, str]]]] = {
    "langchain_tracer": (
        {
            "generations": [
                [
                    {
                        "text": "block answer",
                        "type": "ChatGeneration",
                        "message": _langchain(
                            "AIMessage",
                            content=[{"type": "text", "text": "block answer"}],
                            type="ai",
                            tool_calls=[_WEATHER_CALL],
                        ),
                    }
                ]
            ],
            "llm_output": None,
            "type": "LLMResult",
        },
        [("assistant", 'block answer\n[calls weather({"city": "Oslo"})]')],
    ),
    "langchain_completion": (
        {"generations": [[{"text": "completion out", "type": "Generation"}]]},
        [("assistant", "completion out")],
    ),
    "openai_chat": (
        {"id": "x", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]},
        [("assistant", "hi")],
    ),
    "openai_completion": ({"choices": [{"text": "hi", "index": 0}]}, [("assistant", "hi")]),
    "openai_refusal": (
        {"role": "assistant", "content": None, "refusal": "I can't help"},
        [("assistant", "I can't help")],
    ),
    "openai_responses": (
        {
            "object": "response",
            "instructions": "Be brief",
            "text": {"format": {"type": "text"}},
            "output": [
                {"type": "reasoning", "summary": []},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hi"}],
                },
            ],
        },
        [("assistant", "hi")],
    ),
    "anthropic": (
        {
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": "1", "name": "search", "input": {"q": "cats"}},
            ],
        },
        [("assistant", 'Looking.\n[calls search({"q": "cats"})]')],
    ),
    "gemini": (
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"functionCall": {"name": "f", "args": {"x": 1}}}],
                    }
                }
            ]
        },
        [("assistant", '[calls f({"x": 1})]')],
    ),
    "list_of_messages": ([{"role": "assistant", "content": "hi"}], [("assistant", "hi")]),
}


@pytest.mark.parametrize(("payload", "expected"), _INPUTS.values(), ids=_INPUTS)
def test_llm_input(payload: Any, expected: list[tuple[str, str]]) -> None:
    assert decode_messages(payload, "user") == expected


@pytest.mark.parametrize(("payload", "expected"), _OUTPUTS.values(), ids=_OUTPUTS)
def test_llm_output(payload: Any, expected: list[tuple[str, str]]) -> None:
    assert decode_messages(payload, "assistant") == expected


def _full_text(kind: str, inputs: Any, outputs: Any) -> str:
    attributes: dict[str, Any] = {"openinference.span.kind": kind}
    attach_payload(attributes, kind=kind, name="step", inputs=inputs, outputs=outputs)
    span = Span(
        span_id="s",
        trace_id="t",
        name="step",
        start_time_unix_nano=0,
        end_time_unix_nano=1,
        attributes=attributes,
    )
    return OpenInferenceTrace(trace_id="t", spans=[span]).to_trace_like().full_text


@pytest.mark.parametrize(
    ("inputs", "outputs", "expected"),
    [
        (
            {"city": "Oslo"},
            "Sunny",
            "[tool:step] input: {'city': 'Oslo'}\n[tool:step] output: Sunny",
        ),
        # A tool with one unnamed argument.
        ("Oslo", "Sunny", "[tool:step] input: Oslo\n[tool:step] output: Sunny"),
        # LangChain's ToolMessage result.
        (None, {"output": {"content": "Sunny", "type": "tool"}}, "[tool:step] output: Sunny"),
        (None, {"temp": 21}, '[tool:step] output: {"temp": 21}'),
    ],
)
def test_tool_text(inputs: Any, outputs: Any, expected: str) -> None:
    assert _full_text("TOOL", inputs, outputs) == expected


@pytest.mark.parametrize(
    ("outputs", "expected"),
    [
        (
            {"documents": [{"id": "d1", "metadata": {}, "page_content": "About cats"}]},
            "[retrieved:d1] About cats",
        ),
        (["About cats", "About dogs"], "[retrieved:?] About cats\n[retrieved:?] About dogs"),
        ([[{"page_content": "About cats"}, 0.9]], "[retrieved:?] About cats"),
        ({"matches": [{"id": 7, "score": 0.5, "text": "About cats"}]}, "[retrieved:7] About cats"),
        ([{"title": "Cats"}], '[retrieved:?] {"title": "Cats"}'),
        (None, "[input] cats?"),
    ],
)
def test_retriever_text(outputs: Any, expected: str) -> None:
    assert _full_text("RETRIEVER", "cats?", outputs) == expected


def test_retriever_keeps_metadata_and_score() -> None:
    attributes: dict[str, Any] = {}
    outputs = [{"content": "x", "metadata": {"source": "a.md"}, "score": 0.5}]
    attach_payload(attributes, kind="RETRIEVER", name="r", inputs=None, outputs=outputs)
    assert attributes["retrieval.documents.0.document.metadata"] == {"source": "a.md"}
    assert attributes["retrieval.documents.0.document.score"] == 0.5


def test_a_trace_with_only_chain_spans_still_has_text() -> None:
    assert _full_text("CHAIN", {"input": "hi"}, {"answer": "hello"}) == (
        '[input] {"input": "hi"}\n[output] {"answer": "hello"}'
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [('{"a": 1}', {"a": 1}), ('"hi"', "hi"), ("[sic] hi", "[sic] hi"), ("hi", "hi"), (None, None)],
)
def test_parse_json(value: Any, expected: Any) -> None:
    assert parse_json(value) == expected


def test_timestamps_are_exact() -> None:
    """Going through a float used to move them by up to 200 ns."""
    assert iso_to_unix_nano("2026-05-22T00:00:00.123457Z") == 1779408000123457000
    assert iso_to_unix_nano("2026-05-22T02:00:00.123457+02:00") == 1779408000123457000
    assert iso_to_unix_nano("not a time") is None
    assert iso_to_unix_nano(None) is None
