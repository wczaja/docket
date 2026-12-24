"""Providers driven through the real SDKs over a fake HTTP transport, so the
errors are the ones the SDKs raise rather than hand-built stand-ins."""

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx
import openai
import pytest

from docket.errors import CredentialError, DetectionError
from docket.llm._anthropic import AnthropicProvider
from docket.llm._openai import OpenAIProvider
from docket.llm.embeddings import OpenAIEmbeddingProvider

_SCHEMA = {
    "type": "object",
    "required": ["positive"],
    "properties": {
        "positive": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}
_Handler = Callable[[dict[str, Any]], httpx.Response]


def _anthropic(handler: _Handler, requests: list[dict[str, Any]]) -> AnthropicProvider:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return handler(body)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    client = anthropic.AsyncAnthropic(api_key="k", max_retries=0, http_client=http)
    return AnthropicProvider(model="some-model", client=client)


def _error(status: int, kind: str, message: str) -> httpx.Response:
    return httpx.Response(
        status, json={"type": "error", "error": {"type": kind, "message": message}}
    )


def _message(content: list[dict[str, Any]], stop_reason: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "some-model",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


_VERDICT = {"type": "tool_use", "id": "t1", "name": "submit", "input": {"positive": True}}


def _rejects_forced_tools(body: dict[str, Any]) -> httpx.Response:
    if body["tool_choice"]["type"] in ("tool", "any"):
        return _error(
            400,
            "invalid_request_error",
            'tool_choice: type "tool" and "any" are not supported for this model.',
        )
    thinking = {"type": "thinking", "thinking": "", "signature": "s"}
    return _message([thinking, _VERDICT], "tool_use")


async def test_anthropic_model_that_rejects_forced_tools_still_works() -> None:
    requests: list[dict[str, Any]] = []
    provider = _anthropic(_rejects_forced_tools, requests)

    for _ in range(2):
        assert await provider.structured_complete("s", "u", _SCHEMA) == {"positive": True}

    # One probe with a forced tool, then `auto` for the rest of the run.
    assert [r["tool_choice"]["type"] for r in requests] == ["tool", "auto", "auto"]
    assert requests[1]["messages"][0]["content"].startswith("u\n\n")
    assert "`submit`" in requests[1]["messages"][0]["content"]
    # These models think first, and thinking counts towards max_tokens.
    assert requests[1]["max_tokens"] > requests[0]["max_tokens"]


async def test_anthropic_other_bad_requests_are_reported_not_retried() -> None:
    requests: list[dict[str, Any]] = []
    provider = _anthropic(
        lambda _: _error(400, "invalid_request_error", "prompt is too long"), requests
    )
    with pytest.raises(DetectionError, match="prompt is too long"):
        await provider.structured_complete("s", "u", _SCHEMA)
    assert len(requests) == 1


async def test_anthropic_plain_text_answer_is_an_error() -> None:
    provider = _anthropic(lambda _: _message([{"type": "text", "text": "No."}], "end_turn"), [])
    with pytest.raises(DetectionError, match="did not emit"):
        await provider.structured_complete("s", "u", _SCHEMA)


@pytest.mark.parametrize(
    ("stop_reason", "message"), [("max_tokens", "ran out of output"), ("refusal", "declined")]
)
async def test_anthropic_cut_off_tool_call_is_not_used(stop_reason: str, message: str) -> None:
    provider = _anthropic(lambda _: _message([_VERDICT], stop_reason), [])
    with pytest.raises(DetectionError, match=message):
        await provider.structured_complete("s", "u", _SCHEMA)


@pytest.mark.parametrize("status", [401, 403])
async def test_anthropic_rejected_key_is_a_credential_error(status: int) -> None:
    provider = _anthropic(lambda _: _error(status, "authentication_error", "invalid x-api-key"), [])
    with pytest.raises(CredentialError, match="invalid x-api-key"):
        await provider.structured_complete("s", "u", _SCHEMA)


@pytest.mark.parametrize("status", [401, 403])
async def test_openai_rejected_key_is_a_credential_error(status: int) -> None:
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(status, json={"error": {"message": "Incorrect API key"}})
        )
    )
    client = openai.AsyncOpenAI(api_key="k", max_retries=0, http_client=http)
    with pytest.raises(CredentialError, match="Incorrect API key"):
        await OpenAIProvider(client=client).structured_complete("s", "u", _SCHEMA)


@pytest.mark.parametrize(
    ("status", "error"), [(500, DetectionError), (400, DetectionError), (401, CredentialError)]
)
async def test_openai_embedding_failure_is_a_docket_error(
    status: int, error: type[Exception]
) -> None:
    """The raw SDK error went uncaught: a traceback in `run`, a dead `serve`."""
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(status, json={"error": {"message": "nope"}})
        )
    )
    client = openai.AsyncOpenAI(api_key="k", max_retries=0, http_client=http)
    with pytest.raises(error, match="nope"):
        await OpenAIEmbeddingProvider(client=client).embed(["text"])
