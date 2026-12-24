"""Tests for the instrumentation context manager.

Most tests mock the instrumentation packages. `test_real_packages_...` uses
the installed ones, with a stub server in place of Phoenix: mocks can't show
that a release no longer works with the installed SDKs.
"""

import gzip
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock, patch

import anthropic
import httpx
import openai
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from docket.errors import ConfigError
from docket.observability.instrumentation import (
    DEFAULT_INSTRUMENTATION_ENDPOINT,
    DEFAULT_PROJECT_NAME,
    _traces_endpoint,
    configure_instrumentation,
)


def test_default_constants() -> None:
    assert DEFAULT_INSTRUMENTATION_ENDPOINT.startswith("http")
    assert DEFAULT_PROJECT_NAME == "docket"


def test_configure_instrumentation_instruments_and_uninstruments() -> None:
    fake_provider = MagicMock(name="tracer_provider")
    fake_anthropic = MagicMock(name="AnthropicInstrumentor")
    fake_openai = MagicMock(name="OpenAIInstrumentor")

    with (
        patch(
            "phoenix.otel.register",
            return_value=fake_provider,
        ) as register_mock,
        patch(
            "openinference.instrumentation.anthropic.AnthropicInstrumentor",
            return_value=fake_anthropic,
        ),
        patch(
            "openinference.instrumentation.openai.OpenAIInstrumentor",
            return_value=fake_openai,
        ),
    ):
        with configure_instrumentation(endpoint="http://test", project_name="test-proj"):
            register_mock.assert_called_once()
            fake_anthropic.instrument.assert_called_once()
            fake_openai.instrument.assert_called_once()
        fake_anthropic.uninstrument.assert_called_once()
        fake_openai.uninstrument.assert_called_once()


def test_configure_instrumentation_can_disable_per_provider() -> None:
    fake_provider = MagicMock(name="tracer_provider")
    fake_anthropic = MagicMock(name="AnthropicInstrumentor")
    fake_openai = MagicMock(name="OpenAIInstrumentor")

    with (
        patch("phoenix.otel.register", return_value=fake_provider),
        patch(
            "openinference.instrumentation.anthropic.AnthropicInstrumentor",
            return_value=fake_anthropic,
        ),
        patch(
            "openinference.instrumentation.openai.OpenAIInstrumentor",
            return_value=fake_openai,
        ),
        configure_instrumentation(
            endpoint="http://test",
            instrument_anthropic=True,
            instrument_openai=False,
        ),
    ):
        fake_anthropic.instrument.assert_called_once()
        fake_openai.instrument.assert_not_called()


def test_configure_instrumentation_cleans_up_on_exception() -> None:
    """If the with-block raises, instrumentors still uninstrument on the way out."""
    fake_provider = MagicMock(name="tracer_provider")
    fake_anthropic = MagicMock(name="AnthropicInstrumentor")
    fake_openai = MagicMock(name="OpenAIInstrumentor")

    with (
        patch("phoenix.otel.register", return_value=fake_provider),
        patch(
            "openinference.instrumentation.anthropic.AnthropicInstrumentor",
            return_value=fake_anthropic,
        ),
        patch(
            "openinference.instrumentation.openai.OpenAIInstrumentor",
            return_value=fake_openai,
        ),
        pytest.raises(RuntimeError, match="boom"),
        configure_instrumentation(endpoint="http://test"),
    ):
        raise RuntimeError("boom")
    fake_anthropic.uninstrument.assert_called_once()
    fake_openai.uninstrument.assert_called_once()


def test_configure_instrumentation_import_failure_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken instrumentation install surfaces as ConfigError, not ImportError."""
    import sys

    # Setting a sys.modules entry to None makes its import raise ImportError.
    monkeypatch.setitem(sys.modules, "phoenix.otel", None)
    with (
        pytest.raises(ConfigError, match="dependencies failed to import"),
        configure_instrumentation(endpoint="http://test"),
    ):
        pass  # pragma: no cover


@pytest.fixture
def collector() -> Iterator[tuple[str, list[tuple[str, bytes]]]]:
    """A server that accepts OTLP over HTTP: (base URL, requests received)."""
    received: list[tuple[str, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            received.append((self.path, body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()
    thread.join()


async def test_real_packages_trace_both_sdks(
    collector: tuple[str, list[tuple[str, bytes]]], capsys: pytest.CaptureFixture[str]
) -> None:
    url, received = collector
    message = {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    choice = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "hi"},
    }
    completion = {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [choice],
    }

    def reply(request: httpx.Request) -> httpx.Response:
        is_openai = request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json=completion if is_openai else message)

    with configure_instrumentation(endpoint=url):
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            await anthropic.AsyncAnthropic(api_key="k", http_client=http).messages.create(
                model="m", max_tokens=1, messages=[{"role": "user", "content": "q"}]
            )
            await openai.AsyncOpenAI(api_key="k", http_client=http).chat.completions.create(
                model="m", messages=[{"role": "user", "content": "q"}]
            )

    # Leaving the block sends what is waiting, so nothing is lost at exit.
    assert {path for path, _ in received} == {"/v1/traces"}
    scopes = {
        scope.scope.name
        for _, body in received
        for resource in ExportTraceServiceRequest.FromString(body).resource_spans
        for scope in resource.scope_spans
        if scope.spans
    }
    assert scopes == {
        "openinference.instrumentation.anthropic",
        "openinference.instrumentation.openai",
    }
    assert capsys.readouterr().out == ""  # stdout is for the report


@pytest.mark.parametrize(
    ("instrumentor", "message"),
    [
        (
            MagicMock(instrument=MagicMock(side_effect=TypeError("unexpected 'module'"))),
            "doesn't work with the installed packages: TypeError: unexpected 'module'",
        ),
        (
            MagicMock(is_instrumented_by_opentelemetry=False),
            "doesn't support the installed SDK version",
        ),
    ],
)
def test_broken_instrumentor_raises_config_error(instrumentor: MagicMock, message: str) -> None:
    with (
        patch("phoenix.otel.register") as register,
        patch(
            "openinference.instrumentation.anthropic.AnthropicInstrumentor",
            return_value=instrumentor,
        ),
        pytest.raises(ConfigError, match=message),
        configure_instrumentation(endpoint="http://test"),
    ):
        pass  # pragma: no cover
    register.return_value.shutdown.assert_called_once()


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://localhost:6006", "http://localhost:6006/v1/traces"),
        ("http://localhost:6006/", "http://localhost:6006/v1/traces"),
        ("https://phoenix.test", "https://phoenix.test/v1/traces"),
        ("http://localhost:6006/v1/traces", "http://localhost:6006/v1/traces"),
        ("https://app.test/s/me", "https://app.test/s/me"),
        ("http://localhost:4317", "http://localhost:4317"),  # OTLP over gRPC
    ],
)
def test_traces_endpoint(endpoint: str, expected: str) -> None:
    assert _traces_endpoint(endpoint) == expected
