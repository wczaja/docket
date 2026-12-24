"""Self-instrumentation: emit OpenInference traces for the triage agent's own runs.

Per design §4.5:

  The triage agent's own runs MUST emit OpenInference traces to a configurable
  backend (`instrumentation_backend` in `docket.yaml`; default: Phoenix,
  on the assumption that an OSS-first user is already running Phoenix locally).

Phase 5 wires this via `arize-phoenix-otel` (the canonical OTLP exporter for
Phoenix) plus `openinference-instrumentation-{anthropic,openai}` so the LLM
provider calls inside detectors and the drafter automatically generate spans.

`configure_instrumentation` is opt-in — the CLI passes `--instrument-to URL`
or the config sets `instrumentation_backend`. Default is off, so unit tests
and CI runs don't try to reach a Phoenix that isn't there.
"""

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from docket.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Iterator

DEFAULT_INSTRUMENTATION_ENDPOINT = "http://localhost:6006"
DEFAULT_PROJECT_NAME = "docket"
_OTLP_GRPC_PORT = 4317


@contextmanager
def configure_instrumentation(
    *,
    endpoint: str = DEFAULT_INSTRUMENTATION_ENDPOINT,
    project_name: str = DEFAULT_PROJECT_NAME,
    instrument_anthropic: bool = True,
    instrument_openai: bool = True,
) -> "Iterator[Any]":
    """Wire OpenInference instrumentation for the duration of a `with` block.

    The instrumentation imports are lazy so a CLI run without
    `--instrument-to` doesn't pull in the heavy transitive deps. When the
    operator explicitly asked for instrumentation but the packages are
    missing, broken, or don't support the installed SDK, that's raised as a
    ConfigError — silently running uninstrumented would hide the
    misconfiguration. On enter, returns the tracer provider so callers can
    attach custom spans if they want. On exit, sends the spans that are
    still waiting.
    """
    try:
        from openinference.instrumentation.anthropic import AnthropicInstrumentor
        from openinference.instrumentation.openai import OpenAIInstrumentor
        from phoenix.otel import register
    except ImportError as e:
        raise ConfigError(
            f"Instrumentation was requested but its dependencies failed to import: {e}. "
            "Reinstall docket-runtime with the openinference-instrumentation-* and "
            "arize-phoenix-otel packages available."
        ) from e

    tracer_provider = register(
        endpoint=_traces_endpoint(endpoint),
        project_name=project_name,
        batch=True,  # otherwise every span blocks the event loop while it is sent
        set_global_tracer_provider=False,  # it is shut down below
        verbose=False,  # the banner would go to stdout, ahead of the report
    )
    requested = [
        instrumentor
        for instrumentor, wanted in (
            (AnthropicInstrumentor, instrument_anthropic),
            (OpenAIInstrumentor, instrument_openai),
        )
        if wanted
    ]
    active: list[Any] = []
    try:
        for instrumentor_cls in requested:
            instrumentor = instrumentor_cls()
            _instrument(instrumentor, tracer_provider)
            active.append(instrumentor)
        yield tracer_provider
    finally:
        for instrumentor in active:
            instrumentor.uninstrument()
        tracer_provider.shutdown()


def _instrument(instrumentor: Any, tracer_provider: Any) -> None:
    advice = "Reinstall docket-runtime in a clean environment, or run without --instrument-to."
    name = type(instrumentor).__name__
    try:
        instrumentor.instrument(tracer_provider=tracer_provider)
    except Exception as e:
        raise ConfigError(
            f"{name} doesn't work with the installed packages: {type(e).__name__}: {e}. {advice}"
        ) from e
    # With an unsupported SDK version, instrument() only logs an error.
    if not instrumentor.is_instrumented_by_opentelemetry:
        raise ConfigError(f"{name} doesn't support the installed SDK version. {advice}")


def _traces_endpoint(endpoint: str) -> str:
    """Turn a server's base URL into its OTLP/HTTP traces URL.

    Without a path, `register` would send gRPC, which Phoenix doesn't accept on
    the port that serves its UI and API.
    """
    url = urlsplit(endpoint)
    if (
        url.scheme in ("http", "https")
        and url.path in ("", "/")
        and url.port != _OTLP_GRPC_PORT
        and not url.query
    ):
        return f"{endpoint.rstrip('/')}/v1/traces"
    return endpoint
