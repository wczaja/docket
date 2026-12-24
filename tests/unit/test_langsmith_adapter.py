"""Unit tests for `LangsmithAdapter` against a mocked HTTP transport."""

import json
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from docket.adapters.trace import langsmith as langsmith_module
from docket.adapters.trace.langsmith import (
    DEFAULT_LANGSMITH_ENDPOINT,
    LangsmithAdapter,
)
from docket.errors import BackendError, WindowTooLargeError
from docket.models.classification import Annotation
from docket.models.trace import OpenInferenceTrace

_PROJECT_ID = "11111111-1111-1111-1111-111111111111"
_SINCE = datetime(2026, 5, 22, tzinfo=UTC)


def _run(**fields: Any) -> dict[str, Any]:
    return {
        "id": "r-1",
        "name": "completion",
        "run_type": "llm",
        "start_time": "2026-05-22T00:00:00Z",
        "end_time": "2026-05-22T00:00:01Z",
        "parent_run_ids": [],
        **fields,
    }


def _page(items: list[dict[str, Any]], next_cursor: str | None = None) -> httpx.Response:
    return httpx.Response(200, json={"items": items, "next_cursor": next_cursor})


async def _decode(*runs: dict[str, Any]) -> OpenInferenceTrace:
    return await _make_adapter(lambda _: _page(list(runs))).get_trace("r-1")


def _make_adapter(
    handler: "httpx._types.RequestHandler",  # type: ignore[name-defined]
    *,
    api_key: str | None = "ls-test",  # noqa: S107
    project: str | None = _PROJECT_ID,
) -> LangsmithAdapter:
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://langsmith.test")
    return LangsmithAdapter(
        endpoint="http://langsmith.test",
        api_key=api_key,
        project=project,
        client=client,
    )


async def test_list_traces_follows_the_cursor() -> None:
    """The API ignores `offset`, which the adapter used to send: it fetched the
    first page over and over and reported 350 traces as 100."""
    bodies: list[dict[str, Any]] = []
    ids = [f"t-{i}" for i in range(350)]

    def handler(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/api/v2/traces/query")
        body = json.loads(request.read())
        bodies.append(body)
        start = int(body.get("cursor", "0"))
        page = [{"root_run": {"id": t, "trace_id": t}} for t in ids[start : start + 100]]
        return _page(page, str(start + 100) if start + 100 < len(ids) else None)

    until = datetime(2026, 5, 22, 1, tzinfo=UTC)
    assert await _make_adapter(handler).list_traces(_SINCE, until) == ids
    assert len(bodies) == 4
    assert bodies[0] == {
        "project_id": _PROJECT_ID,
        "min_start_time": "2026-05-22T00:00:00Z",
        "max_start_time": "2026-05-22T01:00:00Z",
        "selects": ["ID", "TRACE_ID"],
        "page_size": 100,
    }


async def test_too_many_traces_or_runs_is_an_error_not_a_short_list() -> None:
    adapter = _make_adapter(lambda _: _page([_run()], "more"))
    with pytest.raises(WindowTooLargeError, match="more than 5000 traces"):
        await adapter.list_traces(_SINCE)
    with pytest.raises(BackendError, match="more than 5000 runs") as excinfo:
        await adapter.get_trace("r-1")
    assert not isinstance(excinfo.value, WindowTooLargeError)


@pytest.mark.parametrize("project", ["my-project", None])
async def test_list_traces_resolves_project_name_to_uuid(project: str | None) -> None:
    lookups: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/sessions":
            lookups.append(request.url.params["name"])
            return httpx.Response(200, json=[{"id": _PROJECT_ID, "name": lookups[-1]}])
        assert json.loads(request.read())["project_id"] == _PROJECT_ID
        return _page([])

    adapter = _make_adapter(handler, project=project)
    await adapter.list_traces(_SINCE)
    await adapter.list_traces(_SINCE)
    assert lookups == [project or "default"]  # cached after the first


async def test_list_traces_raises_when_project_not_found() -> None:
    adapter = _make_adapter(lambda _: httpx.Response(200, json=[]), project="ghost")
    with pytest.raises(BackendError, match="'ghost' not found"):
        await adapter.list_traces(_SINCE)


async def test_get_trace_retries_on_429() -> None:
    """A transient 429 on the read path is retried; the second attempt
    succeeds. Retry-After: 0 keeps the shared helper from sleeping."""
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="slow down")
        return _page([_run()])

    trace = await _make_adapter(handler).get_trace("r-1")
    assert len(calls) == 2
    assert trace.trace_id == "r-1"


async def test_annotate_trace_retries_on_429() -> None:
    """A transient 429 on the feedback write is retried; the deterministic
    feedback id makes the retry a safe upsert."""
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="slow down")
        return httpx.Response(201, json={})

    adapter = _make_adapter(handler)
    annotation = Annotation(
        trace_id="r-1",
        run_id="run-1",
        rubric_version="agents-builtin@1.0.0",
        mode_id="hallucination",
        positive=True,
        severity="critical",
    )
    await adapter.annotate_trace("r-1", annotation)
    assert len(calls) == 2


async def test_get_trace_surfaces_429_after_max_attempts() -> None:
    """If 429 persists across all retry attempts, the final response is surfaced."""
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, headers={"Retry-After": "0"}, text="still throttled")

    adapter = _make_adapter(handler)
    with pytest.raises(BackendError, match="429"):
        await adapter.get_trace("r-1")
    assert len(calls) == 8  # the shared helper's default max_attempts


async def test_list_traces_raises_on_http_error() -> None:
    # 500 is terminal (the shared helper only retries 502/503/504 + 429).
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="langsmith unavailable")

    adapter = _make_adapter(handler)
    with pytest.raises(BackendError, match="failed with 500"):
        await adapter.list_traces(datetime(2026, 5, 22, tzinfo=UTC))


async def test_get_trace_translates_llm_run() -> None:
    trace = await _decode(
        _run(
            extra={"invocation_params": {"model": "gpt-4o-mini"}},
            inputs={"messages": [{"role": "user", "content": "What is 2+2?"}]},
            outputs={"generations": [[{"message": {"role": "assistant", "content": "Four."}}]]},
            total_tokens=15,
        )
    )
    (span,) = trace.spans
    assert span.kind == "LLM"
    assert span.llm_model_name == "gpt-4o-mini"
    assert span.llm_token_count_total == 15
    assert [(m.role, m.content) for m in span.llm_input_messages] == [("user", "What is 2+2?")]
    assert [(m.role, m.content) for m in span.llm_output_messages] == [("assistant", "Four.")]


async def test_get_trace_reads_the_model_name_from_metadata() -> None:
    trace = await _decode(_run(extra={"metadata": {"ls_model_name": "some-model"}}))
    assert trace.spans[0].llm_model_name == "some-model"


async def test_get_trace_translates_tool_run() -> None:
    trace = await _decode(
        _run(name="get_weather", run_type="tool", inputs={"city": "Paris"}, outputs="Sunny, 21C")
    )
    (span,) = trace.spans
    assert span.kind == "TOOL"
    assert span.tool_name == "get_weather"
    assert span.tool_parameters == {"city": "Paris"}
    assert span.tool_output == "Sunny, 21C"


async def test_get_trace_reads_every_page_of_runs_once() -> None:
    """A 121-run trace used to become 6,001 spans: `offset` was ignored, so the
    first page came back until the page cap."""
    runs = [_run(id="root", run_type="chain")] + [
        _run(id=f"child-{i}", parent_run_ids=["root"]) for i in range(120)
    ]
    runs.append(_run(id="grandchild", parent_run_ids=["root", "child-0"], run_type="tool"))

    def handler(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("GET", "/api/v2/traces/root/runs")
        assert request.url.params["project_id"] == _PROJECT_ID
        # Only the ID comes back unless the fields are asked for.
        assert {"INPUTS", "OUTPUTS", "PARENT_RUN_IDS"} <= set(
            request.url.params.get_list("selects")
        )
        start = int(request.url.params.get("cursor", "0"))
        return _page(runs[start : start + 100], "100" if start == 0 else None)

    trace = await _make_adapter(handler).get_trace("root")
    assert [s.span_id for s in trace.spans] == [r["id"] for r in runs]
    assert trace.spans[0].parent_span_id is None
    assert trace.spans[1].parent_span_id == "root"
    assert trace.spans[-1].parent_span_id == "child-0"


@pytest.mark.parametrize(
    ("fields", "code", "message"),
    [
        ({"error": "op rejected"}, "ERROR", "op rejected"),
        ({"status": "ERROR"}, "ERROR", None),
        ({"status": "SUCCESS"}, "OK", None),
        ({"status": "PENDING"}, "UNSET", None),
        ({}, "UNSET", None),  # matches Phoenix (M-9)
    ],
)
async def test_get_trace_maps_status(
    fields: dict[str, Any], code: str, message: str | None
) -> None:
    status = (await _decode(_run(**fields))).spans[0].status
    assert (status.code, status.message) == (code, message)


async def test_get_trace_with_no_runs_is_not_found() -> None:
    with pytest.raises(BackendError, match="not found in project"):
        await _decode()


async def test_get_trace_rejects_an_unexpected_body() -> None:
    adapter = _make_adapter(lambda _: httpx.Response(200, json={"runs": []}))
    with pytest.raises(BackendError, match="non-list items"):
        await adapter.get_trace("r-1")


async def test_get_trace_raises_on_404() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    adapter = _make_adapter(handler)
    with pytest.raises(BackendError, match="failed with 404.*needs LangSmith 0.16"):
        await adapter.get_trace("missing")


async def test_get_trace_non_json_raises() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"<html>oops</html>",
            headers={"content-type": "text/html"},
        )

    adapter = _make_adapter(handler)
    with pytest.raises(BackendError, match="non-JSON"):
        await adapter.get_trace("run-1")


async def test_annotate_trace_posts_feedback() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.read().decode())
        return httpx.Response(201, json={"id": "feedback-1"})

    adapter = _make_adapter(handler)
    annotation = Annotation(
        trace_id="run-1",
        run_id="r-7",
        rubric_version="agents-builtin@1.0.0",
        mode_id="hallucination",
        positive=True,
        severity="critical",
        confidence=0.912345,
        excerpt="The capital of France is Tokyo.",
    )
    await adapter.annotate_trace("run-1", annotation)
    assert captured["path"] == "/api/v1/feedback"
    body = captured["body"]
    assert body["run_id"] == "run-1"
    assert body["key"] == "docket:hallucination"
    assert body["value"] == "positive"
    assert body["score"] == 0.9123  # LangSmith rejects more than 4 decimals
    # LangSmith can't store feedback without the project it belongs to.
    assert body["session_id"] == _PROJECT_ID
    assert body["extra"]["idempotency_key"].startswith("run-1|r-7|")
    # Client-supplied feedback id derived from the idempotency key (upsert key).
    assert body["id"] == str(uuid.uuid5(uuid.NAMESPACE_URL, annotation.idempotency_key()))


async def test_annotate_trace_feedback_id_is_idempotent_and_run_scoped() -> None:
    ids_sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids_sent.append(json.loads(request.read().decode())["id"])
        return httpx.Response(201, json={})

    adapter = _make_adapter(handler)
    annotation = Annotation(
        trace_id="run-1",
        run_id="r-1",
        rubric_version="agents-builtin@1.0.0",
        mode_id="hallucination",
        positive=True,
        severity="critical",
    )
    await adapter.annotate_trace("run-1", annotation)
    await adapter.annotate_trace("run-1", annotation)
    other_run = annotation.model_copy(update={"run_id": "r-2"})
    await adapter.annotate_trace("run-1", other_run)
    assert ids_sent[0] == ids_sent[1]  # re-run upserts the same feedback
    assert ids_sent[2] != ids_sent[0]  # a different run_id is new feedback


async def test_default_client_sets_api_key_header() -> None:
    """The lazily-built default client includes x-api-key. The MockTransport
    path doesn't exercise this — it injects an already-built client — so we
    spot-check it directly here."""
    adapter = LangsmithAdapter(api_key="ls-test")  # noqa: S106
    client = adapter._get_client()  # type: ignore[attr-defined]  # noqa: SLF001
    assert client.headers.get("x-api-key") == "ls-test"
    await adapter.close()


async def test_annotate_trace_writes_negative_value() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.read().decode())
        return httpx.Response(201, json={})

    adapter = _make_adapter(handler)
    annotation = Annotation(
        trace_id="r-1",
        run_id="r",
        rubric_version="v",
        mode_id="m",
        positive=False,
        severity="low",
    )
    await adapter.annotate_trace("r-1", annotation)
    assert captured["body"]["value"] == "negative"


async def test_annotate_trace_raises_on_http_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server boom")

    adapter = _make_adapter(handler)
    annotation = Annotation(
        trace_id="t",
        run_id="r",
        rubric_version="v",
        mode_id="m",
        positive=False,
        severity="low",
    )
    with pytest.raises(BackendError, match="feedback POST failed"):
        await adapter.annotate_trace("t", annotation)


async def test_search_traces_raises_not_implemented() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    adapter = _make_adapter(handler)
    with pytest.raises(NotImplementedError, match="semantic search"):
        await adapter.search_traces("query")


async def test_default_client_constructed_lazily() -> None:
    adapter = LangsmithAdapter(api_key="ls-test")  # noqa: S106
    assert adapter._client is None  # type: ignore[attr-defined]  # noqa: SLF001
    client = adapter._get_client()  # type: ignore[attr-defined]  # noqa: SLF001
    assert isinstance(client, httpx.AsyncClient)
    await adapter.close()
    assert adapter._client is None  # type: ignore[attr-defined]  # noqa: SLF001


async def test_close_when_never_used_is_safe() -> None:
    adapter = LangsmithAdapter()
    await adapter.close()


def test_default_endpoint_points_at_cloud() -> None:
    assert DEFAULT_LANGSMITH_ENDPOINT == "https://api.smith.langchain.com"


async def test_mark_trace_processed_posts_sentinel_feedback() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.read().decode())
        return httpx.Response(200, json={"ok": True})

    adapter = _make_adapter(handler)
    await adapter.mark_trace_processed("t-42", run_id="run-abc", rubric_version="agents/v1@1")
    assert captured["path"] == "/api/v1/feedback"
    assert captured["body"]["key"] == "docket:processed"
    assert captured["body"]["run_id"] == "t-42"
    assert captured["body"]["extra"]["run_id"] == "run-abc"
    assert captured["body"]["session_id"] == _PROJECT_ID
    # Deterministic client-supplied id so re-marking the same trace upserts.
    expected_key = "t-42|run-abc|agents/v1@1|docket:processed"
    assert captured["body"]["id"] == str(uuid.uuid5(uuid.NAMESPACE_URL, expected_key))


async def test_list_processed_trace_ids_reads_markers_written_after_the_window() -> None:
    """Markers are written when a trace is processed, normally after the window
    has ended. They used to be filtered by the window's end, so none was found."""
    markers = [
        {"run_id": f"t-{i}", "extra": {"run_id": "run-abc" if i % 2 else "run-OTHER"}}
        for i in range(150)
    ]
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/feedback"
        params = dict(request.url.params)
        seen.append(params)
        start = int(params["offset"])
        return httpx.Response(200, json=markers[start : start + 100])

    processed = await _make_adapter(handler).list_processed_trace_ids(
        run_id="run-abc", since=_SINCE, until=datetime(2026, 5, 22, 1, tzinfo=UTC)
    )
    assert processed == {f"t-{i}" for i in range(1, 150, 2)}
    assert seen[0] == {
        "key": "docket:processed",
        "session": _PROJECT_ID,
        "min_created_at": "2026-05-22T00:00:00Z",
        "limit": "100",
        "offset": "0",
    }


async def test_list_processed_trace_ids_never_returns_a_short_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(langsmith_module, "_MAX_MARKER_PAGES", 2)
    full_page = [{"run_id": "t", "extra": {}}] * 100
    adapter = _make_adapter(lambda _: httpx.Response(200, json=full_page))
    with pytest.raises(BackendError, match="more than 200 checkpoint markers"):
        await adapter.list_processed_trace_ids(run_id="r", since=_SINCE)


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(200, json={"feedbacks": []}), "non-list"),
        (httpx.Response(200, text="<html>"), "non-JSON"),
        (httpx.Response(500, text="down"), "failed with 500"),
    ],
)
async def test_list_processed_trace_ids_rejects_bad_responses(
    response: httpx.Response, message: str
) -> None:
    with pytest.raises(BackendError, match=message):
        await _make_adapter(lambda _: response).list_processed_trace_ids(run_id="r", since=_SINCE)


async def test_list_processed_trace_ids_returns_empty_for_unknown_run() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[])

    adapter = _make_adapter(handler)
    out = await adapter.list_processed_trace_ids(
        run_id="never-seen",
        since=datetime(2026, 5, 22, tzinfo=UTC),
    )
    assert out == set()


async def test_mark_trace_processed_raises_on_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="langsmith outage")

    adapter = _make_adapter(handler)
    with pytest.raises(BackendError, match="sentinel"):
        await adapter.mark_trace_processed("t-1", run_id="r", rubric_version="agents/v1@1")


async def test_naive_timestamp_is_treated_as_utc() -> None:
    """Offset-less timestamps normalize identically to their Z-suffixed twin
    regardless of host timezone (M-5)."""
    (span,) = (await _decode(_run(start_time="2026-05-22T00:00:00"))).spans
    expected_ns = int(_SINCE.timestamp()) * 1_000_000_000
    assert span.start_time_unix_nano == expected_ns
    assert span.end_time_unix_nano == expected_ns + 1_000_000_000


async def test_unparseable_start_time_yields_zero_duration() -> None:
    """An unparseable start timestamp falls back to the end timestamp
    (zero-duration span), never epoch / a ~56-year latency (M-5)."""
    trace = await _decode(_run(start_time="not-a-timestamp"))
    span = trace.spans[0]
    assert span.start_time_unix_nano == span.end_time_unix_nano
    assert trace.to_trace_like().metrics["latency_ms"] == 0.0


async def test_run_with_no_parseable_timestamps_is_skipped() -> None:
    """Runs where both timestamps are unparseable are dropped rather than
    fabricating epoch values (M-5)."""
    bad = _run(id="bad", start_time="garbage", end_time=None)
    trace = await _decode(_run(id="root"), bad)
    assert [s.span_id for s in trace.spans] == ["root"]
    with pytest.raises(BackendError, match="no spans with parseable timestamps"):
        await _decode(bad)


async def test_annotation_note_cannot_clobber_provenance_run_id() -> None:
    """A note keyed `run_id` must not override the provenance run_id (m-7)."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.read().decode())
        return httpx.Response(201, json={})

    adapter = _make_adapter(handler)
    annotation = Annotation(
        trace_id="r-1",
        run_id="run-real",
        rubric_version="v",
        mode_id="m",
        positive=True,
        severity="low",
        notes={"run_id": "run-EVIL", "color": "blue"},
    )
    await adapter.annotate_trace("r-1", annotation)
    assert captured["body"]["extra"]["run_id"] == "run-real"
    assert captured["body"]["extra"]["color"] == "blue"


async def test_error_response_body_is_redacted() -> None:
    """Trace content echoed back in error bodies must be redacted before it
    lands in a BackendError message (M-17)."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad request: user jane.doe@example.com")

    adapter = _make_adapter(handler)
    with pytest.raises(BackendError, match=r"\[REDACTED_EMAIL\]") as excinfo:
        await adapter.get_trace("r-1")
    assert "jane.doe@example.com" not in str(excinfo.value)
