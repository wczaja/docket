"""Unit tests for `PhoenixAdapter` against a mocked HTTP transport.

The response shapes below were copied from a real Phoenix. A mock can only
confirm what we already believe about the API, though, so anything that is a
claim about Phoenix itself belongs in `tests/contract/test_phoenix_contract.py`,
which runs against a real server.
"""

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from docket.adapters.trace import phoenix as phoenix_module
from docket.adapters.trace.phoenix import PhoenixAdapter
from docket.errors import BackendError
from docket.models.classification import Annotation

_SINCE = datetime(2026, 5, 22, tzinfo=UTC)
_SPANS = "/v1/projects/default/spans"
_TRACES = "/v1/projects/default/traces"
_ANNOTATIONS = "/v1/projects/default/span_annotations"

Handler = Callable[[httpx.Request], httpx.Response]


def _make_adapter(handler: Handler, *, project: str | None = None) -> PhoenixAdapter:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://phoenix.test"
    )
    return PhoenixAdapter(base_url="http://phoenix.test", project=project, client=client)


def _page(data: list[dict[str, Any]], next_cursor: str | None = None) -> httpx.Response:
    return httpx.Response(200, json={"data": data, "next_cursor": next_cursor})


def _trace(trace_id: str, start: str = "2026-05-22T00:00:00+00:00") -> dict[str, Any]:
    return {"trace_id": trace_id, "start_time": start, "end_time": start, "spans": None}


def _span(span_id: str = "s-1", trace_id: str = "t-1", **overrides: Any) -> dict[str, Any]:
    return {
        "name": "step",
        "context": {"trace_id": trace_id, "span_id": span_id},
        "span_kind": "UNKNOWN",
        "parent_id": None,
        "start_time": "2026-05-22T00:00:00+00:00",
        "end_time": "2026-05-22T00:00:01+00:00",
        "status_code": "UNSET",
        "status_message": "",
        "attributes": {},
        "events": [],
        **overrides,
    }


def _always(response: httpx.Response) -> Handler:
    return lambda _request: response


def _annotation(**overrides: Any) -> Annotation:
    return Annotation(
        **{
            "trace_id": "t-1",
            "run_id": "run-1",
            "rubric_version": "agents-builtin@1.0.0",
            "mode_id": "hallucination",
            "positive": True,
            "severity": "critical",
            **overrides,
        }
    )


# --- list_traces -------------------------------------------------------------


async def test_list_traces_sends_the_window_and_returns_ids() -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return _page([_trace("t-1"), _trace("t-2")])

    adapter = _make_adapter(handler)
    assert await adapter.list_traces(_SINCE, datetime(2026, 5, 22, 1, tzinfo=UTC)) == ["t-1", "t-2"]
    [url] = seen
    assert url.path == _TRACES
    assert url.params["start_time"] == "2026-05-22T00:00:00Z"
    assert url.params["end_time"] == "2026-05-22T01:00:00Z"
    assert (url.params["sort"], url.params["order"]) == ("start_time", "asc")


async def test_list_traces_omits_end_time_for_an_open_window() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "end_time" not in request.url.params
        return _page([_trace("t-1")])

    assert await _make_adapter(handler).list_traces(_SINCE) == ["t-1"]


async def test_list_traces_resumes_at_the_last_start_time() -> None:
    """Paging restarts at the last start time (not the cursor) and drops re-read ties."""
    starts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert "cursor" not in request.url.params
        starts.append(request.url.params["start_time"])
        if len(starts) == 1:
            page = [
                _trace("t-1", "2026-05-22T00:00:01+00:00"),
                _trace("t-2", "2026-05-22T00:00:02Z"),
            ]
            return _page(page, "cursor-1")
        return _page([_trace("t-2", "2026-05-22T00:00:02Z"), _trace("t-3", "2026-05-22T00:00:02Z")])

    assert await _make_adapter(handler).list_traces(_SINCE) == ["t-1", "t-2", "t-3"]
    assert starts == ["2026-05-22T00:00:00Z", "2026-05-22T00:00:02Z"]


async def test_list_traces_refuses_to_skip_a_page_of_identical_start_times() -> None:
    adapter = _make_adapter(_always(_page([_trace("t-1"), _trace("t-2")], "more")))
    with pytest.raises(BackendError, match="share the start time"):
        await adapter.list_traces(_SINCE)


@pytest.mark.parametrize("method", ["list_traces", "list_processed_trace_ids"])
async def test_listing_and_resuming_stop_at_the_same_number_of_traces(method: str) -> None:
    calls = page_size = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls, page_size
        calls += 1
        page_size = int(request.url.params["limit"])
        starts = (_SINCE + timedelta(minutes=calls, seconds=i) for i in range(2))
        return _page([_trace(f"t-{s}", s.isoformat()) for s in starts], "more")

    kwargs = {"run_id": "run-1"} if method == "list_processed_trace_ids" else {}
    with pytest.raises(BackendError, match="narrow the time window"):
        await getattr(_make_adapter(handler), method)(since=_SINCE, **kwargs)
    assert calls * page_size == 50_000


async def test_list_traces_retries_on_429() -> None:
    """A transient 429 on a read is retried; Retry-After: 0 keeps the shared
    helper from sleeping (M-1)."""
    responses = [httpx.Response(429, headers={"Retry-After": "0"}), _page([_trace("t-1")])]
    assert await _make_adapter(lambda _r: responses.pop(0)).list_traces(_SINCE) == ["t-1"]
    assert responses == []


# --- project selection -------------------------------------------------------


async def test_project_name_is_escaped_in_the_path() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.raw_path.startswith(b"/v1/projects/my%20app%2F..%2Fx/traces?")
        return _page([_trace("t-1")])

    assert await _make_adapter(handler, project="my app/../x").list_traces(_SINCE) == ["t-1"]


def _projects_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/v1/projects":
        return _page([{"name": "default"}, {"name": "my-app"}])
    return _page([])


async def test_empty_default_project_names_the_other_projects(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="docket"):
        assert await _make_adapter(_projects_handler).list_traces(_SINCE) == []
    assert "my-app" in caplog.text
    assert "--phoenix-project" in caplog.text


async def test_empty_chosen_project_is_quiet(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="docket"):
        adapter = _make_adapter(_projects_handler, project="default")
        assert await adapter.list_traces(_SINCE) == []
    assert caplog.text == ""


async def test_failure_to_list_projects_does_not_fail_an_empty_window() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403) if request.url.path == "/v1/projects" else _page([])

    assert await _make_adapter(handler).list_traces(_SINCE) == []


async def test_missing_project_error_says_how_to_choose_one() -> None:
    adapter = _make_adapter(_always(httpx.Response(404, text="Project not found")), project="typo")
    with pytest.raises(BackendError, match=r"'typo'.*PHOENIX_PROJECT_NAME"):
        await adapter.list_traces(_SINCE)


# --- get_trace ---------------------------------------------------------------


async def test_get_trace_decodes_a_span() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == _SPANS
        assert request.url.params["trace_id"] == "t-1"
        return _page(
            [
                _span(
                    span_kind="LLM",
                    parent_id="s-0",
                    status_code="ERROR",
                    status_message="boom",
                    attributes={
                        "llm.model_name": "some-model",
                        "llm.output_messages.0.message.role": "assistant",
                        "llm.output_messages.0.message.content": "hello",
                    },
                    events=[
                        {
                            "name": "exception",
                            "timestamp": "2026-05-22T00:00:00.000005+00:00",
                            "attributes": {"exception.message": "boom"},
                        }
                    ],
                )
            ]
        )

    trace = await _make_adapter(handler).get_trace("t-1")
    [span] = trace.spans
    start_ns = int(_SINCE.timestamp()) * 1_000_000_000
    assert (trace.trace_id, span.span_id, span.parent_span_id) == ("t-1", "s-1", "s-0")
    assert span.kind == "LLM"  # Phoenix moves the kind out of the attributes
    assert span.llm_model_name == "some-model"
    assert trace.to_trace_like().final_response == "hello"
    assert (span.status.code, span.status.message) == ("ERROR", "boom")
    assert span.start_time_unix_nano == start_ns
    assert span.end_time_unix_nano == start_ns + 1_000_000_000
    assert span.events[0].time_unix_nano == start_ns + 5_000
    assert span.events[0].attributes == {"exception.message": "boom"}


async def test_split_json_attributes_are_regrouped() -> None:
    """Phoenix returns `tool.parameters` as one key per leaf. Left that way,
    the tool-call detector sees a call with no arguments."""
    attributes = {
        "tool.parameters.path": "/a",
        "tool.parameters.opts.force": True,
        "tool.parameters.edits.0.line": 1,
        "tool.parameters.edits.1.line": 2,
        "tool.parameters.tags": ["x", "y"],
        "metadata.team": "ops",
        "retrieval.documents.0.document.content": "Paris",
        "retrieval.documents.0.document.metadata.source": "wiki",
    }
    adapter = _make_adapter(_always(_page([_span(span_kind="TOOL", attributes=attributes)])))
    [span] = (await adapter.get_trace("t-1")).spans
    assert span.tool_parameters == {
        "path": "/a",
        "opts": {"force": True},
        "edits": [{"line": 1}, {"line": 2}],
        "tags": ["x", "y"],
    }
    assert span.attributes["metadata"] == {"team": "ops"}
    assert span.retrieval_documents[0].metadata == {"source": "wiki"}


async def test_json_attribute_with_a_dotted_key_loses_nothing() -> None:
    attributes = {"tool.parameters.a": 1, "tool.parameters.a.b": 2}
    adapter = _make_adapter(_always(_page([_span(attributes=attributes)])))
    [span] = (await adapter.get_trace("t-1")).spans
    assert span.tool_parameters == {"a": 1, "a.b": 2}


async def test_get_trace_returns_spans_oldest_first_across_pages() -> None:
    late = _span("s-3", start_time="2026-05-22T00:00:09Z", end_time="2026-05-22T00:00:10Z")

    def handler(request: httpx.Request) -> httpx.Response:
        # Phoenix returns the most recently ingested span first.
        if "cursor" not in request.url.params:
            return _page([late, _span("s-2")], "cursor-1")
        assert request.url.params["cursor"] == "cursor-1"
        return _page([_span("s-1")])

    trace = await _make_adapter(handler).get_trace("t-1")
    assert [s.span_id for s in trace.spans] == ["s-1", "s-2", "s-3"]


async def test_get_trace_raises_when_empty() -> None:
    with pytest.raises(BackendError, match="returned no spans"):
        await _make_adapter(_always(_page([]))).get_trace("missing")


async def test_get_trace_rejects_spans_from_other_traces() -> None:
    """Phoenix before 13.9 ignores the trace_id filter and returns everything."""
    spans = [_span("s-1", "t-1"), _span("s-2", "t-OTHER")]
    with pytest.raises(BackendError, match="ignored the trace_id filter"):
        await _make_adapter(_always(_page(spans))).get_trace("t-1")


async def test_get_trace_raises_on_page_cap() -> None:
    with pytest.raises(BackendError, match="safety cap"):
        await _make_adapter(_always(_page([_span()], "again"))).get_trace("t-1")


# --- timestamps --------------------------------------------------------------


async def test_naive_timestamp_is_treated_as_utc() -> None:
    """Offset-less timestamps normalize identically to their Z-suffixed twin
    regardless of host timezone (M-5)."""
    node = _span(start_time="2026-05-22T00:00:00", end_time="2026-05-22T00:00:01Z")
    [span] = (await _make_adapter(_always(_page([node]))).get_trace("t-1")).spans
    assert span.start_time_unix_nano == int(_SINCE.timestamp()) * 1_000_000_000
    assert span.end_time_unix_nano == span.start_time_unix_nano + 1_000_000_000


async def test_timestamps_keep_microsecond_precision() -> None:
    node = _span(start_time="2026-05-22T00:00:00.123457Z", end_time="2026-05-22T00:00:00.923457Z")
    trace = await _make_adapter(_always(_page([node]))).get_trace("t-1")
    assert trace.spans[0].start_time_unix_nano % 1_000_000_000 == 123_457_000
    assert trace.to_trace_like().metrics["latency_ms"] == 800.0


async def test_unparseable_start_time_yields_zero_duration() -> None:
    """An unparseable start timestamp falls back to the end timestamp
    (zero-duration span), never epoch / a ~56-year latency (M-5)."""
    adapter = _make_adapter(_always(_page([_span(start_time="not-a-timestamp")])))
    trace = await adapter.get_trace("t-1")
    assert trace.spans[0].start_time_unix_nano == trace.spans[0].end_time_unix_nano
    assert trace.to_trace_like().metrics["latency_ms"] == 0.0


async def test_span_with_no_parseable_timestamps_is_skipped() -> None:
    """Spans where both timestamps are unparseable are dropped rather than
    fabricating epoch values; a trace with no usable spans raises (M-5)."""
    bad = _span("s-bad", start_time="garbage", end_time="also-garbage")
    trace = await _make_adapter(_always(_page([bad, _span("s-good")]))).get_trace("t-1")
    assert [s.span_id for s in trace.spans] == ["s-good"]
    with pytest.raises(BackendError, match="returned no spans"):
        await _make_adapter(_always(_page([bad]))).get_trace("t-1")


# --- annotations and checkpoints ---------------------------------------------


class _AnnotationServer:
    """Answers span lookups and records what is POSTed to /v1/span_annotations."""

    def __init__(self, spans: list[dict[str, Any]], *responses: httpx.Response) -> None:
        self.spans = spans
        self.responses = list(responses)
        self.posted: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            assert request.url.path == _SPANS
            roots_only = request.url.params.get("parent_id") == "null"
            return _page([s for s in self.spans if not (roots_only and s["parent_id"])])
        assert request.url.path == "/v1/span_annotations"
        self.posted.append(json.loads(request.read())["data"][0])
        return self.responses.pop(0) if self.responses else httpx.Response(200, json={"data": []})


async def test_annotate_trace_targets_the_earliest_root_span() -> None:
    server = _AnnotationServer(
        [
            _span("s-child", parent_id="s-root"),
            _span("s-late-root", start_time="2026-05-22T00:00:05Z"),
            _span("s-root"),
        ]
    )
    annotation = _annotation(confidence=0.9, excerpt="suspicious")
    await _make_adapter(server).annotate_trace("t-1", annotation)
    [record] = server.posted
    assert record["span_id"] == "s-root"
    assert record["name"] == "docket:hallucination"
    assert record["identifier"] == annotation.idempotency_key()
    assert record["result"] == {"label": "positive", "score": 0.9, "explanation": "suspicious"}
    assert record["metadata"]["run_id"] == "run-1"
    assert record["metadata"]["idempotency_key"] == annotation.idempotency_key()


async def test_annotate_trace_uses_the_earliest_span_when_the_root_is_elsewhere() -> None:
    server = _AnnotationServer(
        [
            _span("s-2", parent_id="s-1", start_time="2026-05-22T00:00:01Z"),
            _span("s-1", parent_id="in-another-service"),
        ]
    )
    await _make_adapter(server).annotate_trace("t-1", _annotation())
    assert server.posted[0]["span_id"] == "s-1"


async def test_annotate_trace_identifier_is_idempotent_and_run_scoped() -> None:
    server = _AnnotationServer([_span()])
    adapter = _make_adapter(server)
    for run_id in ("run-1", "run-1", "run-2"):
        await adapter.annotate_trace("t-1", _annotation(run_id=run_id))
    first, again, other_run = (r["identifier"] for r in server.posted)
    assert first == again  # re-run upserts the same record
    assert other_run != first  # a different run_id is a new record


async def test_annotate_trace_raises_when_the_trace_has_no_spans() -> None:
    with pytest.raises(BackendError, match="root span"):
        await _make_adapter(_AnnotationServer([])).annotate_trace("t-1", _annotation())


async def test_annotate_trace_raises_on_http_error() -> None:
    server = _AnnotationServer([_span()], httpx.Response(500, text="server boom"))
    with pytest.raises(BackendError, match="annotation POST failed"):
        await _make_adapter(server).annotate_trace("t-1", _annotation())


async def test_annotate_trace_retries_on_429() -> None:
    """The deterministic identifier makes the retry a safe upsert (M-1)."""
    server = _AnnotationServer([_span()], httpx.Response(429, headers={"Retry-After": "0"}))
    await _make_adapter(server).annotate_trace("t-1", _annotation())
    assert len(server.posted) == 2


async def test_annotation_note_cannot_clobber_provenance_run_id() -> None:
    """A note keyed `run_id` must not override the provenance run_id (m-7)."""
    server = _AnnotationServer([_span()])
    notes = {"run_id": "run-EVIL", "color": "blue"}
    await _make_adapter(server).annotate_trace("t-1", _annotation(run_id="run-real", notes=notes))
    assert server.posted[0]["metadata"]["run_id"] == "run-real"
    assert server.posted[0]["metadata"]["color"] == "blue"


async def test_mark_trace_processed_writes_sentinel_annotation() -> None:
    server = _AnnotationServer([_span("s-root", "t-42")])
    await _make_adapter(server).mark_trace_processed(
        "t-42", run_id="run-abc", rubric_version="agents/v1@1"
    )
    [record] = server.posted
    assert record["name"] == "docket:processed"
    assert record["span_id"] == "s-root"
    assert record["identifier"] == "t-42|run-abc|agents/v1@1|docket:processed"
    assert record["metadata"] == {"run_id": "run-abc", "rubric_version": "agents/v1@1"}


async def test_mark_trace_processed_raises_on_error() -> None:
    server = _AnnotationServer([_span()], httpx.Response(500, text="phoenix down"))
    with pytest.raises(BackendError, match="sentinel"):
        await _make_adapter(server).mark_trace_processed("t-1", run_id="r", rubric_version="v")


async def test_list_processed_trace_ids_matches_run_id_in_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(phoenix_module, "_ANNOTATION_SPAN_ID_BATCH", 2)
    batches: list[list[str]] = []
    sentinels = {
        "s-1": {"name": "docket:processed", "metadata": {"run_id": "run-abc"}},
        "s-2": {"name": "docket:processed", "metadata": {"run_id": "run-OTHER"}},
        "s-3": {"name": "docket:processed", "metadata": {"run_id": "run-abc"}},
        "s-4": {"name": "someone-else", "metadata": {"run_id": "run-abc"}},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.path == _TRACES:
            assert params["include_spans"] == "true"
            assert params["start_time"] == "2026-05-22T00:00:00Z"
            return _page(
                [
                    {**_trace(f"t-{i}"), "spans": [{"span_id": f"s-{i}", "parent_id": None}]}
                    for i in range(1, 5)
                ]
                + [{**_trace("t-no-spans"), "spans": []}]
            )
        assert request.url.path == _ANNOTATIONS
        assert params["include_annotation_names"] == "docket:processed"
        batches.append(params.get_list("span_ids"))
        return _page([{"span_id": s, **sentinels[s]} for s in batches[-1]])

    adapter = _make_adapter(handler)
    assert await adapter.list_processed_trace_ids(run_id="run-abc", since=_SINCE) == {"t-1", "t-3"}
    assert batches == [["s-1", "s-2"], ["s-3", "s-4"]]


async def test_list_processed_trace_ids_empty_window() -> None:
    adapter = _make_adapter(_always(_page([])))
    assert await adapter.list_processed_trace_ids(run_id="never-seen", since=_SINCE) == set()


# --- errors and lifecycle ----------------------------------------------------


async def test_search_traces_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="semantic search"):
        await _make_adapter(_always(httpx.Response(200))).search_traces("query")


async def test_http_error_raises_backend_error() -> None:
    # 500 is terminal (the shared helper only retries 502/503/504 + 429).
    adapter = _make_adapter(_always(httpx.Response(500, text="phoenix unavailable")))
    with pytest.raises(BackendError, match="failed with 500"):
        await adapter.list_traces(_SINCE)


async def test_html_response_suggests_an_old_phoenix() -> None:
    """Phoenix serves its web UI, with a 200, for routes it doesn't have."""
    html = httpx.Response(200, content=b"<!DOCTYPE html>", headers={"content-type": "text/html"})
    with pytest.raises(BackendError, match=r"non-JSON.*needs Phoenix 13\.15 or newer"):
        await _make_adapter(_always(html)).list_traces(_SINCE)


@pytest.mark.parametrize("body", [[], {"data": None}, {}])
async def test_unexpected_json_raises_backend_error(body: Any) -> None:
    with pytest.raises(BackendError, match="Phoenix"):
        await _make_adapter(_always(httpx.Response(200, json=body))).list_traces(_SINCE)


async def test_error_response_body_is_redacted() -> None:
    """Trace content echoed back in error bodies must be redacted before it
    lands in a BackendError message (M-17)."""
    adapter = _make_adapter(_always(httpx.Response(500, text="boom: user jane.doe@example.com")))
    with pytest.raises(BackendError, match=r"\[REDACTED_EMAIL\]") as excinfo:
        await adapter.list_traces(_SINCE)
    assert "jane.doe@example.com" not in str(excinfo.value)


async def test_default_client_constructed_lazily() -> None:
    adapter = PhoenixAdapter(base_url="http://test", api_key="key123")
    assert adapter._client is None  # type: ignore[attr-defined]  # noqa: SLF001
    client = adapter._get_client()  # type: ignore[attr-defined]  # noqa: SLF001
    assert client.headers["Authorization"] == "Bearer key123"
    await adapter.close()
    assert adapter._client is None  # type: ignore[attr-defined]  # noqa: SLF001


async def test_close_when_never_used_is_safe() -> None:
    adapter = PhoenixAdapter(base_url="http://test")
    await adapter.close()
