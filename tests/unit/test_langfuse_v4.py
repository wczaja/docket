"""`LangfuseAdapter` against Langfuse 4, which is what Langfuse Cloud runs.

It removed the endpoints that Langfuse 2 and 3 have for reading traces and
scores. The fake below follows the published OpenAPI spec: any path that isn't
in the spec is a 404, as on the real server.
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from docket.adapters.trace.langfuse import LangfuseAdapter
from docket.errors import BackendError, WindowTooLargeError
from docket.models.classification import Annotation

_SINCE = datetime(2026, 12, 1, tzinfo=UTC)
_FIELD_GROUPS = {
    "core": {"id", "traceId", "startTime", "endTime", "parentObservationId", "type"},
    "basic": {"name", "level", "statusMessage"},
    "io": {"input", "output"},
    "model": {"model"},
    "usage": {"usageDetails"},
}


def _observation(**fields: Any) -> dict[str, Any]:
    return {
        "id": "o-1",
        "traceId": "t-1",
        "startTime": "2026-12-01T00:10:00.000Z",
        "endTime": "2026-12-01T00:10:01.000Z",
        "parentObservationId": None,
        "type": "SPAN",
        "name": "step",
        "level": "DEFAULT",
        **fields,
    }


_time = datetime.fromisoformat


class _Langfuse4:
    def __init__(self, observations: list[dict[str, Any]] | None = None) -> None:
        self.observations = observations or []
        self.scores: list[dict[str, Any]] = []
        self.requests: list[httpx.Request] = []
        self.score_response = httpx.Response(202, json={"message": "Accepted"})

    def adapter(self) -> LangfuseAdapter:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle), base_url="https://langfuse.test"
        )
        return LangfuseAdapter("https://langfuse.test", client=client)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        routes: dict[tuple[str, str], Callable[[httpx.Request], httpx.Response]] = {
            ("GET", "/api/public/health"): lambda _: httpx.Response(
                200, json={"status": "OK", "version": "4.105.0"}
            ),
            ("GET", "/api/public/v2/observations"): self._list_observations,
            ("GET", "/api/public/v3/scores"): self._list_scores,
            ("POST", "/api/public/scores"): self._create_scores,
        }
        route = routes.get((request.method, request.url.path))
        return route(request) if route else httpx.Response(404, json={"error": "NotFound"})

    @staticmethod
    def _page(rows: list[dict[str, Any]], params: httpx.QueryParams) -> httpx.Response:
        start, limit = int(params.get("cursor", "0")), int(params["limit"])
        meta = {"cursor": str(start + limit)} if start + limit < len(rows) else {}
        return httpx.Response(200, json={"data": rows[start : start + limit], "meta": meta})

    def _list_observations(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        rows = self.observations
        if "traceId" in params:
            rows = [r for r in rows if r["traceId"] == params["traceId"]]
        if params.get("isRootObservation") == "true":
            rows = [r for r in rows if r["parentObservationId"] is None]
        if "fromStartTime" in params:
            rows = [r for r in rows if _time(r["startTime"]) >= _time(params["fromStartTime"])]
        if "toStartTime" in params:
            rows = [r for r in rows if _time(r["startTime"]) < _time(params["toStartTime"])]
        fields = set().union(*(_FIELD_GROUPS[g] for g in params["fields"].split(",")))
        return self._page([{k: v for k, v in r.items() if k in fields} for r in rows], params)

    def _list_scores(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        rows = [s for s in self.scores if s["name"] == params["name"]]
        if "fromTimestamp" in params:
            rows = [s for s in rows if _time(s["timestamp"]) >= _time(params["fromTimestamp"])]
        if "toTimestamp" in params:
            rows = [s for s in rows if _time(s["timestamp"]) < _time(params["toTimestamp"])]
        groups = params.get("fields", "").split(",")
        out = []
        for score in rows:
            row = {k: score[k] for k in ("id", "name", "value", "timestamp")}
            if "details" in groups:
                row["metadata"] = score["metadata"]
            if "subject" in groups:
                row["subject"] = {"kind": "trace", "id": score["traceId"]}
            out.append(row)
        return self._page(out, params)

    def _create_scores(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read())
        assert isinstance(body, list), "Langfuse 4 takes a list of scores"
        now = datetime.now(UTC).isoformat()
        self.scores.extend({**score, "timestamp": now} for score in body)
        return self.score_response


async def test_list_traces_reads_root_observations_page_by_page() -> None:
    server = _Langfuse4(
        [
            row
            for i in range(250)
            for row in (
                _observation(id=f"root-{i}", traceId=f"t-{i}"),
                _observation(id=f"child-{i}", traceId=f"t-{i}", parentObservationId=f"root-{i}"),
            )
        ]
        + [_observation(traceId="too-late", startTime="2026-12-01T01:00:00.000Z")]
    )
    ids = await server.adapter().list_traces(_SINCE, _SINCE + timedelta(hours=1))
    assert ids == [f"t-{i}" for i in range(250)]
    # One version check, then three pages of 100.
    assert [r.url.path for r in server.requests] == [
        "/api/public/health",
        *["/api/public/v2/observations"] * 3,
    ]


async def test_list_traces_reads_past_an_empty_page() -> None:
    """A page may be short or empty while `meta.cursor` is still present."""
    pages: list[dict[str, Any]] = [
        {"data": [], "meta": {"cursor": "a"}},
        {"data": [_observation()], "meta": {"cursor": "b"}},
        {"data": [_observation(traceId="t-2")], "meta": {}},
    ]
    server = _Langfuse4()
    server._list_observations = lambda _: httpx.Response(200, json=pages.pop(0))  # type: ignore[method-assign]  # noqa: SLF001
    assert await server.adapter().list_traces(_SINCE) == ["t-1", "t-2"]


async def test_too_many_traces_or_observations_is_an_error_not_a_short_list() -> None:
    server = _Langfuse4([_observation(id=f"o-{i}") for i in range(5001)])
    with pytest.raises(WindowTooLargeError, match="more than 5000 traces"):
        await server.adapter().list_traces(_SINCE)
    with pytest.raises(BackendError, match="more than 5000 observations") as excinfo:
        await server.adapter().get_trace("t-1")
    assert not isinstance(excinfo.value, WindowTooLargeError)


async def test_get_trace_builds_the_trace_from_its_observations() -> None:
    messages = [{"role": "user", "content": "What is the capital of France?"}]
    answer = {"choices": [{"message": {"role": "assistant", "content": "Paris."}}]}
    server = _Langfuse4(
        [
            _observation(id="root", input='{"question": "capital?"}', output="Paris."),
            _observation(
                id="llm",
                parentObservationId="root",
                type="GENERATION",
                model="some-model",
                usageDetails={"input": 10, "output": 5, "total": 15},
                level="ERROR",
                statusMessage="truncated",
                # Langfuse 4 returns input and output as raw strings.
                input=json.dumps(messages),
                output=json.dumps(answer),
            ),
            _observation(id="other", traceId="t-2"),
        ]
    )
    trace = await server.adapter().get_trace("t-1")
    assert [s.span_id for s in trace.spans] == ["root", "llm"]
    llm = trace.spans[1]
    assert (llm.kind, llm.parent_span_id, llm.llm_model_name) == ("LLM", "root", "some-model")
    assert (llm.status.code, llm.status.message) == ("ERROR", "truncated")
    view = trace.to_trace_like()
    assert view.full_text == "[user] What is the capital of France?\n[assistant] Paris."
    assert view.final_response == "Paris."
    assert view.metrics["total_tokens"] == 15


async def test_unknown_trace_is_an_error() -> None:
    with pytest.raises(BackendError, match="no observations"):
        await _Langfuse4().adapter().get_trace("missing")


async def test_checkpoint_markers_are_found_on_resume() -> None:
    """A marker is written when the trace is processed, normally after the
    window has ended. Resume used to look only inside the window."""
    server = _Langfuse4()
    adapter = server.adapter()
    for i in range(120):
        await adapter.mark_trace_processed(f"t-{i}", run_id="run-1", rubric_version="r@1")
    await adapter.mark_trace_processed("t-other", run_id="run-2", rubric_version="r@1")
    processed = await adapter.list_processed_trace_ids(
        run_id="run-1", since=_SINCE, until=_SINCE + timedelta(hours=1)
    )
    assert processed == {f"t-{i}" for i in range(120)}


async def test_rejected_score_is_an_error() -> None:
    """Langfuse 4 answers 207 when it rejects a score, not a 4xx."""
    server = _Langfuse4()
    server.score_response = httpx.Response(
        207, json={"accepted": 0, "rejected": 1, "errors": [{"message": "bad score"}]}
    )
    annotation = Annotation(
        trace_id="t",
        run_id="r",
        rubric_version="v",
        mode_id="m",
        positive=True,
        severity="low",
    )
    with pytest.raises(BackendError, match="207.*bad score"):
        await server.adapter().annotate_trace("t", annotation)


@pytest.mark.parametrize(
    ("version", "path"),
    [
        ("2.95.0", "/api/public/traces"),
        ("3.180.1", "/api/public/traces"),
        ("4.0.0", "/api/public/v2/observations"),
        ("v5.1", "/api/public/v2/observations"),
        ("", "/api/public/v2/observations"),
    ],
)
async def test_api_follows_the_server_version(version: str, path: str) -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json={"status": "OK", "version": version, "data": []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://lf.test")
    adapter = LangfuseAdapter("https://lf.test", client=client)
    await adapter.list_traces(_SINCE)
    await adapter.list_traces(_SINCE)
    assert paths == ["/api/public/health", path, path]
