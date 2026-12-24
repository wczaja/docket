"""Contract tests: `PhoenixAdapter` and `docket demo` against a real Phoenix.

The unit tests mock HTTP, so they pass even when the real API looks nothing
like the mock. These don't. They need no LLM key, only a *disposable* Phoenix
(they write traces to it):

    uvx --python 3.12 --from arize-phoenix phoenix serve
    PHOENIX_CONTRACT_URL=http://localhost:6006 pytest tests/contract --no-cov

CI runs them against the oldest supported Phoenix and a current one. The
variable is deliberately not `PHOENIX_URL`, so running the whole suite can't
write test data into a Phoenix you actually use.
"""

import asyncio
import os
import re
import secrets
import shlex
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeVar

import httpx
import pytest
from click.testing import CliRunner

from docket.adapters.trace import phoenix as phoenix_module
from docket.adapters.trace.phoenix import PhoenixAdapter
from docket.agent.triage import run_triage_pipeline
from docket.cli import main
from docket.demo import (
    DemoEmbeddingProvider,
    DemoJudgeProvider,
    build_demo_cases,
    ingest_to_phoenix,
)
from docket.errors import BackendError
from docket.models.classification import Annotation
from docket.models.trace import Document, Event, OpenInferenceTrace, Span, Status
from docket.rubric.loader import load_rubric

PHOENIX_CONTRACT_URL = os.environ.get("PHOENIX_CONTRACT_URL", "")

pytestmark = pytest.mark.skipif(
    not PHOENIX_CONTRACT_URL,
    reason="set PHOENIX_CONTRACT_URL to a disposable Phoenix to run the contract tests",
)

T = TypeVar("T")


@pytest.fixture
async def project() -> AsyncIterator[str]:
    """A project name nothing else uses; the project is deleted afterwards."""
    name = f"docket-contract-{secrets.token_hex(6)}"
    yield name
    async with httpx.AsyncClient(base_url=PHOENIX_CONTRACT_URL) as client:
        await client.delete(f"/v1/projects/{name}")


@pytest.fixture
async def adapter(project: str) -> AsyncIterator[PhoenixAdapter]:
    adapter = PhoenixAdapter(PHOENIX_CONTRACT_URL, project=project)
    yield adapter
    await adapter.close()


def _start_of_hour_window() -> tuple[datetime, datetime]:
    now = datetime.now(UTC)
    return now - timedelta(hours=1), now + timedelta(minutes=1)


async def _eventually(
    read: Callable[[], Awaitable[T]], done: Callable[[T], bool], timeout_s: float = 20.0
) -> T:
    """Phoenix ingests asynchronously: poll until `done`, then return the value.
    On timeout the last value is returned so the caller's assert can show it."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            value = await read()
        except BackendError:  # the project doesn't exist until its first span lands
            if time.monotonic() > deadline:
                raise
        else:
            if done(value) or time.monotonic() > deadline:
                return value
        await asyncio.sleep(0.25)


def _span(trace_id: str, start_us: int, **overrides: object) -> Span:
    fields: dict[str, object] = {
        "span_id": secrets.token_hex(8),
        "trace_id": trace_id,
        "name": "step",
        "start_time_unix_nano": start_us * 1000,
        "end_time_unix_nano": (start_us + 1500) * 1000,
        "attributes": {"openinference.span.kind": "CHAIN"},
    }
    return Span.model_validate({**fields, **overrides})


def _trace_starting(start_us: int, **overrides: object) -> OpenInferenceTrace:
    trace_id = secrets.token_hex(16)
    return OpenInferenceTrace(trace_id=trace_id, spans=[_span(trace_id, start_us, **overrides)])


def _now_us() -> int:
    # Phoenix stores microseconds, so tests that compare times use whole ones.
    return time.time_ns() // 1000


async def _ingest(project: str, *traces: OpenInferenceTrace) -> None:
    ingested, failures = await ingest_to_phoenix(
        PHOENIX_CONTRACT_URL, [("contract", [], t) for t in traces], project_name=project
    )
    assert failures == []
    assert ingested == len(traces)


async def test_every_demo_trace_reaches_the_judge_unchanged(
    project: str, adapter: PhoenixAdapter
) -> None:
    """What a detector sees through Phoenix equals what the app recorded."""
    cases = build_demo_cases()
    ingested, failures = await ingest_to_phoenix(PHOENIX_CONTRACT_URL, cases, project_name=project)
    assert (ingested, failures) == (len(cases), [])

    since, until = _start_of_hour_window()
    ids = await _eventually(
        lambda: adapter.list_traces(since, until), lambda ids: len(ids) >= len(cases)
    )
    sources = {trace.trace_id: trace for _, _, trace in cases}
    assert sorted(ids) == sorted(sources)

    for trace_id, source in sources.items():

        def complete(t: OpenInferenceTrace, want: int = len(source.spans)) -> bool:
            return len(t.spans) >= want

        fetched = await _eventually(lambda tid=trace_id: adapter.get_trace(tid), complete)
        got, want = fetched.to_trace_like(), source.to_trace_like()
        assert got.metrics.pop("latency_ms") == pytest.approx(
            want.metrics.pop("latency_ms"), abs=0.01
        )
        assert got == want


async def test_span_fields_round_trip(project: str, adapter: PhoenixAdapter) -> None:
    trace_id, start = secrets.token_hex(16), _now_us()
    root = _span(
        trace_id,
        start,
        name="agent",
        attributes={"openinference.span.kind": "AGENT", "input.value": "hi", "metadata": {"k": 1}},
        status=Status(code="ERROR", message="boom"),
        events=[
            Event(
                name="exception",
                time_unix_nano=(start + 10) * 1000,
                attributes={"exception.message": "boom"},
            )
        ],
    )
    tool = _span(
        trace_id,
        start + 100,
        name="delete_file",
        parent_span_id=root.span_id,
        attributes={
            "openinference.span.kind": "TOOL",
            "tool.name": "delete_file",
            "tool.parameters": '{"path": "/a", "opts": {"force": true}, "edits": [{"n": 1}]}',
            "output.value": '{"ok": true}',
        },
    )
    retriever = _span(
        trace_id,
        start + 200,
        name="search",
        parent_span_id=root.span_id,
        attributes={
            "openinference.span.kind": "RETRIEVER",
            "retrieval.documents.0.document.id": "d1",
            "retrieval.documents.0.document.content": "Paris",
            "retrieval.documents.0.document.score": 0.5,
            "retrieval.documents.0.document.metadata": '{"source": "wiki"}',
        },
    )
    # Ingested out of order on purpose: the judge must still read it in time order.
    await _ingest(project, OpenInferenceTrace(trace_id=trace_id, spans=[retriever, root, tool]))
    fetched = await _eventually(lambda: adapter.get_trace(trace_id), lambda t: len(t.spans) == 3)

    assert [s.name for s in fetched.spans] == ["agent", "delete_file", "search"]
    got_root, got_tool, got_retriever = fetched.spans
    assert got_root.kind == "AGENT"
    assert got_root.parent_span_id is None
    assert got_root.status == root.status
    assert got_root.events == root.events
    assert got_root.start_time_unix_nano == root.start_time_unix_nano
    assert got_root.end_time_unix_nano == root.end_time_unix_nano
    assert got_root.attributes["metadata"] == {"k": 1}
    assert got_tool.parent_span_id == root.span_id
    assert got_tool.tool_parameters == {"path": "/a", "opts": {"force": True}, "edits": [{"n": 1}]}
    assert got_tool.tool_output == '{"ok": true}'
    assert got_retriever.retrieval_documents == [
        Document(id="d1", content="Paris", metadata={"source": "wiki"}, score=0.5)
    ]


async def test_listing_pages_through_traces_ingested_out_of_order(
    project: str, adapter: PhoenixAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Following Phoenix 13.15's own cursor loses traces here."""
    monkeypatch.setattr(phoenix_module, "_TRACE_PAGE_SIZE", 2)
    base = _now_us() - 60_000_000
    by_age = {offset: _trace_starting(base + offset * 1_000_000) for offset in range(7)}
    for offset in (3, 0, 6, 1, 5, 2, 4):
        await _ingest(project, by_age[offset])
    since, until = _start_of_hour_window()
    ids = await _eventually(lambda: adapter.list_traces(since, until), lambda ids: len(ids) == 7)
    assert ids == [by_age[offset].trace_id for offset in range(7)]


async def test_long_trace_is_read_across_pages(
    project: str, adapter: PhoenixAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(phoenix_module, "_SPAN_PAGE_SIZE", 3)
    trace_id, start = secrets.token_hex(16), _now_us()
    spans = [_span(trace_id, start + i) for i in range(8)]
    await _ingest(project, OpenInferenceTrace(trace_id=trace_id, spans=spans))
    fetched = await _eventually(lambda: adapter.get_trace(trace_id), lambda t: len(t.spans) == 8)
    assert [s.span_id for s in fetched.spans] == [s.span_id for s in spans]


async def test_window_includes_its_start_and_excludes_its_end(
    project: str, adapter: PhoenixAdapter
) -> None:
    """`docket serve` tiles windows end to start, so a trace must fall in exactly one."""
    start = _now_us() - 60_000_000
    trace = _trace_starting(start)
    await _ingest(project, trace)
    at = datetime.fromtimestamp(0, UTC) + timedelta(microseconds=start)
    minute = timedelta(minutes=1)
    after = await _eventually(lambda: adapter.list_traces(at, at + minute), lambda ids: bool(ids))
    before = await adapter.list_traces(at - minute, at)
    assert (before, after) == ([], [trace.trace_id])


async def _annotations(project: str, trace: OpenInferenceTrace) -> list[dict[str, object]]:
    async with httpx.AsyncClient(base_url=PHOENIX_CONTRACT_URL) as client:
        response = await client.get(
            f"/v1/projects/{project}/span_annotations",
            params={"span_ids": [s.span_id for s in trace.spans], "limit": 100},
        )
        response.raise_for_status()
        return list(response.json()["data"])


async def test_annotations_land_on_the_root_span_and_upsert(
    project: str, adapter: PhoenixAdapter
) -> None:
    trace_id, start = secrets.token_hex(16), _now_us()
    root = _span(trace_id, start)
    child = _span(trace_id, start + 10, parent_span_id=root.span_id)
    trace = OpenInferenceTrace(trace_id=trace_id, spans=[child, root])
    await _ingest(project, trace)
    await _eventually(lambda: adapter.get_trace(trace_id), lambda t: len(t.spans) == 2)

    def annotation(confidence: float) -> Annotation:
        return Annotation(
            trace_id=trace_id,
            run_id="run-1",
            rubric_version="r@1",
            mode_id="hallucination",
            positive=True,
            severity="high",
            confidence=confidence,
            excerpt="evidence",
        )

    await adapter.annotate_trace(trace_id, annotation(0.5))
    await _eventually(lambda: _annotations(project, trace), lambda found: len(found) == 1)
    await adapter.annotate_trace(trace_id, annotation(0.75))
    [stored] = await _eventually(
        lambda: _annotations(project, trace),
        lambda found: [a["result"]["score"] for a in found] == [0.75],  # type: ignore[index]
    )
    assert stored["span_id"] == root.span_id
    assert stored["name"] == "docket:hallucination"
    assert stored["result"] == {"label": "positive", "score": 0.75, "explanation": "evidence"}


async def test_checkpoints_are_read_back_per_run(
    project: str, adapter: PhoenixAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(phoenix_module, "_ANNOTATION_SPAN_ID_BATCH", 2)
    start = _now_us() - 60_000_000
    traces = [_trace_starting(start + i) for i in range(5)]
    # A trace whose root was recorded by some other service.
    orphan = _trace_starting(start + 9, parent_span_id=secrets.token_hex(8))
    unmarked = _trace_starting(start + 10)
    await _ingest(project, *traces, orphan, unmarked)
    since, until = _start_of_hour_window()
    await _eventually(lambda: adapter.list_traces(since, until), lambda ids: len(ids) == 7)

    done = {t.trace_id for t in [*traces, orphan]}
    for trace_id in done:
        await adapter.mark_trace_processed(trace_id, run_id="run-1", rubric_version="r@1")

    async def processed(run_id: str) -> set[str]:
        return await adapter.list_processed_trace_ids(run_id=run_id, since=since, until=until)

    assert await _eventually(lambda: processed("run-1"), lambda ids: len(ids) >= 6) == done
    assert await processed("run-2") == set()


async def test_unknown_project_is_an_error_not_an_empty_window() -> None:
    adapter = PhoenixAdapter(PHOENIX_CONTRACT_URL, project="docket-no-such-project")
    since, until = _start_of_hour_window()
    try:
        with pytest.raises(BackendError, match="docket-no-such-project"):
            await adapter.list_traces(since, until)
    finally:
        await adapter.close()


async def test_triage_finds_exactly_the_seeded_failures(
    project: str, adapter: PhoenixAdapter, tmp_path: Path
) -> None:
    """The whole pipeline over a real backend, with the scripted demo judge."""
    cases = build_demo_cases()
    await ingest_to_phoenix(PHOENIX_CONTRACT_URL, cases, project_name=project)
    since, until = _start_of_hour_window()
    expected_spans = sum(len(trace.spans) for _, _, trace in cases)

    async def span_count() -> int:
        traces = [await adapter.get_trace(t) for t in await adapter.list_traces(since, until)]
        return sum(len(t.spans) for t in traces)

    await _eventually(span_count, lambda n: n == expected_spans)
    result = await run_triage_pipeline(
        backend=adapter,
        rubric=load_rubric("docket.dev/builtin/agents/v1"),
        since=since,
        until=until,
        llm_provider=DemoJudgeProvider(),
        embedding_provider=DemoEmbeddingProvider(),
        backend_id="phoenix",
        output_dir=tmp_path,
    )
    flagged = {
        r.trace_id: {c.mode_id for c in r.classifications if c.positive and c.error is None}
        for r in result.run_report.trace_results
    }
    assert flagged == {trace.trace_id: set(modes) for _, modes, trace in cases}
    assert len(result.drafts) >= 4


def test_demo_seeds_phoenix_and_the_command_it_prints_finds_the_traces() -> None:
    """README Rung 1. This one uses Phoenix's default project, as a new user would."""
    runner = CliRunner()

    def traces_found(command: list[str]) -> int:
        result = runner.invoke(main, [*command, "--dry-run"])
        assert result.exit_code == 0, result.output
        match = re.search(r"Would classify (\d+) traces", result.output)
        assert match, result.output
        return int(match.group(1))

    seeded = runner.invoke(main, ["demo", "--to-phoenix", PHOENIX_CONTRACT_URL])
    assert seeded.exit_code == 0, seeded.output
    assert "Ingested 60 traces" in seeded.output
    printed = seeded.output[seeded.output.index("docket run") :].replace("\\\n", " ")
    program, *command = shlex.split(printed)
    assert program == "docket"

    deadline = time.monotonic() + 20
    while (found := traces_found(command)) < 60 and time.monotonic() < deadline:
        time.sleep(0.5)
    assert found >= 60
