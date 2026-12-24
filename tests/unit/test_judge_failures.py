"""A judge that can't judge must not produce a report that looks clean."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from docket.agent.subagents import classifier as classifier_module
from docket.agent.triage import TriageResult, run_triage_pipeline
from docket.demo import DemoBackend, DemoEmbeddingProvider
from docket.errors import CredentialError, DetectionError
from docket.llm.base import ModelProvider
from docket.models.trace import OpenInferenceTrace, Span
from docket.rubric.spec import Detection, Mode, Rubric, RubricMetadata


class _Judge(ModelProvider):
    """Answers negative, or raises whatever `fail(user_prompt)` returns."""

    def __init__(self, fail: Any = lambda _user: None) -> None:
        self.model = "fake"
        self.calls = 0
        self._fail = fail

    async def structured_complete(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls += 1
        error = self._fail(user)
        if error is not None:
            raise error
        return {"positive": False}


class _CountingBackend(DemoBackend):
    lists = 0

    async def list_traces(self, *args: Any, **kwargs: Any) -> list[str]:
        self.lists += 1
        return await super().list_traces(*args, **kwargs)


def _trace(trace_id: str, text: str) -> tuple[str, list[str], OpenInferenceTrace]:
    span = Span(
        span_id="s",
        trace_id=trace_id,
        name="chat",
        start_time_unix_nano=1_700_000_000_000_000_000,
        end_time_unix_nano=1_700_000_001_000_000_000,
        attributes={
            "openinference.span.kind": "LLM",
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.content": text,
        },
    )
    return "t", [], OpenInferenceTrace(trace_id=trace_id, spans=[span])


def _judge_mode(mode_id: str, prompt: str, model: str | None = None) -> Mode:
    return Mode(
        id=mode_id,
        severity="high",
        detection=Detection(
            type="llm_judge",
            prompt=prompt,
            output_schema={
                "type": "object",
                "required": ["positive"],
                "properties": {"positive": {"type": "boolean"}},
            },
            model=model,
        ),
    )


def _rubric(*modes: Mode) -> Rubric:
    return Rubric(
        apiVersion="docket.dev/v1",
        kind="Rubric",
        metadata=RubricMetadata(name="r", version="1"),
        modes=list(modes),
    )


_REGEX = Mode(id="greets", severity="low", detection=Detection(type="regex", pattern="hello"))


async def _run(
    judge: ModelProvider,
    rubric: Rubric,
    tmp_path: Path,
    *,
    backend: DemoBackend | None = None,
    texts: tuple[str, ...] = ("one", "two", "three"),
) -> TriageResult:
    if backend is None:
        backend = DemoBackend([_trace(f"{i:032x}", text) for i, text in enumerate(texts)])
    return await run_triage_pipeline(
        backend=backend,
        rubric=rubric,
        since=datetime(2020, 1, 1, tzinfo=UTC),
        until=datetime(2030, 1, 1, tzinfo=UTC),
        llm_provider=judge,
        embedding_provider=DemoEmbeddingProvider(),
        output_dir=tmp_path,
        checkpoint=True,
    )


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    async def instant(_delay: float) -> None:
        return None

    monkeypatch.setattr(classifier_module.asyncio, "sleep", instant)


async def test_run_fails_when_every_judge_call_fails(tmp_path: Path) -> None:
    judge = _Judge(lambda _: DetectionError("model 'nope' not found"))
    backend = DemoBackend([_trace("a" * 32, "hello")])
    # The regex mode still works, which must not hide that nothing was judged.
    rubric = _rubric(_REGEX, _judge_mode("wrong", "Is it wrong?"))
    with pytest.raises(DetectionError, match=r"Every LLM-judge .*1 of 1.*'nope' not found"):
        await _run(judge, rubric, tmp_path, backend=backend)
    processed = await backend.list_processed_trace_ids(
        run_id="any", since=datetime(2020, 1, 1, tzinfo=UTC)
    )
    assert processed == set()
    assert not (tmp_path / "report.md").exists()


async def test_run_continues_when_some_judge_calls_fail(tmp_path: Path) -> None:
    judge = _Judge(lambda user: DetectionError("overloaded") if "two" in user else None)
    result = await _run(judge, _rubric(_judge_mode("wrong", "Is it wrong?")), tmp_path)
    (stats,) = result.run_report.mode_stats
    assert (stats.negative_count, stats.error_count) == (2, 1)
    assert "Warning" not in result.report_markdown


async def test_report_warns_about_a_mode_that_never_worked(tmp_path: Path) -> None:
    judge = _Judge(lambda user: DetectionError("bad\nschema") if "broken" in user else None)
    rubric = _rubric(_judge_mode("fine", "ok?"), _judge_mode("blind", "broken?"))
    result = await _run(judge, rubric, tmp_path)
    (warning,) = [ln for ln in result.report_markdown.splitlines() if "Warning" in ln]
    assert "`blind` failed on every trace" in warning
    assert "bad schema" in warning


async def test_rejected_key_ends_the_run_after_one_attempt_per_worker(tmp_path: Path) -> None:
    judge = _Judge(lambda _: CredentialError("key rejected"))
    texts = tuple(f"text {i}" for i in range(50))
    with pytest.raises(CredentialError, match="key rejected"):
        await _run(judge, _rubric(_judge_mode("m", "?")), tmp_path, texts=texts)
    assert judge.calls <= 8  # the default concurrency


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "inside-composite"])
async def test_missing_key_for_a_mode_model_is_found_before_listing(
    nested: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    mode = _judge_mode("picky", "?", model="openai:gpt-4o")
    if nested:
        composite = Detection(
            type="composite", operator="and", operands=[_REGEX.detection, mode.detection]
        )
        mode = mode.model_copy(update={"detection": composite})
    backend = _CountingBackend([_trace("a" * 32, "hello")])
    with pytest.raises(CredentialError, match=r"'picky'.*openai:gpt-4o.*OPENAI_API_KEY"):
        await _run(_Judge(), _rubric(mode), tmp_path, backend=backend)
    assert backend.lists == 0


async def test_trace_without_text_is_reported_not_judged(tmp_path: Path) -> None:
    judge = _Judge()
    result = await _run(judge, _rubric(_judge_mode("m", "?")), tmp_path, texts=("", ""))
    assert judge.calls == 0
    (stats,) = result.run_report.mode_stats
    assert (stats.negative_count, stats.error_count) == (0, 2)
    assert "no readable text" in result.report_markdown
