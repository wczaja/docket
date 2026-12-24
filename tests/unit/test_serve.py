"""Tests for the `docket serve` daemon command."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner, Result

from docket.agent.triage import TriageResult
from docket.cli import main
from docket.errors import (
    BackendError,
    BudgetExceededError,
    ConfigError,
    CredentialError,
    WindowTooLargeError,
)
from docket.models.report import ModeStats, RunReport
from docket.serve import ServePosition


class _NoopBackend:
    async def close(self) -> None:
        return None


def _fake_result(run_id: str = "tick", trace_count: int = 0) -> TriageResult:
    report = RunReport(
        run_id=run_id,
        rubric_name="agents-builtin",
        rubric_version="1.0.0",
        since=datetime(2026, 6, 1, tzinfo=UTC),
        until=datetime(2026, 6, 1, 1, 0, tzinfo=UTC),
        started_at=datetime(2026, 6, 1, tzinfo=UTC),
        finished_at=datetime(2026, 6, 1, 0, 0, 5, tzinfo=UTC),
        trace_count=trace_count,
        mode_stats=[ModeStats(mode_id="hallucination", severity="critical")],
    )
    return TriageResult(
        run_report=report,
        clusters=[],
        drafts=[],
        report_markdown=f"# serve tick `{run_id}`\n",
    )


def _serve_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "serve",
        "--backend",
        "phoenix",
        "--phoenix-url",
        "http://test:6006",
        "--rubric",
        "docket.dev/builtin/agents/v1",
        "--config",
        str(tmp_path / "missing.yaml"),
        "--interval",
        "1h",
        "--queue-dir",
        str(tmp_path / "queue"),
        *extra,
    ]


def test_serve_ticks_tile_windows_exactly(tmp_path: Path) -> None:
    """Consecutive successful ticks share a boundary: tick 2's since == tick 1's until."""
    calls: list[dict[str, Any]] = []

    async def fake_pipeline(**kwargs: Any) -> TriageResult:
        calls.append(kwargs)
        return _fake_result(f"tick{len(calls)}")

    runner = CliRunner()
    with (
        patch("docket.cli.build_backend", return_value=_NoopBackend()),
        patch("docket.cli.run_triage_pipeline", side_effect=fake_pipeline),
        patch("docket.cli.build_provider"),
        patch("docket.cli.time.sleep") as fake_sleep,
    ):
        result = runner.invoke(main, _serve_args(tmp_path, "--max-ticks", "2"))

    assert result.exit_code == 0, result.output
    assert len(calls) == 2
    assert calls[1]["since"] == calls[0]["until"]
    assert calls[0]["until"] < calls[1]["until"]
    # Both tick reports were printed.
    assert "serve tick `tick1`" in result.output
    assert "serve tick `tick2`" in result.output
    # The daemon slept between tick 1 and tick 2, not after the last tick.
    assert fake_sleep.call_count <= 1


def test_serve_failed_tick_does_not_advance_window(tmp_path: Path) -> None:
    """A failed tick keeps its window; the next tick retries the union."""
    calls: list[dict[str, Any]] = []

    async def flaky_pipeline(**kwargs: Any) -> TriageResult:
        calls.append(kwargs)
        if len(calls) == 1:
            raise BackendError("transient backend failure")
        return _fake_result("recovered")

    runner = CliRunner()
    with (
        patch("docket.cli.build_backend", return_value=_NoopBackend()),
        patch("docket.cli.run_triage_pipeline", side_effect=flaky_pipeline),
        patch("docket.cli.build_provider"),
        patch("docket.cli.time.sleep"),
    ):
        result = runner.invoke(main, _serve_args(tmp_path, "--max-ticks", "2"))

    assert result.exit_code == 0, result.output
    assert len(calls) == 2
    # Window start did not advance after the failure: the retry covers the
    # failed window plus the time elapsed since.
    assert calls[1]["since"] == calls[0]["since"]
    assert calls[1]["until"] >= calls[0]["until"]
    assert "serve tick `recovered`" in result.output


def test_serve_respects_max_ticks(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_pipeline(**kwargs: Any) -> TriageResult:
        calls.append(kwargs)
        return _fake_result()

    runner = CliRunner()
    with (
        patch("docket.cli.build_backend", return_value=_NoopBackend()),
        patch("docket.cli.run_triage_pipeline", side_effect=fake_pipeline),
        patch("docket.cli.build_provider"),
        patch("docket.cli.time.sleep"),
    ):
        result = runner.invoke(main, _serve_args(tmp_path, "--max-ticks", "3"))

    assert result.exit_code == 0, result.output
    assert len(calls) == 3


def test_serve_exits_on_config_error(tmp_path: Path) -> None:
    """Missing backend configuration is permanent: exit 1, no retry loop."""
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "serve",
            "--rubric",
            "docket.dev/builtin/agents/v1",
            "--config",
            str(tmp_path / "missing.yaml"),
            "--max-ticks",
            "2",
        ],
    )
    assert result.exit_code == 1
    assert "ERROR" in result.output


def test_serve_rejects_bad_interval(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, _serve_args(tmp_path, "--interval", "soon"))
    assert result.exit_code == 2
    assert "duration" in result.output.lower()


def test_serve_first_window_spans_one_interval(tmp_path: Path) -> None:
    """The first tick covers the trailing --interval, like `run --since`."""
    calls: list[dict[str, Any]] = []

    async def fake_pipeline(**kwargs: Any) -> TriageResult:
        calls.append(kwargs)
        return _fake_result()

    runner = CliRunner()
    with (
        patch("docket.cli.build_backend", return_value=_NoopBackend()),
        patch("docket.cli.run_triage_pipeline", side_effect=fake_pipeline),
        patch("docket.cli.build_provider"),
    ):
        result = runner.invoke(main, _serve_args(tmp_path, "--max-ticks", "1"))

    assert result.exit_code == 0, result.output
    (call,) = calls
    width = (call["until"] - call["since"]).total_seconds()
    assert 3590 <= width <= 3670  # one hour, give or take scheduling slack


def _serve(
    tmp_path: Path,
    on_tick: Callable[[datetime, datetime, int | None], int | None],
    *extra: str,
) -> tuple[Result, list[tuple[datetime, datetime]]]:
    """Run `serve` with a scripted pipeline; returns the windows that succeeded."""
    done: list[tuple[datetime, datetime]] = []

    async def pipeline(**kwargs: Any) -> TriageResult:
        traces = on_tick(kwargs["since"], kwargs["until"], kwargs["sample_count"]) or 0
        assert traces <= kwargs["max_traces"]
        done.append((kwargs["since"], kwargs["until"]))
        return _fake_result(f"tick{len(done)}", traces)

    with (
        patch("docket.cli.build_backend", return_value=_NoopBackend()),
        patch("docket.cli.run_triage_pipeline", side_effect=pipeline),
        patch("docket.cli.build_provider"),
        patch("docket.cli.time.sleep"),
    ):
        result = CliRunner().invoke(main, _serve_args(tmp_path, *extra))
    return result, done


def test_serve_survives_an_unexpected_error(tmp_path: Path) -> None:
    """An embeddings HTTP 500 raised an SDK error, which killed the daemon."""
    attempts = 0
    address = "jane.doe@example.com"

    def on_tick(_since: datetime, _until: datetime, _sample: int | None) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError(f"boom for {address}")

    result, done = _serve(tmp_path, on_tick, "--max-ticks", "2")
    assert result.exit_code == 0, result.output
    assert len(done) == 1
    assert "RuntimeError: boom for [REDACTED_EMAIL]" in result.output
    assert "test_serve.py" in result.output  # where it came from
    assert address not in result.output


@pytest.mark.parametrize("error", [CredentialError("key revoked"), ConfigError("no price")])
def test_serve_exits_when_a_tick_finds_a_permanent_problem(
    tmp_path: Path, error: Exception
) -> None:
    def on_tick(*_args: object) -> None:
        raise error

    result, _ = _serve(tmp_path, on_tick, "--max-ticks", "5")
    assert result.exit_code == 1
    assert str(error) in result.output


@pytest.mark.parametrize(
    "error",
    [BudgetExceededError("too many.", allowed_traces=1000), WindowTooLargeError("too many.")],
)
def test_serve_catches_up_on_an_oversized_window(tmp_path: Path, error: Exception) -> None:
    """The window used to be retried with the time since added, so it only grew."""

    def on_tick(since: datetime, until: datetime, _sample: int | None) -> int:
        traces = int((until - since) / timedelta(seconds=1))  # 3600 in the first window
        if traces > 1000:
            raise error
        return traces

    result, done = _serve(tmp_path, on_tick, "--max-ticks", "5", "--max-traces", "1000")
    assert result.exit_code == 0, result.output
    # No gap or overlap, never over the budget, and caught up within the 5 ticks.
    assert all(later[0] == earlier[1] for earlier, later in zip(done, done[1:], strict=False))
    assert done[-1][1] - done[0][0] >= timedelta(minutes=59, seconds=59)
    assert "behind" in result.output


def test_serve_tick_keeps_to_one_budget_across_its_pieces(tmp_path: Path) -> None:
    per_tick: list[int] = []

    def on_tick(since: datetime, until: datetime, _sample: int | None) -> int:
        traces = int((until - since) / timedelta(seconds=10))  # 360 in the first window
        if traces > 100:
            raise BudgetExceededError("too many.", trace_count=traces, allowed_traces=100)
        per_tick.append(traces)
        return traces

    result, _ = _serve(tmp_path, on_tick, "--max-ticks", "1", "--max-traces", "100")
    assert result.exit_code == 0, result.output
    assert 50 <= sum(per_tick) <= 100


def test_serve_samples_a_burst_that_cannot_be_split(tmp_path: Path) -> None:
    samples: list[int] = []

    def on_tick(_since: datetime, _until: datetime, sample: int | None) -> int:
        # A cost estimate rounds up to whole batches, so it allows a little less
        # than `allowed_traces` says.
        if sample is None or sample > 998:
            raise BudgetExceededError("5000 traces.", trace_count=5000, allowed_traces=1000)
        samples.append(sample)
        return sample

    result, done = _serve(tmp_path, on_tick, "--max-ticks", "1", "--max-traces", "1000")
    assert result.exit_code == 0, result.output
    assert samples == [998]
    assert done[0][1] - done[0][0] == timedelta(seconds=1)
    assert "only a sample of 998 of its traces" in result.output


@pytest.mark.parametrize(
    "error",
    [BudgetExceededError("no budget.", allowed_traces=0), WindowTooLargeError("too dense.")],
)
def test_serve_reports_a_window_it_can_never_process(tmp_path: Path, error: Exception) -> None:
    def on_tick(*_args: object) -> None:
        raise error

    result, done = _serve(tmp_path, on_tick, "--max-ticks", "2")
    assert result.exit_code == 0, result.output
    assert done == []
    assert result.output.count("serve tick failed") == 2


def test_serve_restart_resumes_where_it_stopped(tmp_path: Path) -> None:
    def ok(*_args: object) -> None:
        return None

    def down(*_args: object) -> None:
        raise BackendError("backend is down")

    _, first = _serve(tmp_path, ok, "--max-ticks", "1")
    _serve(tmp_path, down, "--max-ticks", "1")
    _, second = _serve(tmp_path, ok, "--max-ticks", "1")
    assert second[0][0] == first[0][1]

    # Another backend project is another position.
    _, other = _serve(tmp_path, ok, "--max-ticks", "1", "--phoenix-project", "other")
    assert other[0][1] - other[0][0] >= timedelta(minutes=59)

    _, fresh = _serve(tmp_path, ok, "--max-ticks", "1", "--no-resume")
    assert fresh[0][1] - fresh[0][0] >= timedelta(minutes=59)


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", "{}", '{"processed_until": 5}', '{"processed_until": "2020-01-01"}'],
)
def test_serve_position_ignores_bad_files(tmp_path: Path, content: str) -> None:
    position = ServePosition(tmp_path, ["phoenix", None])
    assert position.load() is None
    position.save(datetime(2026, 1, 1, tzinfo=UTC))
    assert position.load() == datetime(2026, 1, 1, tzinfo=UTC)
    position.path.write_text(content)
    assert position.load() is None


def test_serve_position_in_the_future_is_ignored(tmp_path: Path) -> None:
    position = ServePosition(tmp_path, ["phoenix"])
    position.save(datetime.now(UTC) + timedelta(days=1))
    assert position.load() is None


def test_serve_position_that_cannot_be_saved_is_only_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    ServePosition(blocker, ["phoenix"]).save(datetime(2026, 1, 1, tzinfo=UTC))
    assert "could not save" in caplog.text
