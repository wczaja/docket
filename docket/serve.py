"""The parts of `docket serve` that aren't CLI plumbing: what one tick covers,
and where a restarted daemon carries on."""

import hashlib
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from docket.agent.triage import TriageResult
from docket.errors import BudgetExceededError, WindowTooLargeError

log = logging.getLogger("docket.serve")

STATE_SUBDIR = "serve"
# A window that exceeds the budget is split, but not into pieces below this.
MIN_WINDOW = timedelta(seconds=1)

# (since, until, max_traces, sample_count) -> result. `sample_count` is None
# unless the window has to be sampled to fit.
RunWindow = Callable[[datetime, datetime, int, int | None], TriageResult]


def run_tick(
    run_window: RunWindow,
    *,
    since: datetime,
    until: datetime,
    max_traces: int,
    on_done: Callable[[datetime, TriageResult], None],
) -> None:
    """Triage [since, until], or as much of it as the budget for one run covers.

    A run that exceeds its budget is refused before anything is fetched. Retrying
    it with the time since added can only fail again, so this halves the window
    until it fits and carries on from there. `on_done(end, result)` is called
    after each piece, oldest first; what is left over is for the next tick.
    """
    budget = max_traces
    processed = 0
    end = until
    sample: int | None = None
    while since < until:
        left = budget - processed
        try:
            result = run_window(since, end, left, sample)
        except (BudgetExceededError, WindowTooLargeError) as e:
            if isinstance(e, BudgetExceededError) and e.allowed_traces < left:
                budget = e.allowed_traces  # the cost cap allows less than max_traces
            if end - since > MIN_WINDOW:
                end = since + max((end - since) / 2, MIN_WINDOW)
                log.info("serve: over budget for one run; trying a window up to %s first", end)
                continue
            if processed:
                return  # the next tick starts with a full budget
            if sample is not None:
                budget = min(budget, sample - 1)  # the estimate was a little short
            if budget < 1 or isinstance(e, WindowTooLargeError):
                raise
            sample = budget
            log.error(
                "serve: %s The window from %s can't be split further, so only a sample of "
                "%d of its traces will be processed.",
                e,
                since.isoformat(),
                sample,
            )
            continue
        on_done(end, result)
        processed += result.run_report.trace_count
        since, end = end, min(until, end + 2 * (end - since))
        sample = None
        if processed * 2 >= budget:
            return


class ServePosition:
    """The end of the last window that was fully processed.

    Kept in a subdirectory of the queue directory, one file per combination of
    `identity` parts (backend, project, rubric), so daemons that share a queue
    don't move each other's position.
    """

    def __init__(self, queue_dir: Path, identity: list[str | None]) -> None:
        digest = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:16]
        self.path = queue_dir / STATE_SUBDIR / f"{digest}.json"

    def load(self) -> datetime | None:
        """The saved position, or None if there is none that can be used."""
        try:
            saved = datetime.fromisoformat(json.loads(self.path.read_text())["processed_until"])
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("ignoring unreadable serve position %s: %s", self.path, e)
            return None
        if saved.tzinfo is None or saved > datetime.now(UTC):
            log.warning("ignoring serve position %s: %s is not in the past", self.path, saved)
            return None
        return saved

    def save(self, processed_until: datetime) -> None:
        """Replace the file in one step. A failure costs only the next restart."""
        partial = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps({"processed_until": processed_until.isoformat()}))
            partial.replace(self.path)
        except OSError as e:
            log.warning("could not save the serve position to %s: %s", self.path, e)
