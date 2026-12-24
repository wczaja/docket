"""Typed exception hierarchy. All raised exceptions inherit from DocketError."""


class DocketError(Exception):
    """Base class for all docket errors. Never raise directly; raise a subclass."""


class ConfigError(DocketError):
    """Failed to load or validate docket.yaml."""


class CredentialError(DocketError):
    """A required credential (API key, token) is missing or invalid."""


class RubricError(DocketError):
    """Base class for rubric-related errors."""


class RubricValidationError(RubricError):
    """A rubric failed schema or semantic validation."""


class RubricImportError(RubricError):
    """A rubric's `imports:` could not be resolved."""


class DetectionError(DocketError):
    """A detector failed to evaluate a trace."""


class UnreadableTraceError(DetectionError):
    """A trace has no text for an LLM judge to read. Retrying can't help."""


class BackendError(DocketError):
    """A trace backend adapter failed."""


class WindowTooLargeError(BackendError):
    """A time window holds more traces than the adapter will list in one go."""


class TrackerError(DocketError):
    """A tracker adapter failed."""


class BudgetExceededError(DocketError):
    """A run would exceed `max_traces_per_run` or `max_estimated_cost_usd`.

    `trace_count` is the size of the refused run and `allowed_traces` is how many
    of those traces the budget covers.
    """

    def __init__(self, message: str, *, trace_count: int = 0, allowed_traces: int = 0) -> None:
        super().__init__(message)
        self.trace_count = trace_count
        self.allowed_traces = allowed_traces
