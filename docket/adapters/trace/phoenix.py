"""Phoenix trace-backend adapter (design §5.1).

Reads traces, spans, and annotations through Phoenix's documented REST API
(`/v1/projects/{project}/...`) and writes span annotations through
`/v1/span_annotations`. Needs Phoenix 13.15 or newer, the first release with
the per-project trace listing. The GraphQL endpoint is deliberately not used:
its schema is internal to the Phoenix UI and changes without notice.

The unit tests mock HTTP, so they can only check this adapter against our idea
of Phoenix. `tests/contract/test_phoenix_contract.py` checks it against a real
server and runs in CI for the oldest supported and a current Phoenix release.
"""

import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from urllib.parse import quote

import httpx

from docket.adapters._retry import request_with_retry
from docket.adapters.base import TraceBackend
from docket.errors import BackendError, WindowTooLargeError
from docket.models.classification import Annotation
from docket.models.trace import Event, OpenInferenceTrace, Span, Status
from docket.observability import redact

log = logging.getLogger(__name__)

DEFAULT_PHOENIX_PROJECT = "default"  # Phoenix files traces here when an app names no project
MIN_PHOENIX_VERSION = "13.15"

_TRACE_PAGE_SIZE = 1000  # Phoenix's maximum
_TRACE_PAGE_SIZE_WITH_SPANS = 200
_SPAN_PAGE_SIZE = 500
_ANNOTATION_PAGE_SIZE = 1000
_ANNOTATION_SPAN_ID_BATCH = 100  # span IDs travel in the query string; keeps URLs under ~3 KB
_MAX_PAGES = 50  # safety cap to avoid runaway pagination; mirrors the other adapters
_PROCESSED_SENTINEL_NAME = "docket:processed"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# Phoenix parses these JSON-string attributes on ingest and returns them split
# into one key per leaf (`tool.parameters.path`), so they have to be regrouped.
_JSON_ATTRIBUTE_RE = re.compile(
    r"^((?:.+?\.)?(?:tool\.parameters|document\.metadata|llm\.prompt_template\.variables)"
    r"|metadata)\.(.+)$"
)


class PhoenixAdapter(TraceBackend):
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        project: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._project_was_chosen = bool(project)
        self._project = project or DEFAULT_PHOENIX_PROJECT
        self._timeout = timeout
        self._client = client

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers: dict[str, str] = {}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=headers,
                timeout=self._timeout,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def list_traces(
        self,
        since: datetime,
        until: datetime | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[str]:
        """Trace IDs in the project whose start time is in `[since, until)`, oldest first."""
        del filter  # Phoenix filter passthrough lands when a real use-case shows up
        traces = await self._collect_traces(since, until)
        if not traces and not self._project_was_chosen:
            await self._warn_if_other_projects()
        return list(traces)

    async def get_trace(self, trace_id: str) -> OpenInferenceTrace:
        nodes = await self._collect_spans(trace_id)
        # Phoenix returns the newest span first; the judge has to read the
        # trace in the order it happened. Reversing before the (stable) sort
        # keeps ingestion order for spans that share a start time.
        spans = sorted(
            (span for node in reversed(nodes) if (span := _decode_phoenix_span(node)) is not None),
            key=lambda span: span.start_time_unix_nano,
        )
        if not spans:
            raise BackendError(f"Phoenix: trace {trace_id!r} returned no spans")
        return OpenInferenceTrace(trace_id=trace_id, spans=spans)

    async def annotate_trace(self, trace_id: str, annotation: Annotation) -> None:
        # A trace ID is not a span ID: Phoenix span annotations must target a
        # real span, so we anchor triage annotations on the trace's root span.
        root_span_id = await self._resolve_anchor_span_id(trace_id)
        body = {
            "data": [
                {
                    "span_id": root_span_id,
                    "trace_id": trace_id,
                    "name": f"docket:{annotation.mode_id}",
                    # Phoenix upserts span annotations on (span, name, identifier),
                    # which is what makes re-runs idempotent (design §5.1).
                    "identifier": annotation.idempotency_key(),
                    "annotator_kind": "LLM",
                    "result": {
                        "label": "positive" if annotation.positive else "negative",
                        "score": annotation.confidence,
                        "explanation": annotation.excerpt,
                    },
                    "metadata": {
                        # Notes first; provenance keys last so a stray note
                        # (e.g. keyed "run_id") can't clobber them.
                        **annotation.notes,
                        "run_id": annotation.run_id,
                        "rubric_version": annotation.rubric_version,
                        "mode_id": annotation.mode_id,
                        "severity": annotation.severity,
                        "idempotency_key": annotation.idempotency_key(),
                    },
                }
            ]
        }
        client = self._get_client()
        # The deterministic `identifier` makes this POST a true upsert, so a
        # retry after a 5xx/timeout cannot duplicate — idempotent.
        response = await request_with_retry(
            client,
            "POST",
            "/v1/span_annotations",
            error_cls=BackendError,
            idempotent=True,
            json_body=body,
        )
        if response.status_code >= 400:
            raise BackendError(
                f"Phoenix: annotation POST failed with "
                f"{response.status_code}: {redact(response.text)}"
            )

    async def search_traces(self, query: str, k: int = 10) -> list[str]:
        del query, k
        raise NotImplementedError(
            "Phoenix does not expose semantic search through its API; "
            "use `list_traces` with a time window and post-filter in-process."
        )

    async def mark_trace_processed(
        self,
        trace_id: str,
        *,
        run_id: str,
        rubric_version: str,
    ) -> None:
        root_span_id = await self._resolve_anchor_span_id(trace_id)
        # Same upsert mechanics as annotate_trace: re-marking the same
        # (trace, run, rubric) overwrites rather than duplicates.
        sentinel_key = f"{trace_id}|{run_id}|{rubric_version}|{_PROCESSED_SENTINEL_NAME}"
        body = {
            "data": [
                {
                    "span_id": root_span_id,
                    "trace_id": trace_id,
                    "name": _PROCESSED_SENTINEL_NAME,
                    "identifier": sentinel_key,
                    "annotator_kind": "LLM",
                    "result": {
                        "label": "processed",
                        "score": 1.0,
                        "explanation": "docket Phase 11 resumability sentinel",
                    },
                    "metadata": {
                        "run_id": run_id,
                        "rubric_version": rubric_version,
                    },
                }
            ]
        }
        client = self._get_client()
        # The deterministic `identifier` makes this POST a true upsert, so a
        # retry after a 5xx/timeout cannot duplicate — idempotent.
        response = await request_with_retry(
            client,
            "POST",
            "/v1/span_annotations",
            error_cls=BackendError,
            idempotent=True,
            json_body=body,
        )
        if response.status_code >= 400:
            raise BackendError(
                f"Phoenix: sentinel annotation POST failed with "
                f"{response.status_code}: {redact(response.text)}"
            )

    async def list_processed_trace_ids(
        self,
        *,
        run_id: str,
        since: datetime,
        until: datetime | None = None,
    ) -> set[str]:
        # Phoenix looks annotations up by span ID, so find the span each
        # trace's sentinel would sit on and ask about those. The window scope
        # keeps the result set bounded even for high-volume projects.
        traces = await self._collect_traces(since, until, include_spans=True)
        trace_id_by_anchor: dict[str, str] = {}
        for trace_id, trace in traces.items():
            anchor = _anchor_span_id(trace.get("spans") or [])
            if anchor is not None:
                trace_id_by_anchor[anchor] = trace_id
        anchors = list(trace_id_by_anchor)
        processed: set[str] = set()
        for i in range(0, len(anchors), _ANNOTATION_SPAN_ID_BATCH):
            for ann in await self._collect_sentinels(anchors[i : i + _ANNOTATION_SPAN_ID_BATCH]):
                metadata = ann.get("metadata")
                if (
                    ann.get("name") == _PROCESSED_SENTINEL_NAME
                    and isinstance(metadata, dict)
                    and metadata.get("run_id") == run_id
                    and (tid := trace_id_by_anchor.get(str(ann.get("span_id")))) is not None
                ):
                    processed.add(tid)
        return processed

    async def _collect_traces(
        self,
        since: datetime,
        until: datetime | None,
        *,
        include_spans: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Trace records in the window keyed by trace ID, oldest first.

        Pages by start time instead of following `next_cursor`: before the
        cursor carried a sort key, Phoenix ordered by start time but resumed by
        row ID, which skips traces that were ingested out of order. Each page
        restarts at the last start time seen (inclusive), so ties are re-read
        and dropped here rather than lost.
        """
        limit = _TRACE_PAGE_SIZE_WITH_SPANS if include_spans else _TRACE_PAGE_SIZE
        params: dict[str, Any] = {
            "start_time": _to_iso(since),
            "sort": "start_time",
            "order": "asc",
            "limit": limit,
        }
        if until is not None:
            params["end_time"] = _to_iso(until)
        if include_spans:
            params["include_spans"] = "true"
        # The same ceiling either way, or a window that lists fine couldn't resume.
        max_traces = _MAX_PAGES * _TRACE_PAGE_SIZE
        collected: dict[str, dict[str, Any]] = {}
        for _ in range(max_traces // limit):
            page, next_cursor = await self._get_page("traces", params)
            for trace in page:
                trace_id = trace.get("trace_id")
                if isinstance(trace_id, str) and trace_id:
                    collected.setdefault(trace_id, trace)
            if not page or next_cursor is None:
                return collected
            resume_at = page[-1].get("start_time")
            if not isinstance(resume_at, str) or resume_at == page[0].get("start_time"):
                raise BackendError(
                    f"Phoenix: more than {limit} traces share the start time {resume_at!r}; "
                    "docket cannot page past them without skipping some."
                )
            params["start_time"] = resume_at
        raise WindowTooLargeError(_page_cap_message("listing traces", max_traces, "traces"))

    async def _collect_spans(
        self, trace_id: str, *, roots_only: bool = False
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"trace_id": trace_id, "limit": _SPAN_PAGE_SIZE}
        if roots_only:
            params["parent_id"] = "null"
        spans = await self._follow_cursor("spans", params, context=f"reading trace {trace_id!r}")
        if any(_safe_get(span, "context", "trace_id") != trace_id for span in spans):
            # Older servers ignore the unknown filter and return every span in
            # the project; judging that as one trace would be silently wrong.
            raise BackendError(
                f"Phoenix ignored the trace_id filter. {_version_hint(self._base_url)}"
            )
        return spans

    async def _collect_sentinels(self, span_ids: list[str]) -> list[dict[str, Any]]:
        return await self._follow_cursor(
            "span_annotations",
            {
                "span_ids": span_ids,
                "include_annotation_names": _PROCESSED_SENTINEL_NAME,
                "limit": _ANNOTATION_PAGE_SIZE,
            },
            context="reading checkpoint annotations",
        )

    async def _follow_cursor(
        self, resource: str, params: dict[str, Any], *, context: str
    ) -> list[dict[str, Any]]:
        """Read every page of a cursor-paginated project resource.

        Raises `BackendError` when `_MAX_PAGES` is exhausted while more pages
        remain — the design forbids silently truncating a window or a trace.
        """
        collected: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            page, cursor = await self._get_page(
                resource, params if cursor is None else {**params, "cursor": cursor}
            )
            collected.extend(page)
            if cursor is None:
                return collected
        raise BackendError(_page_cap_message(context, _MAX_PAGES * int(params["limit"]), "records"))

    async def _resolve_anchor_span_id(self, trace_id: str) -> str:
        """The span that carries docket's annotations for this trace.

        No cross-call caching — the runtime is stateless by design.
        """
        spans = await self._collect_spans(trace_id, roots_only=True)
        if not spans:
            # The root lives in a service that doesn't report to this Phoenix.
            spans = await self._collect_spans(trace_id)
        anchor = _anchor_span_id(spans)
        if anchor is None:
            raise BackendError(f"Phoenix: could not resolve a root span for trace {trace_id!r}")
        return anchor

    async def _warn_if_other_projects(self) -> None:
        """An empty default project usually means the app logs to a named one."""
        try:
            body = await self._get_json("/v1/projects", {})
        except BackendError as e:
            log.debug("could not list Phoenix projects: %s", e)
            return
        others = sorted(
            str(p["name"])
            for p in body.get("data") or []
            if isinstance(p, dict) and p.get("name") not in (None, self._project)
        )
        if others:
            log.warning(
                "Phoenix project %r has no traces in this window, but other projects exist: %s. "
                "Choose one with --phoenix-project or PHOENIX_PROJECT_NAME.",
                self._project,
                ", ".join(others),
            )

    async def _get_page(
        self, resource: str, params: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """One page of `/v1/projects/{project}/{resource}` plus its next cursor."""
        path = f"/v1/projects/{quote(self._project, safe='')}/{resource}"
        body = await self._get_json(path, params)
        data = body.get("data")
        if not isinstance(data, list):
            raise BackendError(f"Phoenix: {path} response has no `data` list")
        cursor = body.get("next_cursor")
        return (
            [item for item in data if isinstance(item, dict)],
            cursor if isinstance(cursor, str) and cursor else None,
        )

    async def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        response = await request_with_retry(
            self._get_client(),
            "GET",
            path,
            error_cls=BackendError,
            idempotent=True,
            params=params,
        )
        if response.status_code == 404:
            raise BackendError(
                f"Phoenix returned 404 for project {self._project!r}: {redact(response.text)}. "
                "Set the project with --phoenix-project or PHOENIX_PROJECT_NAME."
            )
        if response.status_code >= 400:
            raise BackendError(
                f"Phoenix GET {path} failed with {response.status_code}: {redact(response.text)}"
            )
        try:
            parsed = response.json()
        except ValueError as e:
            # Phoenix answers unknown routes with its web UI and a 200.
            raise BackendError(
                f"Phoenix returned non-JSON for {path}. {_version_hint(self._base_url)}"
            ) from e
        if not isinstance(parsed, dict):
            raise BackendError(f"Phoenix {path} returned non-object: {type(parsed).__name__}")
        return cast(dict[str, Any], parsed)


def _version_hint(base_url: str) -> str:
    return (
        f"docket needs Phoenix {MIN_PHOENIX_VERSION} or newer; check the version running at "
        f"{base_url} and that the URL points at Phoenix itself."
    )


def _page_cap_message(context: str, cap: int, noun: str) -> str:
    return (
        f"Phoenix: {context} exceeded the safety cap of {cap} {noun} with more pages "
        "remaining; narrow the time window and re-run rather than truncating silently."
    )


def _to_iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _safe_get(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _anchor_span_id(spans: list[dict[str, Any]]) -> str | None:
    """Pick the span annotations hang off: the earliest root, or the earliest
    span when the root was never ingested. Accepts both REST span shapes (the
    full one nests IDs under `context`; the trace listing's does not)."""
    keyed = [
        (
            bool(span.get("parent_id")),
            _iso_to_unix_nano(str(span.get("start_time") or "")) or 0,
            span_id,
        )
        for span in spans
        if isinstance(
            span_id := span.get("span_id") or _safe_get(span, "context", "span_id"),
            str,
        )
    ]
    return min(keyed)[2] if keyed else None


def _restore_attributes(span: dict[str, Any]) -> dict[str, Any]:
    """Undo the two changes Phoenix makes to OpenInference attributes.

    It moves `openinference.span.kind` to a top-level `span_kind`, and splits
    the JSON-string attributes into one key per leaf.
    """
    raw = span.get("attributes")
    raw = raw if isinstance(raw, dict) else {}
    attributes: dict[str, Any] = {}
    leaves: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if match := _JSON_ATTRIBUTE_RE.match(key):
            leaves.setdefault(match.group(1), {})[match.group(2)] = value
        else:
            attributes[key] = value
    for key, group in leaves.items():
        attributes[key] = _nest(group)
    kind = span.get("span_kind")
    if isinstance(kind, str) and kind and kind != "UNKNOWN":
        attributes["openinference.span.kind"] = kind
    return attributes


def _nest(leaves: dict[str, Any]) -> dict[str, Any]:
    """`{"opts.force": True, "ids.0": 7}` -> `{"opts": {"force": True}, "ids": [7]}`."""
    split = {path: path.split(".") for path in leaves}
    prefixes = {".".join(parts[:i]) for parts in split.values() for i in range(1, len(parts))}
    if prefixes & leaves.keys():
        return dict(leaves)  # `a` and `a.b` both hold values; nesting would lose one
    root: dict[str, Any] = {}
    for path, (*parents, last) in split.items():
        current = root
        for part in parents:
            current = current.setdefault(part, {})
        current[last] = leaves[path]
    return {key: _listify(value) for key, value in root.items()}


def _listify(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    converted = {key: _listify(item) for key, item in value.items()}
    if converted and set(converted) == {str(i) for i in range(len(converted))}:
        return [converted[str(i)] for i in range(len(converted))]
    return converted


def _decode_phoenix_span(node: dict[str, Any]) -> Span | None:
    """Decode one REST span; returns None (with a redacted warning)
    when neither timestamp is parseable rather than fabricating epoch values."""
    trace_id = _safe_get(node, "context", "trace_id", default="")
    span_id = _safe_get(node, "context", "span_id", default="")
    events = [
        Event(
            name=e.get("name", ""),
            time_unix_nano=_iso_to_unix_nano(str(e.get("timestamp") or "")) or 0,
            attributes=e.get("attributes") or {},
        )
        for e in node.get("events") or []
        if isinstance(e, dict)
    ]
    start_ns = _iso_to_unix_nano(str(node.get("start_time") or ""))
    end_ns = _iso_to_unix_nano(str(node.get("end_time") or ""))
    if start_ns is None:
        start_ns = end_ns  # zero-duration span beats a ~56-year epoch latency
    if end_ns is None:
        end_ns = start_ns
    if start_ns is None or end_ns is None:
        log.warning(
            "Phoenix: skipping span %s in trace %s: no parseable timestamps",
            redact(str(span_id)),
            redact(str(trace_id)),
        )
        return None
    return Span(
        span_id=span_id,
        trace_id=trace_id,
        parent_span_id=node.get("parent_id") or None,
        name=node.get("name") or "",
        start_time_unix_nano=start_ns,
        end_time_unix_nano=end_ns,
        attributes=_restore_attributes(node),
        events=events,
        status=Status(
            code=_normalize_status_code(node.get("status_code")),
            message=node.get("status_message") or None,
        ),
    )


def _normalize_status_code(raw: Any) -> Any:
    upper = raw.upper() if isinstance(raw, str) else ""
    return upper if upper in ("OK", "ERROR") else "UNSET"


def _iso_to_unix_nano(iso: str) -> int | None:
    """ISO-8601 -> unix nanos. Offset-less timestamps are UTC (never host
    local time); unparseable input returns None for the caller to handle."""
    if not iso:
        return None
    cleaned = iso.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    # Integer arithmetic: a float can't hold present-day epoch nanoseconds exactly.
    return (dt - _EPOCH) // timedelta(microseconds=1) * 1000
