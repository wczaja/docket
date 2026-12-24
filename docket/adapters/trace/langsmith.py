"""LangSmith trace-backend adapter (design §5.1).

HTTP-only via httpx; no SDK dependency. LangSmith is SaaS-only (no
self-hosted in v1.0), so there's no docker-compose entry; testing uses
mocked transport + the cross-adapter parity check.

Endpoints used (public API at https://api.smith.langchain.com):

  - GET  /api/v1/sessions              (project name -> project UUID)
  - POST /api/v2/traces/query          (list the traces of a time window)
  - GET  /api/v2/traces/{id}/runs      (every run of one trace)
  - POST /api/v1/feedback              (write annotations as feedback objects)
  - GET  /api/v1/feedback              (read the checkpoint markers back)

The v2 endpoints replace `POST /api/v1/runs/query`, which LangSmith Cloud
turns off on 2027-02-15. They need LangSmith 0.16 or later.

Auth is the `x-api-key` header. The classifier's annotation lands as a
feedback object whose `key` carries the mode id and whose `feedback_source`
+ `metadata` carry the full provenance (run_id, rubric_version,
idempotency_key) for queryable dedup.

LangSmith's `run_type` enumeration maps cleanly onto OpenInference span
kinds: `llm` -> LLM, `tool` -> TOOL, `retriever` -> RETRIEVER, `embedding`
-> EMBEDDING, `chain` / anything else -> CHAIN.
"""

import json
import logging
import uuid
from datetime import datetime
from typing import Any, cast

import httpx

from docket.adapters._retry import request_with_retry
from docket.adapters._url import path_segment
from docket.adapters.base import TraceBackend
from docket.adapters.trace._decode import attach_payload, iso_to_unix_nano
from docket.errors import BackendError, WindowTooLargeError
from docket.models.classification import Annotation
from docket.models.trace import OpenInferenceTrace, Span, Status
from docket.observability import redact

log = logging.getLogger(__name__)

DEFAULT_LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"
# The project that LangSmith traces to unless told otherwise.
DEFAULT_LANGSMITH_PROJECT = "default"
_PAGE_SIZE = 100
_MAX_PAGES = 50  # safety cap to avoid runaway pagination
_MAX_MARKER_PAGES = 1000  # markers are tiny, and every run adds some
_PROCESSED_SENTINEL_KEY = "docket:processed"
# Without `selects`, v2 returns only the run ID. `EVENTS` is left out on purpose:
# it holds one entry per streamed token.
_RUN_FIELDS = [
    "ID",
    "NAME",
    "RUN_TYPE",
    "START_TIME",
    "END_TIME",
    "STATUS",
    "ERROR",
    "INPUTS",
    "OUTPUTS",
    "EXTRA",
    "PARENT_RUN_IDS",
    "TOTAL_TOKENS",
]


class LangsmithAdapter(TraceBackend):
    def __init__(
        self,
        endpoint: str = DEFAULT_LANGSMITH_ENDPOINT,
        *,
        api_key: str | None = None,
        project: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key
        self._project = project or DEFAULT_LANGSMITH_PROJECT
        self._timeout = timeout
        self._client = client
        self._project_id: str | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers: dict[str, str] = {}
            if self._api_key:
                headers["x-api-key"] = self._api_key
            self._client = httpx.AsyncClient(
                base_url=self._endpoint,
                headers=headers,
                timeout=self._timeout,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        params: dict[str, Any] | None = None,
        idempotent: bool = False,
    ) -> httpx.Response:
        """Send an HTTP request through the shared retry helper.

        429 is always retried (capped Retry-After honored, GMT HTTP-dates);
        5xx/transport errors are retried only when `idempotent=True`.
        """
        return await request_with_retry(
            self._get_client(),
            method,
            url,
            error_cls=BackendError,
            idempotent=idempotent,
            json_body=json_body,
            params=params,
        )

    async def _resolve_project_id(self) -> str:
        """Resolve `self._project` (a project name) to its UUID.

        LangSmith calls projects "sessions" in its v1 API. Its endpoints take
        UUIDs, not names. The result is cached for the lifetime of the adapter.
        If the caller already passed a UUID, it's accepted as-is.
        """
        if self._project_id is not None:
            return self._project_id
        try:
            uuid.UUID(self._project)
        except ValueError:
            pass
        else:
            self._project_id = self._project
            return self._project_id
        response = await self._request(
            "GET", "/api/v1/sessions", params={"name": self._project}, idempotent=True
        )
        if response.status_code >= 400:
            raise BackendError(
                f"LangSmith sessions lookup for {self._project!r} failed with "
                f"{response.status_code}: {redact(response.text)}"
            )
        try:
            parsed = response.json()
        except json.JSONDecodeError as e:
            raise BackendError(f"LangSmith sessions lookup returned non-JSON: {e}") from e
        if isinstance(parsed, list):
            sessions = parsed
        elif isinstance(parsed, dict):
            sessions = parsed.get("sessions") or parsed.get("data") or []
        else:
            sessions = []
        for session in sessions:
            if (
                isinstance(session, dict)
                and session.get("name") == self._project
                and isinstance(session.get("id"), str)
            ):
                project_id = str(session["id"])
                self._project_id = project_id
                return project_id
        raise BackendError(
            f"LangSmith project {self._project!r} not found. Choose one with "
            "--langsmith-project or LANGSMITH_PROJECT."
        )

    async def _get_items(
        self, method: str, url: str, query: dict[str, Any], *, context: str, too_many: BackendError
    ) -> list[dict[str, Any]]:
        """Read every page of a v2 listing.

        Raises `too_many` when `_MAX_PAGES` is exhausted while more pages
        remain: the design forbids truncating silently.
        """
        items: list[dict[str, Any]] = []
        for _ in range(_MAX_PAGES):
            sent = {"json_body": query} if method == "POST" else {"params": query}
            # Both queries are reads despite the POST verb, so idempotent.
            response = await self._request(method, url, idempotent=True, **sent)
            if response.status_code >= 400:
                hint = (
                    " docket needs LangSmith 0.16 or later."
                    if response.status_code in (404, 405, 501)
                    else ""
                )
                raise BackendError(
                    f"LangSmith: {context} failed with {response.status_code}: "
                    f"{redact(response.text)}{hint}"
                )
            data = _parse_json(response, context=context)
            page = data.get("items")
            if not isinstance(page, list):
                raise BackendError(
                    f"LangSmith: {context} returned non-list items: {type(page).__name__}"
                )
            items.extend(item for item in page if isinstance(item, dict))
            cursor = data.get("next_cursor")
            if not cursor:
                return items
            query = {**query, "cursor": cursor}
        raise too_many

    async def list_traces(
        self,
        since: datetime,
        until: datetime | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[str]:
        """The IDs of the traces whose root run started in the window."""
        del filter
        query: dict[str, Any] = {
            "project_id": await self._resolve_project_id(),
            "min_start_time": _to_iso(since),
            "selects": ["ID", "TRACE_ID"],
            "page_size": _PAGE_SIZE,
        }
        if until is not None:
            query["max_start_time"] = _to_iso(until)
        items = await self._get_items(
            "POST",
            "/api/v2/traces/query",
            query,
            context="listing traces",
            too_many=WindowTooLargeError(
                f"LangSmith: the window holds more than {_MAX_PAGES * _PAGE_SIZE} traces; "
                "narrow it and re-run rather than truncating silently."
            ),
        )
        ids: dict[str, None] = {}
        for item in items:
            root = item.get("root_run")
            trace_id = (root.get("trace_id") or root.get("id")) if isinstance(root, dict) else None
            if isinstance(trace_id, str):
                ids[trace_id] = None
        return list(ids)

    async def get_trace(self, trace_id: str) -> OpenInferenceTrace:
        segment = path_segment(trace_id, what="LangSmith trace ID", error_cls=BackendError)
        runs = await self._get_items(
            "GET",
            f"/api/v2/traces/{segment}/runs",
            {
                "project_id": await self._resolve_project_id(),
                "selects": _RUN_FIELDS,
                "page_size": _PAGE_SIZE,
            },
            context=f"reading trace {trace_id!r}",
            too_many=BackendError(
                f"LangSmith: trace {trace_id!r} has more than {_MAX_PAGES * _PAGE_SIZE} runs."
            ),
        )
        if not runs:
            raise BackendError(
                f"LangSmith trace {trace_id!r} not found in project {self._project!r}"
            )
        spans = [span for run in runs if (span := _run_to_span(run, trace_id)) is not None]
        if not spans:
            raise BackendError(
                f"LangSmith trace {trace_id!r} has no spans with parseable timestamps"
            )
        return OpenInferenceTrace(trace_id=trace_id, spans=spans)

    async def annotate_trace(self, trace_id: str, annotation: Annotation) -> None:
        body = {
            # LangSmith upserts feedback by client-supplied id; deriving it
            # from the idempotency key makes re-runs overwrite, not duplicate.
            "id": _deterministic_id(annotation.idempotency_key()),
            "run_id": trace_id,
            "trace_id": trace_id,
            "session_id": await self._resolve_project_id(),
            "key": f"docket:{annotation.mode_id}",
            "value": "positive" if annotation.positive else "negative",
            "score": _score(annotation.confidence),
            "comment": annotation.excerpt,
            "feedback_source": {"type": "model", "metadata": {"source": "docket"}},
            "extra": {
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
        # The deterministic client-supplied id makes this POST a true upsert,
        # so a retry after a 5xx/timeout cannot duplicate — idempotent.
        response = await self._request("POST", "/api/v1/feedback", json_body=body, idempotent=True)
        if response.status_code >= 400:
            raise BackendError(
                f"LangSmith feedback POST failed with "
                f"{response.status_code}: {redact(response.text)}"
            )

    async def search_traces(self, query: str, k: int = 10) -> list[str]:
        del query, k
        raise NotImplementedError(
            "LangSmith semantic search is not exposed in v1.0; use `list_traces` with a "
            "time window and post-filter in-process."
        )

    async def mark_trace_processed(
        self,
        trace_id: str,
        *,
        run_id: str,
        rubric_version: str,
    ) -> None:
        sentinel_key = f"{trace_id}|{run_id}|{rubric_version}|{_PROCESSED_SENTINEL_KEY}"
        body = {
            # Same upsert mechanics as annotate_trace: re-marking the same
            # (trace, run, rubric) is a no-op, not a duplicate.
            "id": _deterministic_id(sentinel_key),
            "run_id": trace_id,
            "trace_id": trace_id,
            "session_id": await self._resolve_project_id(),
            "key": _PROCESSED_SENTINEL_KEY,
            "value": "processed",
            "score": 1.0,
            "comment": "docket Phase 11 resumability sentinel",
            "feedback_source": {"type": "model", "metadata": {"source": "docket"}},
            "extra": {
                "run_id": run_id,
                "rubric_version": rubric_version,
            },
        }
        # The deterministic client-supplied id makes this POST a true upsert,
        # so a retry after a 5xx/timeout cannot duplicate — idempotent.
        response = await self._request("POST", "/api/v1/feedback", json_body=body, idempotent=True)
        if response.status_code >= 400:
            raise BackendError(
                f"LangSmith: sentinel feedback POST failed with "
                f"{response.status_code}: {redact(response.text)}"
            )

    async def list_processed_trace_ids(
        self,
        *,
        run_id: str,
        since: datetime,
        until: datetime | None = None,
    ) -> set[str]:
        """The traces that `mark_trace_processed` marked for this docket run.

        `until` is not used: a marker's own time is when the trace was
        processed, which is normally after the window has ended. It can't be
        earlier than the trace, so `since` still holds.
        """
        del until
        processed: set[str] = set()
        project_id = await self._resolve_project_id()
        for page in range(_MAX_MARKER_PAGES):
            params: dict[str, Any] = {
                "key": _PROCESSED_SENTINEL_KEY,
                "session": project_id,
                "min_created_at": _to_iso(since),
                "limit": _PAGE_SIZE,
                "offset": page * _PAGE_SIZE,
            }
            response = await self._request(
                "GET", "/api/v1/feedback", params=params, idempotent=True
            )
            if response.status_code >= 400:
                raise BackendError(
                    f"LangSmith feedback listing failed with "
                    f"{response.status_code}: {redact(response.text)}"
                )
            try:
                items = response.json()
            except ValueError as e:
                raise BackendError(f"LangSmith feedback listing returned non-JSON: {e}") from e
            if not isinstance(items, list):
                raise BackendError(
                    f"LangSmith feedback listing returned a non-list: {type(items).__name__}"
                )
            for item in items:
                extra = item.get("extra") if isinstance(item, dict) else None
                if isinstance(extra, dict) and extra.get("run_id") == run_id:
                    processed.add(str(item.get("run_id")))
            if len(items) < _PAGE_SIZE:
                return processed
        raise BackendError(
            f"LangSmith: more than {_MAX_MARKER_PAGES * _PAGE_SIZE} checkpoint markers since "
            f"{_to_iso(since)}; narrow the time window."
        )


def _to_iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _deterministic_id(idempotency_key: str) -> str:
    """Stable UUIDv5 derived from the idempotency key, used as the
    client-supplied feedback id that LangSmith upserts on."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, idempotency_key))


def _score(confidence: float | None) -> float | None:
    """LangSmith rejects scores with more than 4 decimal places."""
    return None if confidence is None else round(confidence, 4)


def _parse_json(response: httpx.Response, *, context: str) -> dict[str, Any]:
    try:
        parsed = response.json()
    except json.JSONDecodeError as e:
        raise BackendError(f"LangSmith {context} returned non-JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise BackendError(f"LangSmith {context} returned non-object: {type(parsed).__name__}")
    return cast(dict[str, Any], parsed)


_RUN_TYPE_KIND_MAP: dict[str, str] = {
    "llm": "LLM",
    "chat_model": "LLM",
    "tool": "TOOL",
    "retriever": "RETRIEVER",
    "embedding": "EMBEDDING",
    "chain": "CHAIN",
    "parser": "CHAIN",
    "agent": "AGENT",
}


def _run_to_span(run: dict[str, Any], trace_id: str) -> Span | None:
    """Heuristic LangSmith run -> OpenInference Span translation.

    Returns None (with a redacted warning) when neither timestamp is
    parseable rather than fabricating epoch values."""
    span_id = str(run.get("id", ""))
    ancestors = run.get("parent_run_ids")
    parent = str(ancestors[-1]) if isinstance(ancestors, list) and ancestors else None
    run_type = str(run.get("run_type") or "chain").lower()
    kind = _RUN_TYPE_KIND_MAP.get(run_type, "CHAIN")
    name = str(run.get("name") or run_type)
    start_ns = iso_to_unix_nano(run.get("start_time"))
    end_ns = iso_to_unix_nano(run.get("end_time"))
    if start_ns is None:
        start_ns = end_ns  # zero-duration span beats a ~56-year epoch latency
    if end_ns is None:
        end_ns = start_ns
    if start_ns is None or end_ns is None:
        log.warning(
            "LangSmith: skipping run %s in trace %s: no parseable timestamps",
            redact(span_id),
            redact(str(trace_id)),
        )
        return None

    attributes: dict[str, Any] = {"openinference.span.kind": kind}
    if kind == "LLM" and (model := _model_name(run.get("extra"))) is not None:
        attributes["llm.model_name"] = model
    tokens = run.get("total_tokens")
    if kind == "LLM" and isinstance(tokens, (int, float)):
        attributes["llm.token_count.total"] = int(tokens)
    attach_payload(
        attributes, kind=kind, name=name, inputs=run.get("inputs"), outputs=run.get("outputs")
    )

    # Absent status normalizes to UNSET (parity with the Phoenix adapter);
    # OK only when LangSmith explicitly reports success.
    error = run.get("error")
    message = error if isinstance(error, str) and error else None
    status = str(run.get("status")).lower()
    status_code = "UNSET"
    if message is not None or status == "error":
        status_code = "ERROR"
    elif status == "success":
        status_code = "OK"

    return Span(
        span_id=span_id,
        trace_id=trace_id,
        parent_span_id=parent,
        name=name,
        start_time_unix_nano=start_ns,
        end_time_unix_nano=end_ns,
        attributes=attributes,
        status=Status(code=cast(Any, status_code), message=message),
    )


def _model_name(extra: Any) -> str | None:
    if not isinstance(extra, dict):
        return None
    for section, key in (
        ("invocation_params", "model"),
        ("invocation_params", "model_name"),
        ("metadata", "ls_model_name"),
    ):
        values = extra.get(section)
        name = values.get(key) if isinstance(values, dict) else None
        if isinstance(name, str):
            return name
    return None
