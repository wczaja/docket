"""Langfuse trace-backend adapter (design §5.1).

Talks to Langfuse's public REST API directly via httpx; no SDK dependency.
Langfuse 4 removed the endpoints that earlier servers have for reading traces
and scores, so the adapter asks the server for its version (on
GET /api/public/health) and uses the matching set:

  Langfuse 4 and Langfuse Cloud
  - GET  /api/public/v2/observations   (list root observations; read a trace)
  - GET  /api/public/v3/scores         (read the checkpoint markers back)

  Self-hosted Langfuse 2 and 3
  - GET  /api/public/traces            (list with timestamp + page filters)
  - GET  /api/public/traces/{traceId}  (single trace with nested observations)
  - GET  /api/public/scores            (read the checkpoint markers back)

  Both
  - POST /api/public/scores            (write annotations as Langfuse scores)

Auth is HTTP Basic with `(public_key, secret_key)`. The classifier's
annotation lands as a Langfuse score whose `name` carries the mode id and
whose `metadata` carries the full provenance (`run_id`, `rubric_version`,
idempotency key) for queryable dedup.

Langfuse observations don't map 1:1 to OpenInference spans -- we apply a
small heuristic translation that mirrors what the openinference-langfuse
exporters do: GENERATION -> LLM, the rest become SPAN/CHAIN with our
attribute namespaces filled in best-effort from the Langfuse input/output
shape.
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
from docket.adapters.trace._decode import attach_payload, iso_to_unix_nano, parse_json
from docket.errors import BackendError, WindowTooLargeError
from docket.models.classification import Annotation
from docket.models.trace import OpenInferenceTrace, Span, Status
from docket.observability import redact

log = logging.getLogger(__name__)

_PAGE_SIZE = 100
_MAX_PAGES = 50  # safety cap to avoid runaway pagination
_MAX_MARKER_PAGES = 1000  # markers are tiny, and every run adds some
_PROCESSED_SENTINEL_NAME = "docket:processed"


class LangfuseAdapter(TraceBackend):
    def __init__(
        self,
        host: str,
        *,
        public_key: str | None = None,
        secret_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._host = host.rstrip("/")
        self._public_key = public_key
        self._secret_key = secret_key
        self._timeout = timeout
        self._client = client
        self._uses_v4_api: bool | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            auth: httpx.BasicAuth | None = None
            if self._public_key and self._secret_key:
                auth = httpx.BasicAuth(self._public_key, self._secret_key)
            self._client = httpx.AsyncClient(
                base_url=self._host,
                auth=auth,
                timeout=self._timeout,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET a JSON object. Reads are idempotent, so 5xx and timeouts are retried."""
        response = await request_with_retry(
            self._get_client(),
            "GET",
            url,
            error_cls=BackendError,
            idempotent=True,
            params=params,
        )
        if response.status_code >= 400:
            raise BackendError(
                f"Langfuse GET {url} failed with {response.status_code}: {redact(response.text)}"
            )
        try:
            parsed = response.json()
        except json.JSONDecodeError as e:
            raise BackendError(f"Langfuse GET {url} returned non-JSON: {e}") from e
        if not isinstance(parsed, dict):
            raise BackendError(f"Langfuse GET {url} returned non-object: {type(parsed).__name__}")
        return cast(dict[str, Any], parsed)

    async def _get_pages(
        self, url: str, params: dict[str, Any], *, max_pages: int, too_many: BackendError
    ) -> list[dict[str, Any]]:
        """Read every page of a listing, by cursor on Langfuse 4 and by page
        number before that.

        Raises `too_many` when `max_pages` is exhausted while more pages
        remain: the design forbids truncating silently.
        """
        by_cursor = await self._has_v4_api()
        items: list[dict[str, Any]] = []
        position: dict[str, Any] = {} if by_cursor else {"page": 1}
        for page_number in range(1, max_pages + 1):
            data = await self._get(url, {**params, **position})
            page = data.get("data") or []
            if not isinstance(page, list):
                raise BackendError(
                    f"Langfuse GET {url} returned non-list `data`: {type(page).__name__}"
                )
            items.extend(item for item in page if isinstance(item, dict))
            if by_cursor:
                # A page can be short, or even empty, with more pages to come.
                cursor = (data.get("meta") or {}).get("cursor")
                if not cursor:
                    return items
                position = {"cursor": cursor}
            elif len(page) < params["limit"]:
                return items
            else:
                position = {"page": page_number + 1}
        raise too_many

    async def _has_v4_api(self) -> bool:
        if self._uses_v4_api is None:
            version = str((await self._get("/api/public/health")).get("version", ""))
            major = version.removeprefix("v").partition(".")[0]
            self._uses_v4_api = not major.isdigit() or int(major) >= 4
        return self._uses_v4_api

    async def list_traces(
        self,
        since: datetime,
        until: datetime | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[str]:
        del filter  # Langfuse filter passthrough lands when a real use-case shows up
        if await self._has_v4_api():
            # v4 has no trace objects, only observations that share a trace ID.
            # Root observations alone put a trace in the window it started in.
            url, id_key = "/api/public/v2/observations", "traceId"
            params: dict[str, Any] = {
                "fields": "core",
                "isRootObservation": "true",
                "fromStartTime": _to_iso(since),
                "limit": _PAGE_SIZE,
            }
            until_key = "toStartTime"
        else:
            url, id_key = "/api/public/traces", "id"
            params = {"fromTimestamp": _to_iso(since), "limit": _PAGE_SIZE}
            until_key = "toTimestamp"
        if until is not None:
            params[until_key] = _to_iso(until)
        items = await self._get_pages(
            url,
            params,
            max_pages=_MAX_PAGES,
            too_many=WindowTooLargeError(
                f"Langfuse: the window holds more than {_MAX_PAGES * _PAGE_SIZE} traces; "
                "narrow it and re-run rather than truncating silently."
            ),
        )
        # A dict, not a set: it drops duplicates and keeps the order.
        return list({item[id_key]: None for item in items if isinstance(item.get(id_key), str)})

    async def get_trace(self, trace_id: str) -> OpenInferenceTrace:
        segment = path_segment(trace_id, what="Langfuse trace ID", error_cls=BackendError)
        if await self._has_v4_api():
            observations = await self._get_pages(
                "/api/public/v2/observations",
                {
                    "traceId": trace_id,
                    "fields": "core,basic,io,model,usage",
                    "limit": _PAGE_SIZE,
                },
                max_pages=_MAX_PAGES,
                too_many=BackendError(
                    f"Langfuse: trace {trace_id!r} has more than {_MAX_PAGES * _PAGE_SIZE} "
                    "observations."
                ),
            )
            for observation in observations:  # v4 sends these as raw strings
                for key in ("input", "output"):
                    observation[key] = parse_json(observation.get(key))
        else:
            trace = await self._get(f"/api/public/traces/{segment}")
            observations = trace.get("observations") or []
            if not isinstance(observations, list):
                raise BackendError(
                    f"Langfuse trace {trace_id!r}: observations is not a list "
                    f"({type(observations).__name__})"
                )
            observations = _with_trace_payload(trace, observations)
        spans = [
            span
            for obs in observations
            if isinstance(obs, dict) and (span := _observation_to_span(obs, trace_id)) is not None
        ]
        if not spans:
            raise BackendError(f"Langfuse trace {trace_id!r} has no observations")
        return OpenInferenceTrace(trace_id=trace_id, spans=spans)

    async def _post_score(self, score: dict[str, Any], *, what: str) -> None:
        # The deterministic client-supplied id makes this POST a true upsert,
        # so a retry after a 5xx/timeout cannot duplicate — idempotent.
        response = await request_with_retry(
            self._get_client(),
            "POST",
            "/api/public/scores",
            error_cls=BackendError,
            idempotent=True,
            json_body=[score] if await self._has_v4_api() else score,
        )
        # 207: the batch arrived, but some of it (here, all of it) was rejected.
        if response.status_code >= 400 or response.status_code == 207:
            raise BackendError(
                f"Langfuse {what} POST failed with {response.status_code}: {redact(response.text)}"
            )

    async def annotate_trace(self, trace_id: str, annotation: Annotation) -> None:
        body = {
            # Langfuse upserts scores by client-supplied id; deriving it from
            # the idempotency key makes re-runs overwrite instead of duplicate.
            "id": _deterministic_id(annotation.idempotency_key()),
            "traceId": trace_id,
            "name": f"docket:{annotation.mode_id}",
            "value": 1.0 if annotation.positive else 0.0,
            "dataType": "NUMERIC",
            "comment": annotation.excerpt,
            "metadata": {
                # Notes first; provenance keys last so a stray note
                # (e.g. keyed "run_id") can't clobber them.
                **annotation.notes,
                "run_id": annotation.run_id,
                "rubric_version": annotation.rubric_version,
                "mode_id": annotation.mode_id,
                "severity": annotation.severity,
                "confidence": annotation.confidence,
                "idempotency_key": annotation.idempotency_key(),
            },
        }
        await self._post_score(body, what="score")

    async def search_traces(self, query: str, k: int = 10) -> list[str]:
        del query, k
        raise NotImplementedError(
            "Langfuse semantic search is not exposed via the public REST API in v1.0; "
            "use `list_traces` with a time window and post-filter in-process."
        )

    async def mark_trace_processed(
        self,
        trace_id: str,
        *,
        run_id: str,
        rubric_version: str,
    ) -> None:
        sentinel_key = f"{trace_id}|{run_id}|{rubric_version}|{_PROCESSED_SENTINEL_NAME}"
        body = {
            # Same upsert mechanics as annotate_trace: re-marking the same
            # (trace, run, rubric) is a no-op, not a duplicate.
            "id": _deterministic_id(sentinel_key),
            "traceId": trace_id,
            "name": _PROCESSED_SENTINEL_NAME,
            "value": 1.0,
            "dataType": "NUMERIC",
            "comment": "docket Phase 11 resumability sentinel",
            "metadata": {
                "run_id": run_id,
                "rubric_version": rubric_version,
            },
        }
        await self._post_score(body, what="sentinel score")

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
        params = {
            "name": _PROCESSED_SENTINEL_NAME,
            "fromTimestamp": _to_iso(since),
            "limit": _PAGE_SIZE,
        }
        url = "/api/public/scores"
        if await self._has_v4_api():
            url = "/api/public/v3/scores"
            params["fields"] = "details,subject"
        markers = await self._get_pages(
            url,
            params,
            max_pages=_MAX_MARKER_PAGES,
            too_many=BackendError(
                f"Langfuse: more than {_MAX_MARKER_PAGES * _PAGE_SIZE} checkpoint markers since "
                f"{_to_iso(since)}; narrow the time window."
            ),
        )
        processed: set[str] = set()
        for marker in markers:
            metadata, subject = marker.get("metadata"), marker.get("subject")
            if isinstance(metadata, dict) and metadata.get("run_id") == run_id:
                trace_id = subject.get("id") if isinstance(subject, dict) else marker.get("traceId")
                if isinstance(trace_id, str):
                    processed.add(trace_id)
        return processed


def _to_iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _deterministic_id(idempotency_key: str) -> str:
    """Stable UUIDv5 derived from the idempotency key, used as the
    client-supplied score id that Langfuse upserts on."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, idempotency_key))


_OBSERVATION_KIND_MAP: dict[str, str] = {
    "GENERATION": "LLM",
    "SPAN": "CHAIN",
    "EVENT": "CHAIN",
    "AGENT": "AGENT",
    "TOOL": "TOOL",
    "EMBEDDING": "EMBEDDING",
    "RETRIEVER": "RETRIEVER",
}


def _with_trace_payload(trace: dict[str, Any], observations: list[Any]) -> list[Any]:
    """Keep the input and output that Langfuse 2 and 3 store on the trace itself.

    They are often the only record of the user's question and the final answer.
    They go onto the trace's root observation, or make one if there is none.
    """
    payload = {k: trace[k] for k in ("input", "output") if trace.get(k) is not None}
    if not payload:
        return observations
    roots = [o for o in observations if isinstance(o, dict) and not o.get("parentObservationId")]
    if not roots:
        root = {
            "id": trace.get("id"),
            "name": trace.get("name") or "trace",
            "startTime": trace.get("timestamp"),
        }
        return [{**root, **payload}, *observations]
    root = min(roots, key=lambda o: str(o.get("startTime")))
    for key, value in payload.items():
        if root.get(key) is None:
            root[key] = value
    return observations


def _observation_to_span(obs: dict[str, Any], trace_id: str) -> Span | None:
    """Heuristic Langfuse observation -> OpenInference Span translation.

    Returns None (with a redacted warning) when neither timestamp is
    parseable rather than fabricating epoch values."""
    span_id = str(obs.get("id", ""))
    parent = obs.get("parentObservationId") or None
    obs_type = str(obs.get("type") or "SPAN").upper()
    kind = _OBSERVATION_KIND_MAP.get(obs_type, "CHAIN")
    name = str(obs.get("name") or obs_type.lower())
    start_ns = iso_to_unix_nano(obs.get("startTime"))
    end_ns = iso_to_unix_nano(obs.get("endTime"))
    if start_ns is None:
        start_ns = end_ns  # zero-duration span beats a ~56-year epoch latency
    if end_ns is None:
        end_ns = start_ns
    if start_ns is None or end_ns is None:
        log.warning(
            "Langfuse: skipping observation %s in trace %s: no parseable timestamps",
            redact(span_id),
            redact(str(trace_id)),
        )
        return None

    attributes: dict[str, Any] = {"openinference.span.kind": kind}
    model = obs.get("model")
    if isinstance(model, str):
        attributes["llm.model_name"] = model
    usage = obs.get("usageDetails") or obs.get("usage")
    if isinstance(usage, dict):
        total = usage.get("total") or usage.get("totalTokens")
        if isinstance(total, (int, float)):
            attributes["llm.token_count.total"] = int(total)
    attach_payload(
        attributes, kind=kind, name=name, inputs=obs.get("input"), outputs=obs.get("output")
    )

    # Langfuse has no explicit success signal, so absent/non-error levels
    # normalize to UNSET (parity with the Phoenix adapter), never OK.
    status_code = "UNSET"
    status_message = None
    level = obs.get("level")
    if isinstance(level, str) and level.upper() in ("ERROR", "FATAL"):
        status_code = "ERROR"
        message = obs.get("statusMessage")
        if isinstance(message, str):
            status_message = message
    status = Status(code=cast(Any, status_code), message=status_message)

    return Span(
        span_id=span_id,
        trace_id=trace_id,
        parent_span_id=parent,
        name=name,
        start_time_unix_nano=start_ns,
        end_time_unix_nano=end_ns,
        attributes=attributes,
        status=status,
    )
