"""Drafter subagent: structured-output LLM call that turns a Cluster into an IssueDraft.

Per design §5.2 every draft carries:
  - An HTML-comment provenance block at the end of the body
  - The label set `docket`, `mode:<id>`, `rubric:<rubric-id>@<version>`

Phase 5 writes drafts to a local-file queue at `~/.docket/queued-issues/`
(JSON + Markdown side-by-side). Tracker integration arrives in Phase 8; the
queue is what the design calls "the configured work directory" default for
tracker-write fallback. The drafter doesn't do tracker dedup yet (no
`list_open_issues` MCP call) — that lands with the trackers.
"""

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

from docket.errors import DetectionError
from docket.llm.base import ModelProvider
from docket.llm.untrusted import fence, notice
from docket.models.cluster import Cluster
from docket.models.issue import (
    IssueDraft,
    IssueProvenance,
    make_labels,
)
from docket.observability import redact
from docket.rubric.spec import Mode, Rubric

log = logging.getLogger(__name__)

_MAX_ATTEMPTS = 3

DEFAULT_QUEUE_DIR = Path.home() / ".docket" / "queued-issues"

_EVIDENCE_TAG = "evidence"

_SYSTEM_PROMPT = (
    "You are an experienced site-reliability engineer drafting a tracker issue "
    "for an LLM agent failure-mode cluster. You write clear, actionable issue "
    "titles and bodies. Output strictly the JSON object described by the schema.\n\n"
    + notice(_EVIDENCE_TAG)
)

_HTML_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)

_DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["title", "body"],
    "properties": {
        "title": {
            "type": "string",
            "minLength": 5,
            "maxLength": 120,
            "description": "Concise issue title (<= 120 chars).",
        },
        "body": {
            "type": "string",
            "minLength": 30,
            "description": (
                "Markdown body covering: 1) what's happening, 2) representative "
                "evidence, 3) frequency / blast radius, 4) suggested next step."
            ),
        },
    },
}


async def draft_issues(
    clusters: list[Cluster],
    *,
    rubric: Rubric,
    llm_provider: ModelProvider,
    run_id: str,
    output_dir: Path | None = None,
) -> list[IssueDraft]:
    """Draft one issue per Cluster and write the queue files.

    Returns the in-memory drafts; the JSON + markdown files are written to
    `output_dir` (default: `~/.docket/queued-issues/`).
    """
    queue_dir = output_dir if output_dir is not None else DEFAULT_QUEUE_DIR
    queue_dir.mkdir(parents=True, exist_ok=True)
    modes_by_id = {m.id: m for m in rubric.modes}
    rubric_version = f"{rubric.metadata.name}@{rubric.metadata.version}"
    severity_to_priority = (
        rubric.triage.default_severity_to_tracker if rubric.triage is not None else {}
    )

    drafts: list[IssueDraft] = []
    for cluster in clusters:
        mode = modes_by_id.get(cluster.mode_id)
        if mode is None:
            continue
        draft = await _draft_with_retry(
            cluster=cluster,
            mode=mode,
            llm_provider=llm_provider,
            rubric_version=rubric_version,
            run_id=run_id,
            priority=severity_to_priority.get(cluster.severity),
        )
        # File writes go to a worker thread; the event loop may be running
        # concurrent classifier/embedding calls.
        await asyncio.to_thread(_write_draft, draft, queue_dir)
        drafts.append(draft)
    return drafts


async def _draft_with_retry(
    *,
    cluster: Cluster,
    mode: Mode,
    llm_provider: ModelProvider,
    rubric_version: str,
    run_id: str,
    priority: str | None = None,
) -> IssueDraft:
    """Draft with the model; if it keeps failing, fall back to a template.

    By now the cluster has been paid for and may already be annotated, so one
    refusal or malformed answer must cost neither this issue nor the others.
    """
    error: DetectionError | None = None
    for attempt in range(_MAX_ATTEMPTS):
        if attempt:
            await asyncio.sleep(2.0 ** (attempt - 1))
        try:
            title, body = await _ask_model(cluster, mode, llm_provider)
            break
        except DetectionError as e:
            error = e
    else:
        log.warning(
            "drafting cluster %s failed %d times (%s); using a template instead",
            cluster.cluster_id,
            _MAX_ATTEMPTS,
            redact(str(error)),
        )
        title, body = _template_draft(cluster, mode, reason=str(error))
    return _build_draft(
        title,
        body,
        cluster=cluster,
        rubric_version=rubric_version,
        run_id=run_id,
        priority=priority,
    )


async def _ask_model(cluster: Cluster, mode: Mode, llm_provider: ModelProvider) -> tuple[str, str]:
    result = await llm_provider.structured_complete(
        system=_SYSTEM_PROMPT,
        user=_build_user_prompt(cluster, mode),
        schema=_DRAFT_SCHEMA,
    )
    title = result.get("title")
    body = result.get("body")
    if not isinstance(title, str) or not isinstance(body, str) or not title.strip():
        raise DetectionError(
            f"Drafter LLM did not return title/body strings for cluster {cluster.cluster_id!r}"
        )
    return title, body


def _template_draft(cluster: Cluster, mode: Mode, *, reason: str) -> tuple[str, str]:
    name = mode.name or mode.id
    parts = [f"{cluster.stats.size} similar traces hit the `{mode.id}` failure mode."]
    if mode.description:
        parts.append(mode.description.strip())
    if cluster.representative_excerpt:
        # Indented, so that nothing in the evidence is rendered as markup.
        evidence = cluster.representative_excerpt.strip().replace("\n", "\n    ")
        parts.append(f"**Representative evidence:**\n\n    {evidence}")
    parts.append(
        "_docket wrote this from a template because the drafting model failed: "
        f"{' '.join(reason.split())}_"
    )
    return f"{name}: {cluster.stats.size} similar failures", "\n\n".join(parts)


def _build_draft(
    title: str,
    body: str,
    *,
    cluster: Cluster,
    rubric_version: str,
    run_id: str,
    priority: str | None,
) -> IssueDraft:
    # The evidence was redacted on the way in; do it again on the way out, since
    # the body goes to the queue files and then to a tracker.
    title = redact(title.strip())
    # An HTML comment is invisible to whoever reviews the draft, so one that the
    # evidence talked the model into writing must not survive.
    body = redact(_HTML_COMMENT_RE.sub("", body))
    provenance = IssueProvenance(
        rubric_version=rubric_version,
        mode_id=cluster.mode_id,
        cluster_id=cluster.cluster_id,
        representative_trace_id=cluster.representative_trace_id,
        run_id=run_id,
        member_trace_ids=list(cluster.member_trace_ids),
    )
    full_body = f"{body}\n\n{provenance.to_html_comment()}"
    labels = make_labels(cluster.mode_id, rubric_version)
    return IssueDraft(
        cluster_id=cluster.cluster_id,
        mode_id=cluster.mode_id,
        rubric_version=rubric_version,
        run_id=run_id,
        severity=cluster.severity,
        representative_trace_id=cluster.representative_trace_id,
        member_trace_ids=list(cluster.member_trace_ids),
        title=title,
        body=full_body,
        labels=labels,
        priority=priority,
    )


def _build_user_prompt(cluster: Cluster, mode: Mode) -> str:
    parts: list[str] = []
    parts.append(f"Failure mode: {mode.id}")
    if mode.name:
        parts.append(f"Mode name: {mode.name}")
    if mode.description:
        parts.append(f"Mode description:\n{mode.description.strip()}")
    parts.append(f"Severity: {mode.severity}")
    parts.append(f"Cluster size: {cluster.stats.size}")
    if cluster.stats.mean_confidence is not None:
        parts.append(f"Mean confidence across cluster: {cluster.stats.mean_confidence:.2f}")
    parts.append(f"Representative trace ID: {cluster.representative_trace_id}")
    if cluster.representative_excerpt:
        parts.append(
            "Representative evidence:\n" + fence(_EVIDENCE_TAG, cluster.representative_excerpt)
        )
    parts.append(
        "Write an issue draft. The title should describe the failure mode "
        "concretely (not just the mode name). The body should explain what's "
        "happening, cite the representative evidence, name the frequency, and "
        "suggest a concrete next step. Return JSON {title, body}."
    )
    return "\n\n".join(parts)


def _write_draft(draft: IssueDraft, queue_dir: Path) -> None:
    json_path = queue_dir / f"{draft.cluster_id}.json"
    md_path = queue_dir / f"{draft.cluster_id}.md"
    json_path.write_text(json.dumps(draft.to_json_record(), indent=2, sort_keys=True))
    md_path.write_text(draft.to_markdown())
