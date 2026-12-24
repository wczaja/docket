"""Trace and verdict types.

Phase 3 ships the canonical OpenInferenceTrace + Span here. `TraceLike` (Phase 2)
stays as the lightweight view detectors operate on; `OpenInferenceTrace.to_trace_like()`
bridges the two.

Attribute namespaces modeled:
    llm.*         (input/output messages, token counts, model name)
    tool.*        (name, parameters, description, output)
    retrieval.*   (documents with id/content/metadata/score)
    embedding.*   (embeddings with text/vector)

Span attribute access goes through typed @property views that parse the
indexed-key encoding used by OpenInference (e.g. `llm.input_messages.0.message.role`).
"""

from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

SpanKind = Literal[
    "AGENT",
    "CHAIN",
    "LLM",
    "RETRIEVER",
    "EMBEDDING",
    "TOOL",
    "RERANKER",
    "EVALUATOR",
    "UNKNOWN",
]

_OPENINFERENCE_KINDS: frozenset[str] = frozenset(
    {
        "AGENT",
        "CHAIN",
        "LLM",
        "RETRIEVER",
        "EMBEDDING",
        "TOOL",
        "RERANKER",
        "EVALUATOR",
        "UNKNOWN",
    }
)


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: str
    content: str | None = None


class Document(BaseModel):
    id: str | None = None
    content: str | None = None
    metadata: dict[str, Any] | None = None
    score: float | None = None


class Embedding(BaseModel):
    text: str | None = None
    vector: list[float] | None = None


class Status(BaseModel):
    code: Literal["OK", "ERROR", "UNSET"] = "UNSET"
    message: str | None = None


class Event(BaseModel):
    name: str
    time_unix_nano: int
    attributes: dict[str, Any] = Field(default_factory=dict)


class Span(BaseModel):
    span_id: str
    trace_id: str
    parent_span_id: str | None = None
    name: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[Event] = Field(default_factory=list)
    status: Status = Field(default_factory=Status)

    @property
    def kind(self) -> SpanKind:
        v = self.attributes.get("openinference.span.kind")
        if isinstance(v, str) and v in _OPENINFERENCE_KINDS:
            return cast(SpanKind, v)
        return "UNKNOWN"

    @property
    def llm_model_name(self) -> str | None:
        v = self.attributes.get("llm.model_name")
        return v if isinstance(v, str) else None

    @property
    def llm_input_messages(self) -> list[Message]:
        return [
            Message(
                role=str(m.get("message.role", "")),
                content=_message_content(m),
            )
            for m in _parse_indexed_attrs(self.attributes, "llm.input_messages")
        ]

    @property
    def llm_output_messages(self) -> list[Message]:
        return [
            Message(
                role=str(m.get("message.role", "")),
                content=_message_content(m),
            )
            for m in _parse_indexed_attrs(self.attributes, "llm.output_messages")
        ]

    @property
    def llm_token_count_total(self) -> int | None:
        v = self.attributes.get("llm.token_count.total")
        return int(v) if isinstance(v, (int, float)) else None

    @property
    def tool_name(self) -> str | None:
        v = self.attributes.get("tool.name")
        return v if isinstance(v, str) else None

    @property
    def tool_parameters(self) -> dict[str, Any] | None:
        v = self.attributes.get("tool.parameters")
        if isinstance(v, dict):
            return cast(dict[str, Any], v)
        if isinstance(v, str):
            import json

            try:
                parsed = json.loads(v)
            except json.JSONDecodeError:
                return None
            return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else None
        return None

    @property
    def tool_output(self) -> str | None:
        v = self.attributes.get("output.value")
        return v if isinstance(v, str) else None

    @property
    def retrieval_documents(self) -> list[Document]:
        return [
            Document(
                id=_as_optional_str(d.get("document.id")),
                content=_as_optional_str(d.get("document.content")),
                metadata=d.get("document.metadata")
                if isinstance(d.get("document.metadata"), dict)
                else None,
                score=float(d["document.score"])
                if isinstance(d.get("document.score"), (int, float))
                else None,
            )
            for d in _parse_indexed_attrs(self.attributes, "retrieval.documents")
        ]

    @property
    def embeddings(self) -> list[Embedding]:
        return [
            Embedding(
                text=_as_optional_str(e.get("embedding.text")),
                vector=cast(list[float], e["embedding.vector"])
                if isinstance(e.get("embedding.vector"), list)
                else None,
            )
            for e in _parse_indexed_attrs(self.attributes, "embedding.embeddings")
        ]


class OpenInferenceTrace(BaseModel):
    trace_id: str
    spans: list[Span] = Field(default_factory=list)

    def get_llm_spans(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "LLM"]

    def get_tool_call_spans(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "TOOL"]

    def get_retriever_spans(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "RETRIEVER"]

    def get_embedding_spans(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "EMBEDDING"]

    def get_final_response(self) -> str | None:
        """Last assistant-shaped message from the chronologically-last LLM span."""
        llm_spans = self.get_llm_spans()
        if not llm_spans:
            return None
        last = max(llm_spans, key=lambda s: s.end_time_unix_nano)
        outputs = last.llm_output_messages
        if not outputs:
            return None
        return outputs[-1].content

    def to_trace_like(self) -> "TraceLike":
        """Project this trace into the lightweight `TraceLike` view detectors consume.

        Composes `full_text` by walking spans in start-time order and emitting
        one line per LLM message / tool i/o / retrieved document. An agent resends
        its whole history with every LLM call, so only the messages a call adds
        are emitted. Tool calls and metrics are extracted from their respective
        span kinds.

        PII redaction is intentionally NOT applied here. Redaction sits at the
        `LLMJudgeDetector` boundary so detectors that don't exfiltrate (regex,
        tool_call, metric_threshold) still see the full trace.
        """
        parts: list[str] = []
        # Backends return spans in any order, and a judge reads this as a story.
        spans = sorted(self.spans, key=lambda s: s.start_time_unix_nano)
        history = _LLMHistory()
        for span in spans:
            if span.kind == "LLM":
                inputs, outputs = span.llm_input_messages, span.llm_output_messages
                messages = [*history.added_messages(inputs, outputs), *outputs]
                if any(m.content for m in [*inputs, *outputs]):
                    parts.extend(f"[{m.role}] {m.content}" for m in messages if m.content)
                else:
                    parts.extend(_input_output_lines(span))
            elif span.kind == "TOOL":
                name = span.tool_name or span.name
                # `tool.parameters` is only a dict for tools with named arguments.
                tool_input = span.tool_parameters
                if tool_input is None:
                    tool_input = span.attributes.get("tool.parameters") or span.attributes.get(
                        "input.value"
                    )
                if tool_input is not None:
                    parts.append(f"[tool:{name}] input: {tool_input}")
                if span.tool_output:
                    parts.append(f"[tool:{name}] output: {span.tool_output}")
            elif span.kind == "RETRIEVER":
                documents = [d for d in span.retrieval_documents if d.content]
                for doc in documents:
                    parts.append(f"[retrieved:{doc.id or '?'}] {doc.content}")
                if not documents:
                    parts.extend(_input_output_lines(span))
        if not parts:
            # Nothing decoded into messages: the outermost spans usually still
            # carry the request and the answer.
            ids = {s.span_id for s in spans}
            for span in spans:
                if span.parent_span_id not in ids:
                    parts.extend(_input_output_lines(span))
        full_text = "\n".join(parts)

        tool_calls = [
            ToolCall(name=s.tool_name or s.name, arguments=s.tool_parameters or {})
            for s in spans
            if s.kind == "TOOL"
        ]

        total_tokens = sum((s.llm_token_count_total or 0) for s in self.spans if s.kind == "LLM")
        error_count = sum(1 for s in self.spans if s.status.code == "ERROR")
        if self.spans:
            start = min(s.start_time_unix_nano for s in self.spans)
            end = max(s.end_time_unix_nano for s in self.spans)
            latency_ms = (end - start) / 1_000_000
        else:
            latency_ms = 0.0
        metrics: dict[str, float] = {
            "span_count": float(len(self.spans)),
            "total_tokens": float(total_tokens),
            "error_count": float(error_count),
            "latency_ms": latency_ms,
        }

        return TraceLike(
            full_text=full_text,
            final_response=self.get_final_response() or "",
            tool_calls=tool_calls,
            metrics=metrics,
            trace_id=self.trace_id,
        )


class TraceLike(BaseModel):
    """Lightweight view detectors operate on. Built from a real trace via
    `OpenInferenceTrace.to_trace_like()` or constructed inline in tests."""

    full_text: str
    final_response: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    context: str | None = None
    trace_id: str | None = None


class Verdict(BaseModel):
    positive: bool
    extra: dict[str, Any] = Field(default_factory=dict)


class _LLMHistory:
    """Finds what each LLM call adds to the conversation of an earlier one.

    Only a call that starts with the *entire* input of an earlier call counts as
    a continuation. A call with trimmed, reset or different history keeps all of
    its input, so modes such as "lost the conversation" can still see that.
    """

    def __init__(self) -> None:
        self._outputs_by_input: dict[int, list[Message]] = {}

    def added_messages(self, inputs: list[Message], outputs: list[Message]) -> list[Message]:
        prefix_keys = [0]
        for message in inputs:
            prefix_keys.append(hash((prefix_keys[-1], message.role, message.content)))
        added = inputs
        for length in range(len(inputs), 0, -1):
            earlier_outputs = self._outputs_by_input.get(prefix_keys[length])
            if earlier_outputs is None:
                continue
            added = inputs[length:]
            if added[: len(earlier_outputs)] == earlier_outputs:
                added = added[len(earlier_outputs) :]
            break
        if inputs:
            self._outputs_by_input[prefix_keys[-1]] = outputs
        return added


def _input_output_lines(span: Span) -> list[str]:
    values = [(label, span.attributes.get(f"{label}.value")) for label in ("input", "output")]
    return [f"[{label}] {v}" for label, v in values if isinstance(v, str) and v.strip()]


def _message_content(raw: dict[str, Any]) -> str | None:
    """`message.content`, or the text parts of a multi-part message."""
    content = raw.get("message.content")
    if isinstance(content, str):
        return content
    texts = [
        part.get("message_content.text") for part in _parse_indexed_attrs(raw, "message.contents")
    ]
    return "\n".join(t for t in texts if isinstance(t, str)) or None


def _as_optional_str(v: Any) -> str | None:
    return v if isinstance(v, str) else None


def _parse_indexed_attrs(attrs: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """Group `prefix.{n}.rest` attribute keys into a list of per-index dicts.

    Example::

        {"llm.input_messages.0.message.role": "user",
         "llm.input_messages.0.message.content": "hi",
         "llm.input_messages.1.message.role": "assistant"}

    parsed with prefix="llm.input_messages" returns::

        [{"message.role": "user", "message.content": "hi"},
         {"message.role": "assistant"}]
    """
    by_index: dict[int, dict[str, Any]] = {}
    full_prefix = prefix + "."
    for key, val in attrs.items():
        if not key.startswith(full_prefix):
            continue
        rest = key[len(full_prefix) :]
        idx_str, _, sub_key = rest.partition(".")
        if not idx_str.isdigit() or not sub_key:
            continue
        by_index.setdefault(int(idx_str), {})[sub_key] = val
    return [by_index[i] for i in sorted(by_index)]
