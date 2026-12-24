"""Turns the payloads that tracing SDKs record into text a detector can read.

LangSmith and Langfuse store whatever the instrumented code passed around: chat
messages, content blocks, serialized LangChain objects, whole API responses, or
any other JSON. The rule here is that text never disappears silently. A shape
that isn't recognised is kept as JSON.
"""

import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any

# (role, text)
DecodedMessage = tuple[str, str]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# LangChain names message types where other SDKs name roles.
_ROLES = {
    "human": "user",
    "humanmessage": "user",
    "ai": "assistant",
    "aimessage": "assistant",
    "model": "assistant",
    "systemmessage": "system",
    "toolmessage": "tool",
    "functionmessage": "function",
}
_LANGCHAIN_TYPES = {"human", "ai", "system", "tool", "function", "chat"}

_SYSTEM_KEYS = ("system", "system_instruction", "systemInstruction", "instructions")
# Where the text of a request or a response sits, most specific first.
_CONTAINER_KEYS = (
    "messages",
    "generations",
    "choices",
    "candidates",
    "contents",
    "message",
    "delta",
    "prompts",
    "prompt",
    "content",
    "parts",
    "input",
    "inputs",
    "output",
    "outputs",
    "text",
    "completion",
    "response",
)
_DOCUMENT_LIST_KEYS = ("documents", "output", "outputs", "results", "matches", "chunks", "data")
_DOCUMENT_TEXT_KEYS = ("page_content", "pageContent", "content", "text", "document", "chunk")

_CALL_BLOCKS = {"tool_use", "server_tool_use", "tool_call", "function_call"}
_RESULT_BLOCKS = {"tool_result", "function_call_output"}
# A model's private reasoning is not part of the conversation.
_REASONING_BLOCKS = {"thinking", "redacted_thinking", "reasoning"}


def attach_payload(
    attributes: dict[str, Any], *, kind: str, name: str, inputs: Any, outputs: Any
) -> None:
    """Store a span's input and output as OpenInference attributes."""
    if kind == "LLM":
        _attach_messages(attributes, "llm.input_messages", decode_messages(inputs, "user"))
        _attach_messages(attributes, "llm.output_messages", decode_messages(outputs, "assistant"))
        return
    if kind == "TOOL":
        attributes["tool.name"] = name
        if inputs is not None:
            attributes["tool.parameters"] = as_text(inputs)
        if outputs is not None:
            attributes["output.value"] = _tool_output_text(outputs)
        return
    if kind == "RETRIEVER":
        for i, document in enumerate(_decode_documents(outputs)):
            for key, value in document.items():
                attributes[f"retrieval.documents.{i}.document.{key}"] = value
    if inputs is not None:
        attributes["input.value"] = as_text(inputs)
    if outputs is not None:
        attributes["output.value"] = as_text(outputs)


def decode_messages(value: Any, default_role: str) -> list[DecodedMessage]:
    """The chat messages in an LLM call's input or output, whatever its shape."""
    if value is None:
        return []
    if isinstance(value, list):
        return _decode_list(value, default_role)
    if isinstance(value, dict):
        return _decode_dict(_unwrap(value), default_role)
    text = as_text(value)
    return [(default_role, text)] if text.strip() else []


def _decode_list(items: list[Any], default_role: str) -> list[DecodedMessage]:
    if (
        len(items) == 2
        and all(isinstance(item, str) for item in items)
        and _ROLES.get(items[0], items[0]) in {"user", "assistant", "system"}
    ):
        return [(_ROLES.get(items[0], items[0]), items[1])]  # LangChain's ("human", "hi")
    messages: list[DecodedMessage] = []
    blocks: list[Any] = []

    def flush() -> None:
        if text := _content_text(blocks):
            messages.append((default_role, text))
        blocks.clear()

    for item in items:
        if (
            isinstance(item, dict)
            and "type" in item
            and "message" not in item  # LangChain's ChatGeneration has a type too
            and _role(_unwrap(item)) is None
        ):
            blocks.append(item)  # adjacent content blocks are one message
        else:
            flush()
            messages.extend(decode_messages(item, default_role))
    flush()
    return messages


def _decode_dict(value: dict[str, Any], default_role: str) -> list[DecodedMessage]:
    role = _role(value)
    if role is not None:
        text = _message_text(value)
        return [(role, text)] if text else []
    messages: list[DecodedMessage] = []
    if default_role == "user":  # a response only echoes its instructions
        for key in _SYSTEM_KEYS:
            if text := _content_text(value.get(key)):
                messages.append(("system", text))
    for key in _CONTAINER_KEYS:
        if found := decode_messages(value.get(key), default_role):
            return messages + found
    return [(default_role, as_text(value))] if value else []


def _unwrap(value: dict[str, Any]) -> dict[str, Any]:
    """Undo LangChain's two serialization formats."""
    kwargs, data = value.get("kwargs"), value.get("data")
    if "lc" in value and isinstance(kwargs, dict):
        path = value.get("id")
        class_name = str(path[-1]) if isinstance(path, list) and path else ""
        return {"type": class_name.removesuffix("Chunk"), **kwargs}
    if isinstance(data, dict) and value.get("type") in _LANGCHAIN_TYPES:
        return {**data, "type": value["type"]}
    return value


def _role(value: dict[str, Any]) -> str | None:
    """The message's role, or None if this isn't a message."""
    role = value.get("role")
    if isinstance(role, str) and role:
        return _ROLES.get(role.lower(), role)
    kind = value.get("type")
    if not isinstance(kind, str) or "content" not in value:
        return None
    kind = kind.removesuffix("Chunk").lower()
    if kind in _LANGCHAIN_TYPES or kind in _ROLES:
        return _ROLES.get(kind, kind)
    return None


def _message_text(message: dict[str, Any]) -> str:
    content = next((message[k] for k in ("content", "parts", "text") if message.get(k)), None)
    lines = [_content_text(content)]
    if isinstance(refusal := message.get("refusal"), str):
        lines.append(refusal)
    if "[calls " not in lines[0]:  # else the content blocks had them already
        extra = message.get("additional_kwargs")
        calls = message.get("tool_calls") or (
            extra.get("tool_calls") if isinstance(extra, dict) else None
        )
        lines.extend(_call_text(call) for call in calls or [] if isinstance(call, dict))
        if isinstance(call := message.get("function_call"), dict):
            lines.append(_call_text(call))
    return "\n".join(line for line in lines if line)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, dict) and isinstance(parts := content.get("parts"), list):
        content = parts
    if isinstance(content, list):
        return "\n".join(text for block in content if (text := _block_text(block)))
    return _block_text(content)


def _block_text(block: Any) -> str:
    if not isinstance(block, dict):
        return as_text(block)
    text, kind = block.get("text"), block.get("type")
    if isinstance(text, dict):
        text = text.get("value")
    if isinstance(text, str):
        return text
    if isinstance(call := block.get("functionCall") or block.get("function_call"), dict):
        return _call_text(call)
    if isinstance(result := block.get("functionResponse"), dict):
        return as_text(result.get("response"))
    if kind in _CALL_BLOCKS:
        return _call_text(block)
    if kind in _RESULT_BLOCKS:
        return _content_text(block.get("content", block.get("output")))
    if kind in _REASONING_BLOCKS:
        return ""
    if isinstance(refusal := block.get("refusal"), str):
        return refusal
    # An image or a file: say that it was there, but not its base64 data.
    return f"[{kind}]" if isinstance(kind, str) else as_text(block)


def _call_text(call: dict[str, Any]) -> str:
    function = call.get("function")
    if isinstance(function, dict):
        call = function
    arguments = next((call[k] for k in ("arguments", "args", "input") if call.get(k)), "")
    return f"[calls {call.get('name', '?')}({as_text(arguments)})]"


def _tool_output_text(outputs: Any) -> str:
    if isinstance(outputs, dict) and set(outputs) == {"output"}:
        outputs = outputs["output"]  # how LangChain wraps every tool result
    if isinstance(outputs, dict):
        message = _unwrap(outputs)
        if _role(message) is not None:
            return _message_text(message)
    return as_text(outputs)


def _decode_documents(outputs: Any) -> list[dict[str, Any]]:
    if isinstance(outputs, dict):
        listed = (outputs.get(key) for key in _DOCUMENT_LIST_KEYS)
        outputs = next((value for value in listed if isinstance(value, list)), outputs)
    if outputs is None:
        return []
    items = outputs if isinstance(outputs, list) else [outputs]
    return [_decode_document(item) for item in items]


def _decode_document(item: Any) -> dict[str, Any]:
    score = None
    if isinstance(item, list) and len(item) == 2:  # LangChain's (document, score)
        item, score = item
    if not isinstance(item, dict):
        return {"content": as_text(item)}
    item = _unwrap(item)
    texts = (item.get(key) for key in _DOCUMENT_TEXT_KEYS)
    text = next((t for t in texts if isinstance(t, str)), None)
    document: dict[str, Any] = {"content": as_text(item) if text is None else text}
    metadata = item.get("metadata")
    if isinstance(metadata, dict):
        document["metadata"] = metadata
    if item.get("id") is not None:
        document["id"] = str(item["id"])
    score = item.get("score", score)
    if isinstance(score, (int, float)):
        document["score"] = score
    return document


def _attach_messages(
    attributes: dict[str, Any], prefix: str, messages: list[DecodedMessage]
) -> None:
    for i, (role, text) in enumerate(messages):
        attributes[f"{prefix}.{i}.message.role"] = role
        attributes[f"{prefix}.{i}.message.content"] = text


def as_text(value: Any) -> str:
    """Strings as they are, anything else as JSON with readable non-ASCII text."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def parse_json(value: Any) -> Any:
    """Decode a string that holds a JSON object, array or string."""
    if isinstance(value, str) and value[:1] in ("{", "[", '"'):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def iso_to_unix_nano(value: Any) -> int | None:
    """ISO-8601 -> unix nanos. Offset-less timestamps are UTC (never host
    local time); unparseable input returns None for the caller to handle."""
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(re.sub(r"[Zz]$", "+00:00", value))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return (dt - _EPOCH) // timedelta(microseconds=1) * 1000
