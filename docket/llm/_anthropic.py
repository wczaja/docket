"""Anthropic provider: structured output via tool use.

The provider declares a single synthetic `submit` tool whose `input_schema` is
the rubric's `output_schema`. The model's `input` payload on the resulting
`tool_use` block IS the structured output.

Models that allow it are forced to call the tool. Newer ones reject a forced
`tool_choice` with a 400; the provider notices, asks for the call in the prompt
instead, and remembers that for the rest of the run. `strict` tools aren't an
option because they reject schema keywords that rubrics use, such as `minimum`.

The SDK client is constructed lazily on first request so an `AnthropicProvider`
can be inspected and registered without requiring credentials.
"""

import logging
import os
from typing import Any, cast

import anthropic
from anthropic.types import ToolParam, ToolUseBlock

from docket.errors import CredentialError, DetectionError
from docket.llm.base import ModelProvider
from docket.observability.redact import redact

log = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
_SUBMIT_TOOL_NAME = "submit"
_DEFAULT_MAX_RETRIES = 6
# Models that reject a forced tool also think before they answer, and thinking
# counts towards `max_tokens`. Only tokens actually produced are billed.
_UNFORCED_MIN_MAX_TOKENS = 16_000
_CALL_TOOL_INSTRUCTION = (
    f"Give your answer by calling the `{_SUBMIT_TOOL_NAME}` tool exactly once. "
    "Don't answer in plain text."
)
_UNUSABLE_STOP_REASONS = {
    "max_tokens": "ran out of output tokens before finishing its answer",
    "model_context_window_exceeded": "ran out of context window",
    "refusal": "declined the request",
}


class AnthropicProvider(ModelProvider):
    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        *,
        api_key: str | None = None,
        max_tokens: int = 4096,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self.model = model
        self._max_tokens = max_tokens
        self._api_key = api_key
        self._max_retries = max_retries
        self._client = client
        self._can_force_tool = True

    def preflight(self) -> None:
        if self._client is not None or self._api_key is not None:
            return
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise CredentialError(
                "Anthropic provider has no API key. Set ANTHROPIC_API_KEY in "
                "your environment (or pass an explicit api_key when "
                "constructing the provider)."
            )

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=self._api_key,
                max_retries=self._max_retries,
            )
        return self._client

    async def _create(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> anthropic.types.Message:
        client = self._get_client()
        tool: ToolParam = {
            "name": _SUBMIT_TOOL_NAME,
            "description": "Submit structured output matching the schema.",
            "input_schema": schema,
        }
        if self._can_force_tool:
            try:
                return await client.messages.create(
                    model=self.model,
                    max_tokens=self._max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    tools=[tool],
                    tool_choice={"type": "tool", "name": _SUBMIT_TOOL_NAME},
                )
            except anthropic.BadRequestError as e:
                if "tool_choice" not in str(e):
                    raise
                log.info("model %s can't be forced to call a tool; asking instead", self.model)
                self._can_force_tool = False
        return await client.messages.create(
            model=self.model,
            max_tokens=max(self._max_tokens, _UNFORCED_MIN_MAX_TOKENS),
            system=system,
            messages=[{"role": "user", "content": f"{user}\n\n{_CALL_TOOL_INSTRUCTION}"}],
            tools=[tool],
            tool_choice={"type": "auto"},
        )

    async def structured_complete(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            response = await self._create(system, user, schema)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise CredentialError(
                f"Anthropic rejected the API key for model {self.model!r} "
                f"(status={e.status_code}): {redact(str(e))}"
            ) from e
        except anthropic.APIStatusError as e:
            # The SDK has already done its internal retries (max_retries above)
            # and is honoring Retry-After. Surface what's left as a
            # DetectionError so the classifier's own retry loop can take
            # another swing at it.
            raise DetectionError(f"Anthropic API error (status={e.status_code}): {e}") from e
        except anthropic.APIConnectionError as e:
            raise DetectionError(f"Anthropic connection error: {e}") from e
        problem = _UNUSABLE_STOP_REASONS.get(str(response.stop_reason))
        if problem is not None:
            raise DetectionError(f"Anthropic model {self.model!r} {problem}")
        for block in response.content:
            if isinstance(block, ToolUseBlock) and block.name == _SUBMIT_TOOL_NAME:
                if not isinstance(block.input, dict):
                    raise DetectionError(
                        f"Anthropic model {self.model!r} returned non-object tool input: "
                        f"{type(block.input).__name__}"
                    )
                return cast(dict[str, Any], block.input)
        raise DetectionError(
            f"Anthropic model {self.model!r} did not emit a `{_SUBMIT_TOOL_NAME}` tool_use block"
        )
