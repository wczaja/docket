"""docket.yaml config loading via Pydantic."""

import os
import re
from difflib import get_close_matches
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from docket.errors import ConfigError

AutoPostThreshold = Literal["critical", "high", "medium", "low", "never"]

_ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: object, path: Path) -> object:
    """Recursively expand ``${VAR}`` references in string values.

    Secrets belong in the environment, not in YAML; an unset variable is a
    configuration error, not an empty string.
    """
    if isinstance(value, str):

        def _sub(match: re.Match[str]) -> str:
            name = match.group(1)
            resolved = os.environ.get(name)
            if resolved is None:
                raise ConfigError(
                    f"Config at {path} references ${{{name}}} but {name} is not set "
                    "in the environment"
                )
            return resolved

        return _ENV_REF_RE.sub(_sub, value)
    if isinstance(value, dict):
        return {k: _expand_env(v, path) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v, path) for v in value]
    return value


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["mcp"]
    command: str
    env: dict[str, str] = Field(default_factory=dict)


class Config(BaseModel):
    # A misspelled budget cap must not mean "no cap".
    model_config = ConfigDict(extra="forbid")

    trace_backend: MCPServerConfig
    tracker: MCPServerConfig | None = None
    rubric: str
    max_traces_per_run: int = Field(default=1000, gt=0)
    max_estimated_cost_usd: float | None = Field(default=None, gt=0)
    auto_post_threshold: AutoPostThreshold = "never"
    instrumentation_backend: MCPServerConfig | None = None

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        try:
            text = path.read_text()
        except FileNotFoundError as e:
            raise ConfigError(f"Config file not found: {path}") from e
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise ConfigError(f"Failed to parse YAML at {path}: {e}") from e
        if not isinstance(data, dict):
            raise ConfigError(f"Config at {path} must be a YAML mapping at the top level")
        data = _expand_env(data, path)
        try:
            return cls.model_validate(data)
        except ValidationError as e:
            problems = "".join(f"\n  - {problem}" for problem in _describe(e))
            # `from None`: the original error shows the values, which can be secrets.
            raise ConfigError(f"Config at {path} failed validation:{problems}") from None


def _describe(error: ValidationError) -> list[str]:
    problems = []
    for item in error.errors(include_input=False, include_url=False):
        key = ".".join(str(part) for part in item["loc"])
        if item["type"] == "extra_forbidden":
            model = Config if len(item["loc"]) == 1 else MCPServerConfig
            guess = get_close_matches(str(item["loc"][-1]), model.model_fields, n=1)
            hint = f" Did you mean `{guess[0]}`?" if guess else ""
            problems.append(f"`{key}` is not a docket setting.{hint}")
        else:
            problems.append(f"`{key}`: {item['msg']}")
    return problems
