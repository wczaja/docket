import re
from pathlib import Path

import pytest

from docket.config import Config
from docket.errors import ConfigError

_REPO = Path(__file__).parents[2]
_MINIMAL = "trace_backend:\n  type: mcp\n  command: docket-adapter-phoenix\nrubric: x\n"


def test_config_loads_minimal(tmp_path: Path) -> None:
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text(
        "trace_backend:\n"
        "  type: mcp\n"
        "  command: docket-adapter-phoenix\n"
        "  env:\n"
        "    PHOENIX_URL: http://localhost:6006\n"
        "rubric: docket.dev/builtin/agents/v1\n"
    )
    cfg = Config.from_yaml(cfg_path)
    assert cfg.trace_backend.command == "docket-adapter-phoenix"
    assert cfg.trace_backend.env["PHOENIX_URL"] == "http://localhost:6006"
    assert cfg.max_traces_per_run == 1000
    assert cfg.auto_post_threshold == "never"


def test_config_loads_full(tmp_path: Path) -> None:
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text(
        "trace_backend:\n"
        "  type: mcp\n"
        "  command: foo\n"
        "tracker:\n"
        "  type: mcp\n"
        "  command: bar\n"
        "rubric: x\n"
        "max_traces_per_run: 500\n"
        "auto_post_threshold: high\n"
    )
    cfg = Config.from_yaml(cfg_path)
    assert cfg.max_traces_per_run == 500
    assert cfg.auto_post_threshold == "high"
    assert cfg.tracker is not None
    assert cfg.tracker.command == "bar"


def test_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        Config.from_yaml(tmp_path / "missing.yaml")


def test_config_invalid_threshold(tmp_path: Path) -> None:
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text(
        "trace_backend: {type: mcp, command: foo}\nrubric: x\nauto_post_threshold: blocker\n"
    )
    with pytest.raises(ConfigError, match="validation"):
        Config.from_yaml(cfg_path)


def test_config_negative_traces(tmp_path: Path) -> None:
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text(
        "trace_backend: {type: mcp, command: foo}\nrubric: x\nmax_traces_per_run: -1\n"
    )
    with pytest.raises(ConfigError):
        Config.from_yaml(cfg_path)


def test_config_not_a_mapping(tmp_path: Path) -> None:
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text("- one\n- two\n")
    with pytest.raises(ConfigError, match="mapping"):
        Config.from_yaml(cfg_path)


def test_config_expands_env_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AT_TEST_TOKEN", "tok-123")
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text(
        "trace_backend:\n"
        "  type: mcp\n"
        "  command: foo\n"
        "tracker:\n"
        "  type: mcp\n"
        "  command: bar\n"
        "  env:\n"
        "    GITHUB_TOKEN: ${AT_TEST_TOKEN}\n"
        "    GITHUB_OWNER: my-org\n"
        "rubric: x\n"
    )
    cfg = Config.from_yaml(cfg_path)
    assert cfg.tracker is not None
    assert cfg.tracker.env["GITHUB_TOKEN"] == "tok-123"  # noqa: S105 — synthetic test value
    assert cfg.tracker.env["GITHUB_OWNER"] == "my-org"


def test_config_expands_env_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AT_TEST_HOST", "phoenix.internal")
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text(
        "trace_backend:\n"
        "  type: mcp\n"
        "  command: foo\n"
        "  env:\n"
        "    PHOENIX_URL: http://${AT_TEST_HOST}:6006\n"
        "rubric: x\n"
    )
    cfg = Config.from_yaml(cfg_path)
    assert cfg.trace_backend.env["PHOENIX_URL"] == "http://phoenix.internal:6006"


def test_config_unset_env_reference_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AT_TEST_MISSING", raising=False)
    cfg_path = tmp_path / "docket.yaml"
    cfg_path.write_text(
        "trace_backend:\n"
        "  type: mcp\n"
        "  command: foo\n"
        "  env:\n"
        "    TOKEN: ${AT_TEST_MISSING}\n"
        "rubric: x\n"
    )
    with pytest.raises(ConfigError, match="AT_TEST_MISSING"):
        Config.from_yaml(cfg_path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        # This used to load, with no cost cap at all.
        (
            _MINIMAL + "max_estimated_cost: 5\n",
            "`max_estimated_cost` is not a docket setting. Did you mean `max_estimated_cost_usd`?",
        ),
        (
            _MINIMAL.replace("command:", "commnad: x\n  command:"),
            "`trace_backend.commnad` is not a docket setting. Did you mean `command`?",
        ),
        (_MINIMAL + "zzz: 1\n", "`zzz` is not a docket setting.\n"),
        (_MINIMAL.replace("rubric: x\n", ""), "`rubric`: Field required"),
    ],
)
def test_config_rejects_unknown_and_missing_keys(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "docket.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError) as excinfo:
        Config.from_yaml(path)
    assert message in f"{excinfo.value}\n"


def test_config_error_does_not_show_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_TOKEN", "s3cr3t-value")
    path = tmp_path / "docket.yaml"
    path.write_text(_MINIMAL + "github_token: ${MY_TOKEN}\ntracker: ${MY_TOKEN}\n")
    with pytest.raises(ConfigError, match="github_token") as excinfo:
        Config.from_yaml(path)
    assert "s3cr3t" not in str(excinfo.value)


def test_example_config_loads_without_any_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    config = Config.from_yaml(_REPO / "docket.example.yaml")
    assert config.trace_backend.env == {"PHOENIX_URL": "http://localhost:6006"}


def test_commented_settings_in_the_example_config_are_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    text = (_REPO / "docket.example.yaml").read_text()
    path = tmp_path / "docket.yaml"
    path.write_text(re.sub(r"^# (?=(tracker|max_estimated_cost_usd):|  )", "", text, flags=re.M))
    config = Config.from_yaml(path)
    assert config.max_estimated_cost_usd == 25.0
    assert config.tracker is not None
    assert config.tracker.env.keys() == {"GITHUB_TOKEN", "GITHUB_OWNER", "GITHUB_REPO"}


def test_configs_in_the_docs_are_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checked = 0
    for doc in sorted((_REPO / "docs").glob("*.md")):
        for block in re.findall(r"^```yaml\n(.*?)^```", doc.read_text(), flags=re.M | re.S):
            if not re.search(r"^(trace_backend|tracker):", block, flags=re.M):
                continue
            for name in re.findall(r"\$\{(\w+)\}", block):
                monkeypatch.setenv(name, "x")
            for key, line in (
                ("trace_backend", _MINIMAL.partition("rubric")[0]),
                ("rubric", "rubric: x\n"),
            ):
                if not re.search(rf"^{key}:", block, flags=re.M):
                    block += line
            path = tmp_path / "docket.yaml"
            path.write_text(block)
            Config.from_yaml(path)
            checked += 1
    assert checked >= 6
