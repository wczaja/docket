# Contributing to docket

Thanks for considering a contribution! This page covers setup, the
quality gates CI enforces, the project rules that surprise newcomers,
and the two highest-leverage contribution paths (rubrics and adapters).

## Ground rules (read first)

These come from the project's design (`docs/design.md`) and are enforced
in review:

1. **Scope is bounded.** docket sits *above* observability
   platforms. PRs that turn it into a trace store, an eval framework, a
   web UI, or anything with a local database (SQLite included) will be
   declined regardless of quality. State lives in the user's backend and
   tracker.
2. **OpenInference is the canonical schema.** Backend adapters normalize
   *to* it; backend-specific shapes never leak past the adapter.
3. **No new dependencies without discussion.** `pyproject.toml` is
   curated. Open an issue before adding anything.
4. **Typed errors only.** Raise the most specific subclass from
   `docket.errors`; never bare `Exception`.
5. **Async I/O throughout.** `async def` + `httpx.AsyncClient` for all
   network and disk I/O. Prefer `httpx` over `requests`.
6. **Pydantic v2 for serialized data**; dataclasses only for internal
   value types.
7. **Redact before logging.** Call
   `docket.observability.redact()` on any string that may contain
   user data before it reaches a log line or an LLM judge.
8. **Failure modes live in YAML rubrics**, never hardcoded in Python.
9. **Synthetic data only.** Every rubric, fixture, trace, prompt, and
   example you check in must be invented. Do not paste content derived
   from any real production system. When in
   doubt, leave it out and ask in the PR.

## Development setup

Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/wczaja/docket
cd docket
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pre-commit install
```

## Quality gates

CI runs these on every PR across Python 3.11/3.12/3.13; run them locally
before pushing:

```bash
ruff check .                  # lint
ruff format --check .         # formatting
mypy --strict docket    # types
pytest                        # unit tests; coverage gate is 90%
```

If you touch the Phoenix adapter, also run the contract tests against a real
Phoenix (no API key needed): see `docs/local-phoenix.md`.

Integration tests against a live Phoenix (and tracker sandboxes) are
opt-in: `pytest --run-integration -m integration` — see
`docs/e2e-testing.md`. PRs touching rubric files also trigger the
`eval-rubrics` workflow, which validates every builtin, example, and
registry rubric.

## Contributing a rubric

The highest-leverage contribution. Three homes, by intent:

- **`rubrics/registry/<use-case>/v1/rubric.yaml`** — turnkey
  taxonomies for a common agent shape (support, RAG, SQL, coding,
  multi-agent, voice live there today). This is where new use-case
  rubrics go.
- `rubrics/examples/` — worked examples the docs walk through.
- `docket/rubric/builtin/<name>/v1/rubric.yaml` — packaged baselines;
  additions here need a design discussion first (they ship in the
  wheel and get a `docket.dev/builtin/...` URI).

The registry bar (enforced by `tests/unit/test_example_rubrics.py` on
every PR):

1. A real, nameable use case — six mediocre rubrics are worse than
   three excellent ones, so depth beats breadth.
2. Start from an existing registry rubric and the DSL reference in
   `docs/rubric-spec.md`. Directory layout:
   `rubrics/registry/<use-case>/v1/rubric.yaml` + a `README.md`
   covering what it catches, trace assumptions, tuning knobs, and a
   suggested auto-post ratchet path.
3. **Every `llm_judge` mode ships at least one positive and one
   negative `examples:` entry** — they are the judge prompt's
   regression suite (`docket self-test`).
4. Synthetic data only: invented products, prices, names, traces.
5. `docket validate` must exit 0; run `docket self-test` with a real
   judge model if you can. Semver applies: bump `metadata.version`
   (major on meaning changes) — annotations and tracker labels carry
   `rubric:<name>@<version>`, so versioning is what keeps re-runs
   idempotent across your edits.

## Contributing an adapter

Trace backends and trackers follow a two-layer pattern (design §5.3):

1. A pure-Python async adapter class under
   `docket/adapters/{trace,tracker}/` — owns HTTP calls,
   normalization to OpenInference, retries, error mapping. No MCP
   dependency; unit-testable in-process with a mocked `httpx` transport.
2. A thin MCP server entry point under `docket/mcp_servers/` that
   exposes the class's methods as MCP tools, plus a console script in
   `pyproject.toml`.

Study `docket/adapters/trace/phoenix.py` and its tests as the
reference implementation, and read `docs/adapters.md` for the full tool
contract. New adapters need: unit tests with mocked transports at parity
with the existing ones, retry-with-backoff on 429s, listing pagination
with the loud-truncation contract (`TraceListing.truncated`), and a
`docs/local-<name>.md` setup guide.

## Pull request flow

- Open an issue first for anything beyond a small fix, especially new
  dependencies, new adapters, or DSL changes.
- Keep PRs focused; separate refactors from behavior changes.
- All commits must pass the gates above; pre-commit enforces them.
- By contributing you agree your work is licensed under Apache-2.0 (the
  project license). No CLA.

## Reporting bugs / security issues

Bugs: use the issue templates. Security vulnerabilities: **do not open a
public issue** — see [SECURITY.md](SECURITY.md).
