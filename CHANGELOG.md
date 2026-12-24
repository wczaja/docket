# Changelog

All notable changes to this project are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **The Phoenix backend works against real Phoenix servers.** It used
  GraphQL fields that Phoenix doesn't have, so every read failed. It now
  uses Phoenix's documented REST API and **needs Phoenix 13.15 or newer**;
  older servers get an error that says so.
- **`docket demo --to-phoenix`** sends OTLP protobuf. It sent OTLP JSON,
  which Phoenix rejects with HTTP 415, so nothing was ingested.
- `docker-compose.yml` and the nightly integration workflow no longer use
  a Phoenix healthcheck that could never pass (the image has no `wget`).
- **Redaction covers secrets, not only PII.** Card numbers, API keys,
  tokens, private keys, and password values used to pass through, so a
  rubric that detects leaks copied the leak into the drafted issue. They
  are now redacted from judge and drafter prompts, embeddings input,
  annotations, drafted issues, queue files, and eval cases.
- Redaction takes linear time. 200 KB of base64 used to block for 6.6s.
- **Issue and trace IDs can't redirect a request.** The GitHub, Jira,
  Langfuse, and LangSmith adapters put IDs into URLs unescaped, so an MCP
  client could pass `../../../other-org/repo/issues/1` as an `issue_id`
  and have docket edit another repository with your token.
- A redirect from a backend or tracker is an error. A draft for a renamed
  GitHub repository used to be reported as posted when no issue existed.
- **A judge that never works fails the run.** A wrong model name, spent
  quota, or outage gave a clean-looking report and exit code 0. The run
  now stops with the first error. A rejected API key stops it at once,
  and a mode that failed on every trace gets a warning in the report.
- **Claude models that reject a forced tool choice work as judges**
  (Opus and Sonnet 5.5 and later, Fable 5.1 and later). They returned
  HTTP 400 on every call.
- A missing key for a per-mode `model:` is reported before traces are
  fetched, not after.
- **Judge prompts no longer repeat the conversation.** Agents resend their
  history with every LLM call, and so did the transcript: a 20-call trace
  sent 10.8 times its text. Spans are also put in time order first.
- A trace with no readable text is reported as an error instead of being
  sent to the judge empty. Multi-part messages and span-level input and
  output are now read.
- Trace text is fenced in judge and drafter prompts and marked as
  untrusted data, and HTML comments are removed from drafted issues.
- **`--checkpoint` no longer loses issues.** Traces were marked as done
  before clustering and drafting, so if either failed, the resumed run
  found nothing to do. They are now marked last.
- A drafting failure no longer discards the run. The model gets three
  tries per cluster, then the issue is written from a template.
- **`docket serve` survives any failed tick.** An embeddings outage used
  to kill it. A window over the trace or cost budget used to be retried
  with the time since added, so it could never succeed; it is now split,
  and later ticks catch up.
- `docket serve --backend demo` works, as documented.
- **Langfuse Cloud and Langfuse 4 work.** They removed the endpoints that
  docket used to read traces and scores, so every run failed. docket now
  checks the server's version and uses the matching API; self-hosted
  Langfuse 2 and 3 still work.
- **LangSmith returns every trace, once.** Paging used a parameter that
  LangSmith ignores: 350 traces were listed as 100, and a trace of 121
  runs became 6,001 spans.
- **LangSmith and Langfuse traces reach the judge complete.** Messages
  recorded by LangChain, OpenAI and Anthropic response bodies, tool calls,
  and content blocks were dropped without a warning; a trace from
  LangChain's own tracer arrived empty. An unknown shape is now passed on
  as JSON. Trace-level input and output in Langfuse 2 and 3 are read too.
- `--checkpoint` finds finished traces on LangSmith and Langfuse. It only
  looked for markers inside the trace window, but they are written later.
- Annotations on LangSmith send the project ID, which it now requires.
- A LangSmith or Langfuse window with over 5,000 traces is an error (or is
  split by `docket serve`), not a short list.
- **`--agent` works.** Its tools asked the model for an internal ID that the
  model can't know, so every tool call failed. Agent mode also obeys
  `max_traces_per_run` and `max_estimated_cost_usd` now, and fails when the
  judge never works or no trace can be read.
- **`--review` keeps the whole issue.** Saving a draft, even without an
  edit, dropped everything after the first `##` heading in its body.
- **`docket queue clear` deletes only docket's drafts.** It deleted every
  `.json` file in `--queue-dir`, with the `.md` file of the same name.
- **`--instrument-to` works on a fresh install.** It crashed with a `wrapt`
  error, would not have traced OpenAI calls, and sent gRPC to the
  documented `http://localhost:6006`. Its banner no longer precedes the
  report on stdout, and spans are sent in the background.
- **A misspelled key in `docket.yaml` is an error.** It was ignored, so
  `max_estimated_cost: 5` ran with no cost cap. The message suggests the
  right name. Validation errors no longer print the values, which can be
  secrets.
- `docket.example.yaml` works as shipped.
- **Cost estimates use current prices** and cover 36 models instead of 5.
  Opus 4.7 was priced at three times its rate, and a per-mode `model:` at
  the default model's rate.

### Changed

- Minimum versions are now `anthropic` 0.84, `openai` 1.69, and
  `opentelemetry-proto` 1.28, which `--instrument-to` needs.
- **LangSmith uses its v2 API**, because the v1 endpoints shut down in
  February 2027. Self-hosted LangSmith needs 0.16 or later. docket reads
  one project, `default` unless `--langsmith-project` is set; it used to
  read all of them.

### Added

- `docket serve` saves its position in the queue directory and carries on
  from there after a restart. `--no-resume` turns this off.
- `--phoenix-project` / `PHOENIX_PROJECT_NAME` on `run`, `serve`, and the
  Phoenix MCP server. docket reads one Phoenix project, `default` unless
  set, and warns when that one is empty but others exist.
- Contract tests (`tests/contract/`) that run the Phoenix adapter and the
  demo against real Phoenix servers in CI.

## [1.1.0] - 2026-07-04

### Added

- **`docket demo`** — the full pipeline (classify → cluster → draft →
  report) over 60 bundled synthetic traces with an in-memory backend:
  no API keys, no Docker, no instrumented app. LLM-judge modes run
  under a clearly-labeled deterministic scripted judge (`--live` swaps
  in a real provider with one key); deterministic detectors run for
  real either way. `--rubric` points it at your own taxonomy;
  `--to-phoenix URL` ingests the demo traces into a real Phoenix via
  OTLP instead. The fixture is also available to `run`/`serve` as
  `--backend demo`. A scheduled `demo` workflow runs it in public CI
  with the report rendered in the job summary.
- **Single-API-key clustering paths**: `--clustering mode-only` (one
  cluster per firing mode; no embedding provider at all) and a
  `local:` embedding provider (fastembed/ONNX, no key) behind the new
  `local-embeddings` extra. `--embedding` and `--clustering` are
  available on both `run` and `serve` (serve previously had no
  embedding override), and the missing-OPENAI_API_KEY error now names
  all three ways out.
- **`docket init`** — interactive `docket.yaml` scaffolder (backend,
  tracker, rubric, auto-post threshold; secrets written as `${ENV_VAR}`
  references; refuses to overwrite without `--force`).
- **Rubric registry** (`rubrics/registry/`): six turnkey, self-testing
  taxonomies — support-agent, rag-knowledge-assistant,
  sql-analytics-agent, coding-agent, multi-agent-supervisor,
  voice-ivr-agent — each with a README (trace assumptions, tuning
  knobs, auto-post ratchet path). CI enforces the registry quality
  gate: every `llm_judge` mode ships a positive and a negative
  example, and the eval-rubrics workflow validates + self-tests
  registry rubrics alongside builtins.
- **Docs**: `docs/comparison.md` (dated, capability-level comparison
  with LangSmith Insights/Engine, Galileo/Cisco Signals, Latitude,
  Phoenix, Traceloop, Braintrust, and the eval-framework category);
  `docs/calibration/` (evidence tiers, the staged MAST/MAD live-run
  procedure with a publishing checklist, and a field guide for
  measuring per-mode false-positive rates on your own traffic); README
  reworked around an animated demo recording
  (`scripts/render_demo_svg.py` regenerates it from a real run) and a
  credential-ladder quickstart.

- **Builtin rubric `mast/v1`**: seven multi-agent coordination failure
  modes adapted from the MAST taxonomy (Cemri et al., "Why Do Multi-Agent
  LLM Systems Fail?", arXiv:2503.13657) — step repetition,
  conversation-history loss, termination unawareness, conversation reset,
  missing clarification, ignored agent input, and action-reasoning
  mismatch. Definitions are re-expressed in docket's own words and credited
  to the MAST authors; the subset is limited to modes detectable from a
  trace without ground-truth task outcomes. Compose it via `imports:`
  alongside the other builtins.
- **MAST judge tuning harness** (`scripts/tune_mast_judges.py`): scores the
  `mast/v1` `llm_judge` detectors against the MAD human-labelled dataset
  (Cemri et al., arXiv:2503.13657) and reports per-mode precision/recall/F1
  plus disagreements, for iterating on the judge prompts. Maintainer tool;
  ships no MAD data by default — the dataset (CC-BY-4.0) is fetched/provided
  by the user, with attribution. Documented in `docs/tuning-mast-judges.md`.

### Fixed

- The deterministic pipeline now actually writes `report.md` next to
  the queued drafts, as the quickstart and `agent/report.py` docstring
  always claimed (previously the report was only printed to stdout;
  only the deep-agent mode persisted it, in its virtual filesystem).

## [1.0.0] - 2026-06-12

First stable release. Everything in design `docs/design.md` Phases 0-10,
plus the budget-guardrail work originally scheduled for Phase 11.

### Added

- **Rubric DSL** (`apiVersion: docket.dev/v1`): YAML failure-mode
  taxonomy with JSON Schema validation, semver'd versioning, and
  composable imports (`file://`, packaged builtins). Reference:
  `docs/rubric-spec.md`.
- **Five detection types**: `llm_judge` (structured output enforced via
  provider-native mechanisms), `regex`, `tool_call`, `metric_threshold`,
  `composite`.
- **Four builtin rubrics**: `agents/v1`, `rag/v1`, `routing/v1`,
  `multi-agent/v1`, all synthetic, plus the published example
  `rubrics/examples/sample-support-agent.yaml`.
- **Three trace-backend adapters** — Phoenix, Langfuse, LangSmith — each
  normalizing to OpenInference, with cursor pagination, loud listing
  truncation, and retry-with-backoff. Each ships as an importable
  adapter class and a standalone MCP server binary.
- **Three tracker adapters** — Jira (Cloud + Data Center), Linear,
  GitHub Issues — with label + HTML-comment provenance dedup, also
  exposed as MCP servers.
- **Deterministic triage pipeline** (`docket run`): list →
  classify → annotate (opt-in) → cluster (embeddings + HDBSCAN) → draft
  → report, with deterministic `run_id` and idempotent re-runs.
- **Deep Agents harness mode** (`--agent`): the same six stages exposed
  as tools to a planning LLM, for exploratory runs.
- **Daemon mode** (`docket serve`): runs the pipeline on a fixed
  cadence with exactly-tiling windows; failed ticks retry their window
  instead of dropping it.
- **Budget guardrails**: `max_traces_per_run` hard cap,
  `max_estimated_cost_usd` dollar ceiling, `--dry-run` CI preflight
  gate, `--sample` with uniform / errors-only / stratified strategies,
  `--checkpoint` resumability via backend annotations.
- **Human-in-the-loop**: drafts queue locally by default; `--review`
  walks them through `$EDITOR`; `--auto-post-threshold` is explicit
  opt-in.
- **CLI**: `run`, `serve`, `validate`, `self-test`; six
  `docket-adapter-*` MCP server entry points.
- **Self-instrumentation**: the triage agent emits its own OpenInference
  traces via `--instrument-to`.
- **PII redaction** applied before logs and LLM-judge input.
- Documentation set: quickstart, concepts, rubric DSL reference, adapter
  guide, per-backend/tracker setup guides, benchmarks, security policy.

[1.1.0]: https://github.com/wczaja/docket/releases/tag/v1.1.0
[1.0.0]: https://github.com/wczaja/docket/releases/tag/v1.0.0
