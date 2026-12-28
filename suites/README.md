# Suites

A suite answers one question about model behavior against one corpus or task
set. It owns everything it needs to answer that question and shares nothing it
does not have to.

Ten suites are implemented today, and there is still no shared framework here:
they answer different enough questions (coding tasks, serving contracts, macro
extraction, persona voice, PR review replay, fleet steering) that forcing a
shared base class or identical CLI flags would cost more than it saves. What
they DO share is a convention -- the grading rule is a pure module with no IO,
corpora are frozen and pinned, and results are published whether or not they
flatter -- plus narrow, opt-in execution primitives under `tools/`
(`tools/http_client.py`, `tools/gh_client.py`, `tools/exec_pool.py`,
`tools/checkpoint.py`) that suites may import without coupling to a framework.

## Suites

| Suite | What it measures |
|---|---|
| [`agentic_coding/`](agentic_coding/README.md) | Unattended backlog ticket completion in a contained runner with hidden tests. |
| [`fleet_steering/`](fleet_steering/README.md) | Whether fleet steering (briefs, rules, `AGENTS.md`, skills, hooks) still holds past incident guards. |
| [`lane_review/`](lane_review/README.md) | Whether the review bot stops damaging lane pull requests without blocking clean ones. |
| [`loom_gates/`](loom_gates/README.md) | Whether merge gates between a lane pull request and merge stop the right cases on replay. |
| [`loom_lanes/`](loom_lanes/README.md) | Per-lane and per-model outcomes on real Loom tickets collected from GitHub (runs no model). |
| [`nutrition/`](nutrition/README.md) | NutriBench macro extraction across base, RAG, chain-of-thought, and cloud arms. |
| [`persona_chat/`](persona_chat/README.md) | In-character voice usability and reply latency over persona prompts. |
| [`pr_review/`](pr_review/README.md) | Review-bot precision and recall on merged pull requests later reverted or hotfixed vs clean controls. |
| [`review_quality/`](review_quality/README.md) | Hosted and served model comparison for pull-request code review quality, latency, and cost. |
| [`spark_serving/`](spark_serving/README.md) | Serving contract compliance (`json_object`, `tool_calling`, `vision`, `context`) and decode throughput. |

## Layout

### Common suite contract

Every suite under `suites/<name>/` owns:

- `README.md` -- the question, the method, how to run it, published results, and
  what its numbers are not.
- Runner / collector / replay modules (`*.py`) -- imported by bare name from the
  suite directory.
- Grader / scorer / contract modules (`*.py`) -- pure grading rules with no IO.
- Frozen corpus or task fixtures, pinned with a hash file or metadata sidecar
  when the suite grades against committed data.
- `results/` -- curated `results/scoreboard.json` (for suites published to the
  root scoreboard); other raw run JSON stays gitignored, except the paths the
  `suites/*/results/scoreboard.json` entry of the root `AGENTS.md` lists.
- Unit tests under root `tests/` that run with no model server and no downloaded
  corpus.

Suites are not required to adopt a shared base class or identical runner CLI
flags.

### Suite-specific patterns

Some files are specific to individual suites rather than part of the common
contract. In particular, `promptfooconfig_*.yaml`, `scripts/`, and `notes/` are
specific to `suites/nutrition/` (which also uses `data/` as a gitignored
download target for NutriBench and Open Food Facts dumps). Other suites use
their own task or case layouts (for example `tasks/` in `agentic_coding/`,
`cases/` in `fleet_steering/` and `loom_gates/`, `cases.json` in `pr_review/`,
or `fixtures/` in `lane_review/` and `loom_lanes/`).

## Adding a suite

1. **Create `suites/<name>/` and register it.** Add a `README.md` in
   `suites/<name>/`, register `"suites/<name>"` in
   `[tool.pytest.ini_options].pythonpath` in root `pyproject.toml`, and add the
   suite to the tables in root `README.md` and `suites/README.md`.

   Modules are imported by bare name both when run as scripts and in tests;
   registering `suites/<name>` in `pyproject.toml` `pythonpath` keeps pytest and
   direct runs importing the same modules. `tests/test_suites_inventory.py`
   enforces parity across `suites/`, `pyproject.toml`, root `README.md`, and
   `suites/README.md` (and verifies every suite directory has a `README.md`).

2. **Freeze and pin the corpus.** Two corpus pinning patterns are used in this
   repository:

   - **`corpus.sha256`** -- used in `suites/agentic_coding/`,
     `suites/fleet_steering/`, `suites/fleet_steering/behave/`,
     `suites/lane_review/`, `suites/loom_gates/`, `suites/loom_lanes/`,
     `suites/nutrition/`, `suites/persona_chat/`, `suites/pr_review/`, and
     `suites/spark_serving/`. A
     committed `corpus.sha256` pins the SHA-256 digest of the frozen case
     files, fixtures, tasks, or `cases.json`, and unit tests recompute the
     digest to fail if the corpus drifts.
   - **`.metadata.json` sidecars** -- used in `suites/nutrition/`
     (`eval_prompts_nutribench.metadata.json`) and `suites/review_quality/`
     (`labeled_review_comments.metadata.json`). The sidecar records the sampling
     seed, strata, and per-row hashes (plus a corpus digest where applicable),
     and unit tests verify the committed corpus against it.

   Corpus rows are third-party data. Copy them verbatim -- including any
   non-ASCII the source contains -- and let the hash test defend them.

3. **Keep the grader pure.** The grading rule decides what every published
   number means, so it should be a pure function (evidence in, verdict out, no
   IO) pinned by unit tests under `tests/`. A stored result must be re-gradable
   without re-running any model.

4. **Declare what you import.** `tests/test_declared_deps.py` walks every
   import in the repo, including lazy ones inside functions, and fails if one
   is not in `pyproject.toml` -- or if `pyproject.toml` names something nobody
   imports. Adding a dependency without declaring it fails the build.

5. **Publish to the scoreboard (when applicable).** Curated measurements live in
   `suites/<name>/results/scoreboard.json` and are loaded by
   `tools/scoreboard.py` to render the root `README.md` scoreboard:

   - **Column suites** (loaded by `load_suites()` in `tools/scoreboard.py`,
     rendered as columns in the main model table): require top-level `suite`,
     `column`, `note` (non-empty), and `measurements`. Each entry in
     `measurements` requires non-empty `model`, `where`, `value`, and `measured`
     (plus `caveat` explaining scope and limits). A void run must set `void` to
     what was measured instead, set `value` to `"void"`, and omit `detail`.
   - **Table suites** (loaded by `load_tables()` in `tools/scoreboard.py`,
     rendered as separate tables under the main scoreboard, such as
     `loom_lanes`): declare `suite`, `table`, `note`, `measured`, `caveat`, and
     `rows` (plus suite-specific fields like `window` and `repos`), and register
     a renderer in `TABLE_RENDERERS` in `tools/scoreboard.py`.

   After editing `results/scoreboard.json`, regenerate the root scoreboard with:

   ```sh
   uv run python tools/scoreboard.py --write
   ```

   `tests/test_scoreboard.py` enforces the required column and measurement
   fields, void-row rules, duplicate guards, and README freshness via
   `tools/scoreboard.py --check` in CI. Never edit the generated scoreboard
   block in `README.md` by hand.

6. **Publish the negative results.** A suite that only reports wins is not
   measuring anything. State N, state the seed or corpus fingerprint, and state
   what the numbers do not cover.

## What is deliberately not shared

Narrow, opt-in execution primitives live under `tools/` so suites do not need
to re-implement boilerplate transport, concurrency, or crash-safe persistence:

- `tools/http_client.py` -- pooled synchronous `httpx` transport with URL
  scheme validation and bounded transient retries.
- `tools/gh_client.py` -- stdlib-only GitHub CLI (`gh`) runner with bounded
  concurrency, retries, and atomic disk caching under `.cache/github/` (used by
  `pr_review`, `loom_lanes`, and `review_quality`).
- `tools/exec_pool.py` -- stdlib-only bounded worker pool (`map_bounded`) with
  deterministic input-order results, fail-fast cancellation, and cooperative
  stop checks.
- `tools/checkpoint.py` -- stdlib-only thread-safe JSONL persistence with
  `fsync` durability, run-metadata validation (`RunCheckpoint`), and
  content-addressed reply caching (`ReplyCache`).

Suite graders (pure modules with no IO and no `tools/` imports), CLI flags,
prompt builders, and cloud provider dispatch stay suite-local. In particular,
two suites currently call hosted cloud models via `httpx`:

- `suites/nutrition/nutribench_runner_cloud.py` uses a synchronous
  `httpx.Client` with a `PROVIDERS` registry of OpenAI-compatible endpoints and
  an optional `_maybe_init_llmobs` helper for Datadog LLM Observability.
- `suites/review_quality/rq_runner.py` uses `httpx.AsyncClient` with
  `OPENCODE_GO_API_KEY` to query hosted OpenCode Go chat-completions models with
  per-model request overrides, session headers, and pricing tables.

Both remain self-contained for now rather than extracting a shared cloud HTTP
client: one is synchronous with multi-provider dispatch and optional telemetry,
while the other is async with endpoint-specific headers, timeouts, and cost
accounting. Keep cloud callers local to their suite until a genuinely common
interface is needed.
