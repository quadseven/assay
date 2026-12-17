# spark_serving

Which model should the two GB10 nodes serve, and does serving it across BOTH
boxes beat serving a smaller one on ONE box?

## The question

The fleet's owned inference sits on two GB10 nodes (121 GB usable each,
273 GB/s memory bandwidth). Decode is bandwidth-bound: every token reads every
ACTIVE parameter, so the structural lever is fewer active params, not fewer
bits. That makes the interesting axis MoE sparsity, and the interesting
question whether tensor-parallel across both boxes buys enough capability to
justify consuming the second one.

Unlike `nutrition`, there is no public ground truth to grade against here.
This suite measures SERVING characteristics -- fit, throughput, and whether a
model satisfies the contracts the fleet's real consumers require -- not answer
quality. A model that cannot hold the contract is disqualified regardless of
how it benchmarks elsewhere.

## The contracts a candidate must hold

Taken from what the live consumers actually send, not from a wishlist:

- **tool calling** -- an agentic session without it degrades silently into
  prose rather than erroring
- **`json_object` structured output** -- grug's Elder review parses
  `{"findings": [...]}`; a model that cannot hold the schema produces an empty
  review indistinguishable from a clean one
- **vision** -- the operator talks to Hermes with screenshots daily, so a
  text-only model silently removes a primary way of working
- **context** -- the window has to fit a real agentic session

## Why the cost of the test is part of the result

A two-Spark (TP=2) configuration consumes BOTH boxes, which takes the Ollama
tag library offline with them. Consumers that pin a literal tag
(hermes compression/vision/MoA, the grug cave-coder arm) degrade for the
duration; consumers on the `spark:warm-any` sentinel or a cloud chain do not.
That asymmetry is a real property of the deployment and is recorded per run
rather than treated as setup noise.

## Method

Internal fleet runs use two tools that do not ship in this repository:
`sparkrun` (the fleet's launcher, whose recipe catalogue is the candidate list
and whose `benchmark` verb runs the measurement) and `infra`'s
`smoke_test_consumers.py` (run before and after each sweep to confirm the six
real consumer paths recovered -- a run that leaves a consumer down is a failed
run even if the model measured well).

The standalone harness shipped in this repository splits HTTP IO from contract
grading across two modules:

- `probe.py` -- the thin HTTP client that sends deterministic rotating trial
  cases for `json_object`, `tool_calling`, `vision`, and `context`, plus
  multi-sample decode-throughput requests, to `/v1/chat/completions` with
  explicit sampling controls (`temperature: 0` and optional `--seed`), and
  hands each response body to `contracts.py`.
- `contracts.py` -- pure, unit-testable contract graders with no IO
  (`CONTRACT_VERSION = 3`): `holds_json_object`, `holds_tool_calling`,
  `holds_vision`, `holds_context`, and `qualifies` (which requires every
  contract to hold rather than averaging a score).

To verify the contract grading rules offline without a model server:

```bash
uv run pytest tests/test_spark_serving_contracts.py
```

## Run the probe

After installing dependencies with `uv sync --locked`, run the standalone probe
against any OpenAI-compatible HTTP endpoint:

```bash
uv run python suites/spark_serving/probe.py --url http://<host>:<port> --model <served-id>
# Example using an RFC 5737 documentation address:
uv run python suites/spark_serving/probe.py --url http://192.0.2.1:8000 --model <served-id>
```

- `--url` (required): base URL of the served endpoint. Must use the `http://`
  or `https://` scheme; `_post` rejects any other scheme with `ValueError`.
- `--model` (required): served model identifier passed in each chat-completions
  request.
- `--trials` (optional, default `3`, minimum `1`): number of trials run for
  each contract, rotating through deterministic case banks so repeated trials
  do not send identical prompts:
  - `json_object`: rotates between non-echo code-review extraction tasks that
    require populated structured `findings` and clean-review objects allowing
    `{"findings": []}`, graded with strict RFC-8259 JSON parsing and nested
    refusal/error checks.
  - `tool_calling`: offers three tools (`read_file`, `write_todos`,
    `search_files`) per trial and rotates between single-string arguments and
    an array-of-objects `todos` tool call, validating every element of
    `tool_calls`, argument types/values, and reasoning leaks in `content`.
  - `vision`: generates distinct solid-color PNGs per trial (red, blue, green)
    via Pillow so a model cannot pass by guessing a fixed color.
  - `context`: generates a distinct sentinel token per trial placed at varied
    positions (`early`, `middle`, `late`) inside the filler archive.
  Qualification is strict across trials: a contract holds only if every trial
  passes. When every contract passes, the probe runs 12 contract calls (3
  trials across 4 contracts) plus 3 decode-throughput samples over a shared
  `httpx.Client` connection pool.
- `--context-tokens` (optional, default `24576`, minimum `1`): approximate
  prompt token target for the `context` sentinel-recall probe (close to the
  ~25k-token agentic prompts used in fleet runs, configurable for smaller or
  larger windows).
- `--temperature` (optional, default `0.0`): decoding temperature attached to
  every contract and decode request (non-zero requires
  `--allow-nondeterministic`).
- `--seed` (optional, default `0`): integer seed attached alongside
  `--temperature` to every contract and decode request for reproducibility
  (pass `none` with `--allow-nondeterministic` to omit `seed`).
- `--allow-nondeterministic` (optional, default `false`): explicitly permit
  non-zero `--temperature` or `--seed none`.
- `--fail-fast` / `--no-fail-fast` (optional, default `--fail-fast`):
  contracts run sequentially in order (`json_object`, `tool_calling`, `vision`,
  `context`). With `--fail-fast`, the probe stops remaining trials after any
  failure, skips unrun contracts, and skips decode measurement (emitting
  `decode_tok_s: null` and `decode_tokens: 0`). Pass `--no-fail-fast` to run
  all trials, all selected contracts, and decode sampling for full diagnostics.
- `--contracts` (optional, default all four): comma-separated subset of
  contracts to run (`json_object`, `tool_calling`, `vision`, `context`).
  Unselected contracts are skipped (including Pillow image generation when
  `vision` is omitted and long prompt construction when `context` is omitted).
  Partial runs always set `qualifies` to `false`, even when every selected
  contract holds, because qualification requires all four contracts.
- `--workers` (optional, default `1`, minimum `1`): maximum concurrent
  contract/trial requests executed via `tools/exec_pool.py`. Decode-throughput
  sampling stays sequential so concurrent requests do not skew `decode_tok_s`.
- `--checkpoint` (optional, default `None`): JSONL checkpoint file (via
  `tools/checkpoint.py`) for resuming interrupted contract/trial runs without
  re-running completed trials while preserving decode-throughput measurement.
- `--out` (optional, default `None`): path to write a raw evidence JSON file
  containing the probe summary, run configuration, complete untruncated OpenAI
  API response bodies (plus HTTP 4xx error details and grading metadata) for
  every executed contract trial, and raw decode-sample responses.
- `--rescore` (optional, default `None`): path to a stored raw evidence JSON
  file written by `--out`. Re-grades every contract offline via `contracts.py`
  with zero network or model calls, exiting `0` when the recomputed summary
  matches the stored summary and non-zero with a diff on mismatch.
- `--allow-unfrozen` (optional, default `false`): explicitly permit running
  when `suites/spark_serving/corpus.sha256` is missing or drifted (records
  `frozen: false` in the probe output and provenance).
- HTTP error handling: authentication/authorization errors (`401`, `403`),
  transient HTTP errors (`408`, `429`, `5xx`), and transport errors propagate
  so broken credentials or an unhealthy server are never recorded as model
  failures. Genuine 4xx capability refusals (`400`, `404`, `415`, `422`) are
  recorded as `held: false` with a bounded response-body excerpt in `detail`.
- Run with `uv run python` (after `uv sync --locked`) rather than bare
  `python3`: `probe.py` lazily imports `PIL.Image` (`pillow>=10.0` in
  `pyproject.toml`) to generate the solid-color test PNGs for the vision probe
  outside the vision request's error handler. Without Pillow installed,
  `--help` succeeds (and `--contracts` runs without `vision` succeed), but
  reaching the vision probe aborts at runtime instead of recording
  `vision: held=False` against the model.

The probe prints a JSON object to stdout with the following 11 top-level fields:

- `contract_version`: integer contract schema version (`CONTRACT_VERSION = 3`)
- `model`: the `--model` value passed on the command line
- `url`: the `--url` base URL passed on the command line
- `trials`: the `--trials` count configured per contract
- `context_tokens`: the `--context-tokens` target used for the `context` probe
- `seed`: the `--seed` value passed on the command line (`0` by default, or
  `null` when `--seed none` is passed with `--allow-nondeterministic`)
- `frozen`: boolean (`true` when `suites/spark_serving/corpus.sha256` verified
  cleanly; `false` when `--allow-unfrozen` overrode a missing or drifted
  sidecar)
- `qualifies`: boolean (`true` only when all four contracts run and hold across
  all trials; `false` on partial `--contracts` runs or any failure)
- `contracts`: list of aggregated verdict objects (`name`, `held`, `detail`) for
  each executed contract (`json_object`, `tool_calling`, `vision`, `context`)
- `timings`: mean wall-clock seconds per executed contract averaged across its
  executed trials (`json_object_s`, `tool_calling_s`, `vision_s`, `context_s`)
  plus median decode throughput across 3 deterministic prompts (`decode_tok_s`,
  `decode_tokens`)
- `provenance`: structured run provenance object (via `tools/provenance.py`)
  recording `schema_version`, `suite`, `timestamp_utc`, `assay_git_sha`,
  `model`, sanitized `endpoint`, effective `decoding` (including provider
  fallback status), `prompt_sha256`, and `runner_params`

## Results

See `results/index.md`. Negative and disqualifying results are published --
a suite that only records wins is not measuring anything.
