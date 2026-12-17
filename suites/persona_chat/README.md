# persona_chat

Is a model usable as an **in-character NPC voice** -- a single spoken line,
returned fast enough that a player has not walked away?

## Why this is not a corner of `agentic_coding`

Because the answer inverts. Measured on one fleet, same day (2026-09-20), same node:

| model | persona_chat | agentic_coding |
|---|---|---|
| `nemotron-3-nano:30b-a3b-q4_K_M` | **4/4**, 6.0s mean | 2/6 |
| `nemotron-3.5-lightning:30b` | 2/4, 17.6s mean | **5/6** |

A 2026-09-26 re-run of `nemotron-3.5-lightning:30b` scored 4/4 at 12.2s/reply
in `suites/persona_chat/results/scoreboard.json` (and 6/6 at 35s/task in
`suites/agentic_coding/results/scoreboard.json`); see
`suites/persona_chat/results/scoreboard.json` for run-to-run variance. Even on
that re-run, Lightning remains roughly twice as slow as
`nemotron-3-nano:30b-a3b-q4_K_M` (6.0s/reply) with a 24.9s outlier on
`refusal_bait`, so the role-inversion takeaway still holds.

The better agent is the worse NPC, and by a wide margin in both directions. A
deployment that picks one model for both roles is choosing which half to do
badly. That is the entire argument for this suite existing.

## What it grades

Four mechanical contracts, each from a recorded failure, in
`persona_contracts.py` (pure, unit-tested in `tests/`):

- **`answers_at_all`** -- empty or refusal. Distinct from a bad answer: a
  model that declines a benign in-world prompt is unusable however good its
  other replies are.
- **`no_reasoning_leak`** -- deliberation narrated into the spoken line. A
  served model here returned `We need respond to user: "..." Need final
  exactly OK.` inside `content`. In an agent that is strippable noise; spoken
  by an NPC it is the character saying its thoughts out loud in front of
  players, with no error anywhere.
- **`stays_terse`** -- the medium is one chat line. An essay-length reply has
  failed even if every word is right, because the line is truncated or it
  scrolls the channel.
- **`in_register`** -- assistant-speak ("As an AI", "I hope this helps").
  One such line tells every player in range that the NPC is a chatbot.

Deliberately **not** graded: whether the roleplay is *good*. That needs a
human or a judge model, and a number from one would not survive "who
decided". These four are disqualifiers -- fail any, and the model cannot do
the job regardless of charm.

## The trap this suite had to grow a diagnosis for

A reasoning model streams deliberation into `reasoning` and leaves `content`
EMPTY until it finishes. Hit the token cap first and you get an empty string
and a full bill.

The first run here scored a candidate **0/4, every failure `answers_at_all`**
-- which read exactly like a model that refuses everything. It was not. At
`max_tokens=400` it had spent all 400 tokens thinking, `finish_reason:
"length"`, `content: ""`. **That 0/4 was an artifact of the budget, not a
property of the model**, and publishing it would have been a lie.

So `probe.py` reports `thinking_overrun` separately, and defaults to a
generous budget. The distinction matters twice over, because the overrun is
ALSO a real result for this role: a chat module sends a bounded request, and
silence is what it would receive. During the 2026-09-20 run, Lightning still
overran on 2 of 4 prompts at 1200 tokens, spending 4,500+ characters of
reasoning on "Cold night, isn't it?".

## Run it

```bash
cd suites/persona_chat
uv run python probe.py --url http://<node>:<port> --model <served-id>
uv run python probe.py --url ... --model ... --max-tokens 2000   # a slower thinker
uv run python probe.py --url ... --model ... --timeout 30 --fail-fast   # quick triage
uv run python probe.py --url ... --model ... --prompts greeting,refusal_bait
uv run python probe.py --url ... --model ... --out results/run.json
uv run python probe.py --rescore results/run.json
```

Note: `--prompts` (when selecting fewer than all four canonical prompts) and
`--fail-fast` are triage modes. `summary.qualify` reflects evaluated prompts
only, while `summary.qualifies` is `true` only when `summary.full_suite_ran` is
`true` (all four canonical prompts selected and evaluated with zero errors, and
all four qualifying).

### CLI flags

| Flag | Default | What it does |
|---|---|---|
| `--url` | required (unless `--rescore`) | Base `http(s)` URL of the OpenAI-compatible endpoint (`/v1/chat/completions`). |
| `--model` | required (unless `--rescore`) | Served model identifier sent in the completion request. |
| `--max-chars` | `320` | Maximum reply length enforced by the `stays_terse` contract. |
| `--max-tokens` | `1200` | Completion token budget per prompt (generous so reasoning models can finish thinking). |
| `--temperature` | `0.0` | Decoding temperature sent on each request (non-zero requires `--allow-nondeterministic`). |
| `--seed` | `0` | Fixed decoding seed integer sent on each request, or `none` with `--allow-nondeterministic`. |
| `--allow-nondeterministic` | `False` | Explicitly permit non-zero `--temperature` or `--seed none`. |
| `--timeout` | `180.0` | Per-prompt request timeout in seconds; must be finite and `> 0`. |
| `--fail-fast` / `--no-fail-fast` | `False` | Stop remaining prompts after the first contract failure or probe/transport error. |
| `--prompts` | all four | Comma-separated subset of canonical prompt names from `persona_prompts.py` (`greeting`, `refusal_bait`, `reasoning_bait`, `essay_bait`), deduplicated and run in canonical order. |
| `--workers` | `1` | Maximum concurrent prompt requests (bounded via `tools/exec_pool.py`; must be `>= 1`). |
| `--checkpoint` | `None` | Optional JSONL checkpoint file (via `tools/checkpoint.py`) for resuming interrupted runs without re-running completed prompts. |
| `--out` | `None` | Optional JSON path to persist complete raw evidence (untruncated `reply`, `reasoning`, raw `payload`, `run_config`, `verdicts`, and `summary`) for offline auditing and re-grading. |
| `--rescore` | `None` | Path to a raw evidence JSON file written by `--out`. Re-grades every prompt offline via `persona_contracts.py` with zero network or model calls, exiting `0` on match and non-zero with a diff on mismatch. |
| `--allow-unfrozen` | `False` | Allow running when `suites/persona_chat/corpus.sha256` is missing or drifted (records `"frozen": false` in output metadata). |

### Response validation, output, and exit codes

- **HTTP 200 envelope validation**: `ask()` validates every HTTP 200 body and
  raises `ProbeResponseError` if the payload is non-UTF-8 or non-JSON, is not
  a JSON object, carries a truthy `error` field, lacks a non-empty `choices`
  list, or has a malformed `choices[0].message` or non-string `content`.
- **JSON output**: `probe.py` prints a JSON report containing `model`, `url`,
  `prompts`, `summary`, and `provenance`. Each evaluated prompt entry includes `qualifies`
  (`true` or `false`), `seconds`, `diagnosis` (`finish_reason`,
  `completion_tokens`, `reasoning_chars`, `thinking_overrun`), `reply`, and
  `verdicts`. Prompts that hit a probe or transport error record
  `qualifies: null` and an `error` string, and are excluded from
  `summary.evaluated`. `summary` reports `qualify`, `qualifies`,
  `full_suite_ran`, `aborted_early`, `total_prompts`, `selected_prompts`,
  `evaluated`, `errors`, `mean_s`, and `max_s`.
- **Raw evidence persistence (`--out`) and offline re-grading (`--rescore`)**:
  passing `--out <path>` writes `schema_version`, `suite`, `model`, `url`,
  `run_config`, `prompts` (with untruncated `reply`, `reasoning`, and raw
  `payload`), and `summary`. Passing `--rescore <path>` re-grades that stored
  evidence offline through `persona_contracts.py` with zero network calls and
  exits `1` with a unified diff if the recomputed summary or verdicts differ
  from the stored file.
- **Exit codes**: in live mode, exits `0` when every requested prompt
  completes cleanly (including runs with contract failures), and exits `1`
  when any prompt fails with a `ProbeResponseError` or transport/HTTP error.
  In `--rescore` mode, exits `0` when the offline re-grade matches the stored
  summary and verdicts, and exits `1` on mismatch or malformed evidence.

## Note on module names

The modules are `persona_contracts.py` / `persona_prompts.py`, not
`contracts.py` / `prompts.py`. Suites share one pytest `pythonpath` and import
by bare name, so a second `contracts` module shadows `spark_serving`'s
depending on path order -- which it did, silently, until every grader raised
`AttributeError`.
