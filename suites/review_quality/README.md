# review_quality

Which model should review pull requests, measured rather than picked by hand.

## Method

`rq_corpus.py` generates a frozen, public, synthetic corpus: unified diffs of
new files, padded with correct filler to 10k and 40k tokens, holding one
planted defect (7 kinds: off-by-one, SQL injection, swallowed error, mutable
default, division by an empty length, non-constant-time compare, leaked lock)
or, for clean cases, only the corrected form. `rq_grade.py` is the pure grader.
`rq_runner.py` sends each diff to OpenCode Go chat-completions models with a
JSON-only system prompt (overridable with `--system-file PATH` for an external
prompt file kept out of this repo), `max_tokens` 8192 and a hard per-call
deadline (`--timeout`, default `45.0` s). Transient HTTP failures (`429`, `500`,
`502`, `503`, `504`) and `httpx.TransportError` network errors are retried up to
4 total attempts with bounded exponential backoff (capped at `8.0` s) and
`Retry-After` handling; timeouts and non-429 4xx client errors are never retried
so `timeout` still measures real model latency.

Summary aggregation (`_summarize_one()`) excludes `timeout` and `error` rows
from the `catch`, `empty_on_bug`, and `fp_clean` denominators while keeping
`ok`, `empty`, and `bad_json` rows in those quality denominators. Latency
(`p50`, `p95`) and `cost` are computed over answered (`ok`, `empty`) rows.
Rendered tables report `bad_json` (unparseable model output) and
`transport_error` (HTTP/network failure) as separate columns.

`--historical` adds real pull requests: every case of the frozen
`suites/pr_review/cases.json` (30 merged pull requests later reverted or
hotfixed, 20 clean controls), its unified diff read with `gh` at run time via
immutable `repos/{repo}/compare/{base_sha}...{head_sha}` calls. Use
`--gh-workers N` (default `6`, validated `>= 1`) to bound concurrent GitHub
reads and `--no-cache` to bypass GitHub disk cache reads and refresh cached
entries. `rq_history.py` converts them, refuses a `cases.json` that no longer
matches its `corpus.sha256`, and verifies every case fail-closed against
`suites/pr_review/replay_digests.json`: missing, malformed, or mismatched
`diff_sha256` entries raise `ReplayDigestError`. `rq_runner.py --historical`
does not expose `--allow-unverified`, so runner historical runs always enforce
digest verification. A historical defect is caught by a finding within 6 lines
of a range pr_review located. A reverted change (`whole_pr`) has no narrower
location, so any high or critical finding on it counts as a catch, except
findings whose `rule` starts with `lint-`
(`PR_SCOPE_IGNORED_RULE_PREFIXES = ("lint-",)` in `rq_grade.py`). These diffs
change 16 to 5,303 lines (median 301), so they report as their own size, `hist`,
beside the 10k and 40k synthetic sizes.

To load and verify the historical cases directly without calling models, run
the standalone `rq_history.py` CLI (`--gh-workers`, default `6`, validated
`>= 1`; `--no-cache`; and `--allow-unverified` to skip SHA-256 diff digest
verification for unpinned local experiments only):

```
uv run python suites/review_quality/rq_history.py [--gh-workers 6] [--no-cache] [--allow-unverified]
```

```
OPENCODE_GO_API_KEY=... uv run python suites/review_quality/rq_runner.py --reps 2 --out /tmp/run
OPENCODE_GO_API_KEY=... uv run python suites/review_quality/rq_runner.py --reps 2 --checkpoint /tmp/run.checkpoint.jsonl --out /tmp/run
uv run python suites/review_quality/rq_runner.py --rows /tmp/run/rows.json   # re-summarize, no model calls
```

Pass `--checkpoint PATH` to persist completed `(model, case, rep)` rows to a
crash-safe JSONL checkpoint file (`tools/checkpoint.py::RunCheckpoint`) with
`fsync` durability. Re-running with the same flags resumes completed items
without re-calling models, retries items that ended in transport/provider
errors (`status == "error"`), recovers truncated trailing lines, and raises
`CheckpointError` when run metadata differs.

A model whose list price is not recorded in `MODELS` (today `qwen3.8-flash`)
is refused until it gets one with `--price NAME=IN,OUT,LIMIT`. Without a price, the cost and
plan-share numbers would be wrong.

## Choosing the chain

`rq_recommend.py` is pure: it takes the per-model rows and returns the
primary and the ordered fallbacks. Every run prints the chain after the table.
A model qualifies only when it was measured at both 10k and 40k tokens and, at
each size, catches at least 70%, times out at most 10%, has at most 10%
`bad_json` and at most 10% `transport_error` (falling back to the legacy
combined `error` field on older summary tables), and answers "no findings" on at
most 25% of defect diffs. Qualifying models are
ordered by their worse-size catch, then fewer timeouts, then lower cost per
review at 40k tokens. A free or promotional tier may lead the chain but never
end it: it is dropped when no paid model follows it. If no paid model
qualifies, the run reports no recommendation.

`--chain-out PATH` also writes the chain as JSON: each place's name, wire
model id and request-body extras (a null extra removes that field), primary
first. It works with `--rows` too. A reviewer's configuration reads that file,
so no one copies model ids from a table by hand. The published chain is
[results/chain.json](results/chain.json). No file is written when no chain
qualifies. If any row has `status == "error"` (in either live mode or `--rows`
mode), `rq_runner.py` fails closed: it refuses to create or overwrite
`--chain-out`, prints an error to `stderr`, still writes diagnostic
`<out>/rows.json` and `<out>/summary.md` when `--out` is set, and exits with
status `1`. It exits `0` and writes `--chain-out` when zero rows have
`status == "error"`.

Results and the recommendation: [results/index.md](results/index.md).

## Cost: this spends the same allowance a live reviewer uses

OpenCode Go counts every model's spend against one pooled allowance (spend divided by that
model's monthly limit), with a 5-hour cap of 20%. A full sweep on 2026-10-08 used about
$9 of list price, hit the 5-hour cap and made a live reviewer fall back to free tiers for
about 90 minutes. The runner prints the planned share first and refuses above
`--max-plan-share` (default 5%). Run big sweeps with a key no live service shares.

## Self-hosted endpoints

`--base-url` points the runner at any OpenAI-compatible chat-completions URL and
`--models` then names served model ids. `--concurrency` sets concurrent
in-flight requests (default `4`, validated `>= 1`), and `--warmup` sends one
unscored probe per model before the main run while sharing a single
`httpx.AsyncClient` and concurrency semaphore with the main run. Use
`--sizes 10k`, `--concurrency 1` and `--warmup` on shared GPUs, and watch
temperatures: long prefills are sustained load.

## Labeled review-comment slice

`rq_labeled_corpus.py` writes `labeled_review_comments.json` (50 unique
`(diff, review_comment, intent)` cases, half labeled `acted_on` and half
`declined`, the declined half being the true negatives) and its
`labeled_review_comments.metadata.json` sidecar (seed, strata of change
kinds, per-row hashes, corpus digest, provenance). Each row holds a real
review comment (the whole finding: its headline and the finding paragraph
of the thread, never only a headline; the checker's own bracketed
`Unverified:` note is not the reviewer's finding and is taken out), the
diff hunk it anchored, the
change's intent, and a label the public record proves: an acted-on row's
provenance names the fix commit; a declined row carries the decline reason
from its review thread, whole. The strata do not show source
concentration, so it is said here: fourteen of the 25 declined rows come
from one pull request (muster 371), whose reviewer declines with written
reasons.

The cases are curated real cases from merged pull requests in public
quadseven repositories only; the catalog
`labeled_review_comments_catalog.json` holds each case's finding text, diff
hunk, intent, judgment and provenance (repository, pull request,
review-thread comment, the commit the comment was made on, the exact line
of the hunk the reviewer anchored, and the fix commit for acted-on rows).
Each acted-on row's fix commit sits in its pull request, comes after the
commented commit, and touches the commented file; the diff hunk is the one
the reviewer was shown. The sidecar's `provenance` map carries
the same record per row id, and `label_source`
(`public-pr-review-thread-outcomes`) names where the labels come from. The
mix of change kinds is whatever the sources yielded, so the strata are
reported rather than balanced and the slice's bias stays visible. The row
text is excerpted verbatim from those public threads, and the finding and
diff pass the repository leak scan. The evidence is public and machine-checkable,
but acceptance is not yet given: no reviewer should be graded
against them as maintainer ground truth until a maintainer labels every row.

Applying a maintainer's labels:
`python suites/review_quality/rq_labeled_corpus.py --apply-labels LABELS.json`
takes a JSON file of `{"label_source": "...", "labels": {"rq-0001":
{"judgment": "acted_on" or "declined", "decline_reason": "..."}}}` and
relabels every row: the mapping must cover all 50 rows and no others, a
declined row carries a non-empty `decline_reason`, an acted-on row carries
none. Diff, comment, intent and change kind never move. Both frozen files
are regenerated whole with fresh per-row hashes and a fresh digest, and are
read back and re-checked before the command reports. `--label-source
SOURCE` overrides the source the file records; `--dry-run` validates and
prints the counts, writing nothing. Every refusal of the labels happens
before anything is written; the read-back at the end comes after the write,
so if that check ever fails the files are already on disk and need a hand
look.

The labels themselves become a source. `--apply-labels` writes the labels
file `labeled_review_comments.labels.json` beside the frozen files, and the
plain call `python suites/review_quality/rq_labeled_corpus.py` reads it when
it is there, so a regeneration follows the maintainer's labels instead of
the placeholder. The plain call refuses, before any write, while the sidecar
on disk records a relabeled slice and the labels file is missing: restore
the file or pass `--apply-labels` again. `--dry-run` and `--label-source`
are errors without `--apply-labels`. The `label_source` text lands in a
public file, so it goes past the same repository leak scan as the row text,
and a finding refuses the write without naming the matched text.

Pinned tests change with the labels file, by name:
`test_metadata_digest_matches_the_rows_and_the_pinned_value`,
`test_metadata_names_the_public_record_as_the_label_source`,
`test_metadata_records_the_public_pr_review_thread_label_source`,
`test_committed_files_match_a_fresh_generation`,
`test_load_verified_corpus_succeeds_on_committed_files`, and
`test_runner_labeled_comments_grades_and_renders_separate_section` read
the labels file or the sidecar's `label_source` when a maintainer's pass
has run, instead of holding the placeholder pins, and
`test_the_cli_applies_labels_in_a_copied_tree` compares the working tree's
frozen files to a snapshot instead of the placeholder digest. A relabeled
repository stays green.

`validate_corpus` refuses a row whose diff, comment, intent, or decline
reason matches the repository leak scanner. Built-in patterns always run.
Nickname terms run only when `tools/leakscan.local.txt` or the file named by
`LEAKSCAN_TERMS` is present; without either, nicknames are not scanned.

`rq_labeled_grade.py` is the pure grading module for this slice: it parses
reviewer verdicts (`acted_on` or `declined`) from model JSON output, computes
overall accuracy, separate precision and recall (never collapsed into a single
blended score), and per-`change_kind` breakdowns, and verifies
`labeled_review_comments.json` against `labeled_review_comments.metadata.json`
(`total_rows`, `row_hashes`, and `digest`), failing closed on any mismatch.

To run the opt-in labeled-comment evaluation alongside a runner invocation,
pass `--labeled-comments`:

```
OPENCODE_GO_API_KEY=... uv run python suites/review_quality/rq_runner.py --reps 1 --labeled-comments --out /tmp/run-labeled
```

Default invocations without `--labeled-comments` (`10k`, `40k`, `--historical`,
and `--rows`) do not load or execute the labeled slice. When `--labeled-comments`
is passed, results appear in a separate `## Labeled review comments` report
section (and `<out>/labeled_rows.json` when `--out` is set) without altering
the synthetic recommendation chain.

## Corpus v2 (`--corpus-version v2`)

`rq_runner.py` defaults to `--corpus-version v1` so existing CLI invocations and
published v1 tables (`results/index.md`, `results/chain.json`) stay unchanged.
Passing `--corpus-version v2` wires together the frozen v2 corpus, strict v2
grading, and FP-aware v2 recommendations (no v2 cloud-model results have been
published yet):

```
OPENCODE_GO_API_KEY=... uv run python suites/review_quality/rq_runner.py --corpus-version v2 --reps 2 --out /tmp/run-v2
uv run python suites/review_quality/rq_runner.py --rows /tmp/run-v2/rows.json   # infers v2 from saved rows
```

- **Frozen v2 corpus**: `rq_corpus.build_corpus_v2()` pairs realistic
  multi-function defect fixtures with 10 clean variants per size (`10k`, `40k`;
  34 synthetic cases total vs. 20 in v1, so `--max-plan-share` scales
  automatically with the larger token budget) and verifies the full corpus
  against `suites/review_quality/corpus_v2.sha256` (failing closed on
  `CorpusDrift`).
- **Strict v2 grading**: `rq_grade.grade(..., version="v2")` requires exact
  normalized path matching (stripping leading `./` and `a/`/`b/`), a 3-line
  window (`LINE_WINDOW_V2 = 3`), serious severity (`medium`, `high`,
  `critical`), and a word-boundary keyword match in `message` or `rule` (located
  historical ranges use exact path matching and `LINE_WINDOW_V2`). Emitted rows
  record `corpus_version`.
- **FP-aware v2 recommendations**: `rq_recommend.recommend(..., policy="v2")`
  adds the `fp_clean <= 25%` gate (`MAX_FP_CLEAN_V2 = 0.25`, rejecting
  non-finite values or `> 25%`) across both required sizes (`10k`, `40k`) and
  orders eligible models by worst-size catch rate, then worst-size `fp_clean`,
  then worst-size timeout, then 40k cost per review, then model name.
- **`--rows` version inference**: `--rows` reads either a JSON array or
  newline-delimited JSONL file and infers `v1` vs. `v2` from `corpus_version`
  metadata or `v2-` case IDs unless `--corpus-version` is explicitly passed.
  Mixed or conflicting rows fail closed unless an explicit `--corpus-version`
  is supplied.

## Elder replay eval (`elder_eval/`)

Moved here from grug at commit `0f2d061c8fa9e9797cc9e6e9f1fb7308600c9030`
(grug#1122, box 1): grug's replay harness for its own Elder reviewer.
`elder_eval/corpus.py` groups grug's committed review
ledger and the fixtures under `elder_eval/fixtures/` into one case per pull
request; `elder_eval/scoring.py` scores a replay against
`elder_eval/baseline.json`; `elder_eval/runner.py` drives the replay;
`elder_eval/gate.py` is the deterministic prompt-sha gate; and
`elder_eval/change_gate.py` reports how a change moved precision, recall and
false-positive rate between two baselines. The tests moved with it and live
in `elder_eval_tests/`.

The harness measures grug's shipped code, so it imports grug's modules
(`code_review_prompt`, `ledger`, `llm_client`, `personas` and the rest) from a
grug checkout named by `GRUG_CHECKOUT`, and reads grug's committed ledger from
that checkout by default. grug keeps its own copy of the harness until this
one is on main; the tests pin `elder_eval` to this suite's copy and refuse to
run against the checkout's.

What the move changed, beyond the `GRUG_CHECKOUT` lookup: this repository's
lint rules reordered imports and reformatted the files, and two functions over
its complexity limit (`build_cases` in `elder_eval/corpus.py` and `main` in
`elder_eval/races.py`) carry a `noqa` instead of a rewrite. Issue references
read `grug#<n>`, so the leak scanner does not take them for this repository's.
The scanner also reads two lines of
`fixtures/manifest_breaks/damaging_pr_b_docs_unbacked_numbers.diff` as private
infrastructure and two example URLs in one message of
`elder_eval/races_baseline.json` as
an email address; both are reworded and mean the same. Nothing else in the
fixtures or the baseline was touched. The pull request leak scan reads the
owner-qualified case ids in the baseline and the tests, so
`.github/workflows/check.leak-scan.yml` lists `quadseven/grug` among the
repositories this one may cite; the bare `grug` entry covered `grug#<n>`
only. Two assertions in `elder_eval_tests/test_elder_eval.py` keep grug's own
`leak-guard-allow` waiver on the line of the case id they score, which names
another repository: the known-dead case is keyed by that repository in
`elder_eval/corpus.py`, and a test beside them pins that the same number in
grug is not marked.

The baselines were measured on the fixtures as they stood in grug, and
`elder_eval/fixtures/pr751/installations.py.txt`, which the model reads, now
says `grug#<n>` in eleven places: compare scores only after a new record.
`elder_eval_tests/conftest.py` holds only those of grug's shared fixtures that
these tests need. Nothing runs these tests on its own: this repository's CI
collects only `tests/`, so until grug's CI calls this suite (grug#1122, box 3)
grug's own copy is the one that guards.

The tests sit outside the default `pytest` run because they need that
checkout, and they run with grug's runtime packages added (they are grug's
dependencies, not this repository's):

```sh
GRUG_CHECKOUT=/path/to/grug uv run --with pyjwt --with boto3 --with 'psycopg[binary,pool]' --with pyyaml --with pydantic pytest suites/review_quality/elder_eval_tests
```

The CLI is `python -m elder_eval`. grug's modules build an AWS client at
import, so a run needs a region and a placeholder key pair (grug's own test
command sets the same three):

```sh
AWS_DEFAULT_REGION=us-east-1 AWS_ACCESS_KEY_ID=testing AWS_SECRET_ACCESS_KEY=testing \
GRUG_CHECKOUT=/path/to/grug \
PYTHONPATH=suites/review_quality:/path/to/grug/services/_shared:/path/to/grug/services/webhook \
uv run --with pyjwt --with boto3 --with 'psycopg[binary,pool]' --with pyyaml --with pydantic \
  python -m elder_eval --help
```

Settings it reads:

| Setting | Where | What it does |
|---|---|---|
| `GRUG_CHECKOUT` | environment | The grug checkout the harness measures: its shipped modules are imported from there, and the checkout's logs/review-ledger.jsonl is the default `--jsonl` corpus. Unset, the package falls back to the ledger three levels up from itself, which is right only inside grug. |
| `GITHUB_TOKEN` | environment | Required by a live replay: every case costs several GitHub reads, so a run without a token is refused unless `--allow-anonymous` is passed. |
| `GRUG_REVIEW_BACKEND_PRIORITY` | environment | Which backend chain a `--production` run measures (default `cave`). The report names the backends that answered and warns when a cloud-priority run was served entirely by the fallback. |
| `GRUG_BENCH_OPENCODE_GO_KEY` | environment | Key for the free-model confirmation eval (`elder_eval/free_confirm.py`), which exits `2` without it. |

`python -m elder_eval.change_gate` requires `--base` (the baseline at the pull
request's base, which may be absent) and `--head` (the baseline at its head).
It calls no model and blocks nothing.

## What this does not cover

The synthetic corpus holds one defect per diff, so its catch rates are an
upper bound on real pull requests. The historical cases are real, but most are
far smaller than 40k tokens, and they come from one operator's repositories. The
prompt is a short stand-in, not any product's production prompt. Clean-case
counts are small: `build_corpus()` generates 3 clean cases per size (6 total
across `10k` and `40k`), or 6 clean calls per size with the default `--reps 2`
(see `suites/review_quality/results/index.md`). Only chat-completions models are
driven.
