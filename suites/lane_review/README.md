# lane_review

Does the review bot stop the lane pull requests that did damage, without
stopping the ones that were fine?

An audit of the pull requests that coding lanes merged across one fleet from
2026-10-11 to 2026-10-22 labelled each one GOOD, USELESS or DAMAGING, with a
reason. Every DAMAGING one had passed the review bot. This suite turns that
audit into a corpus and scores a review bot's checks against it.

## Corpus

`fixtures/corpus.jsonl`: 103 DAMAGING pull requests and a matched sample of
103 GOOD ones (same repositories, same weeks), one JSON object per line:

| field | meaning |
|---|---|
| `id`, `repo` | anonymized: `example/<kind>` stands for the real repository |
| `label` | `DAMAGING` or `GOOD`, from the audit |
| `classes` | DAMAGING only: the failure classes below, from the audit and the diff |
| `reason` | DAMAGING only: one sentence on what went wrong |
| `title`, `body` | the pull request's text |
| `loom_lane` | written by a lane (footer or `loom/` branch) |
| `linked` | the issues the body links, with their acceptance criteria |
| `files` | every changed file: status, rename source, line counts, base size |
| `diff` | the unified diff, capped at 150 lines per file and 900 per PR |
| `elder_live` | the review bot's own check run at merge: conclusion and title |

Failure classes: `intent-mismatch` (the diff cannot meet its criteria),
`destructive-replace` (most of an unnamed file deleted), `dead-on-arrival`
(code or files nothing runs), `weakened-verification` (tests or guards
weakened), `fabricated-result` (numbers no run produced), `wrong-target`
(changed what the ticket did not name), `measurement-not-cause` (a health fix
that moves the measurement), `unbacked-claim` (boxes ticked for checks the
diff could not run), and `semantic` (a logic bug with no structural sign,
which no deterministic check is expected to catch).

Anonymization: repository names, owners, hosts, addresses, people, game and
service codenames are replaced, and issue references are spelled `ISSUE-N`
so the public leak scanners never read them as cross-repository references.
The private mapping back to the real pull requests is not published.

Three held-out files, `fixtures/heldout_good_{1,2,3}.jsonl`, each hold 100
more GOOD lane pull requests from the same audit, sampled after the checks
were first written. Replay them with `--corpus` to measure false positives
on work the checks were not written against. Samples 1 and 2 were then used
to fix the checks they tripped; sample 3 was drawn after those fixes and was
not used to tune anything, so it is the honest false-positive figure.

`fixtures/reported_good.jsonl` holds GOOD pull requests the review bot
wrongly marked after the audit, as people reported them. Each one is a
regression case for the fix it prompted, not a sample: replay it with
`--corpus` and expect no finding.

## Running it

```
uv run python suites/lane_review/lr_runner.py --live                   # the bot's verdicts at merge
uv run python suites/lane_review/lr_runner.py --grug ../grug           # replay a grug checkout
uv run python suites/lane_review/lr_runner.py --grug ../grug --show missed --out suites/lane_review/results/x.json
uv run python suites/lane_review/lr_runner.py --rescore suites/lane_review/results/x.json
```

`--grug` imports `personas.code_reviewer.lane_work.lane_work_findings` from
that checkout, the same function its review dispatch calls, so the replay is
the shipped code. A checkout from before that module replays its
`criteria_coverage` check the way its dispatch ran it. No model runs.

### CLI options and environment

| Option / variable | Meaning |
|---|---|
| `--grug PATH` | Local grug checkout to replay (mutually exclusive with `--live` and `--rescore`; one is required). |
| `--live` | Score Elder's recorded verdict at merge from each fixture (mutually exclusive with `--grug` and `--rescore`). |
| `--rescore PATH` | Re-grade a stored result JSON file offline (no model or corpus IO) and exit non-zero on any score or verdict mismatch (mutually exclusive with `--grug` and `--live`). |
| `--corpus PATH` | Corpus JSONL file to replay (default `fixtures/corpus.jsonl`). |
| `--out PATH` | Write the aggregate score and per-fixture verdicts (including `classes`, `findings`, `error`, and `elder_live` for `--live` runs) as JSON for offline `--rescore`. |
| `--show {missed,fp,all}` | Print matching fixtures: `missed` (unblocked DAMAGING), `fp` (blocked GOOD), or `all`. |
| `--pipeline` | With `--grug`, replay the whole review including model calls via `lr_pipeline.py` (needs `LR_GATEWAY_URL`). |
| `--cache PATH` | Model reply cache directory for `--pipeline` (default `.cache/lane_review`). |
| `--workers N` | Concurrent fixtures reviewed at once in `--pipeline` mode (default `2`). |
| `--temperature FLOAT` | Decoding temperature for `--pipeline` calls (default `0.0`; non-zero requires `--allow-nondeterministic`). |
| `--seed N` | Deterministic replay seed for `--pipeline` mode, or `none` with `--allow-nondeterministic` (default `0`). |
| `--allow-nondeterministic` | Explicitly allow non-zero `--temperature` or `--seed none`. |
| `--only IDS` | Comma-separated fixture IDs to replay. |
| `--sample N` | Replay a fixed hash-ordered sample of `N` fixtures of each label. |
| `--allow-unfrozen` | Run on fixtures that do not match `corpus.sha256`. |
| `LR_GATEWAY_URL` | Inference gateway base URL (required by `--pipeline`). |
| `LR_DEBUG` | When set to a non-empty value, prints per-call model trace lines (`LRDBG ...`) to stderr. |

### The whole review, model included

```
LR_GATEWAY_URL=<gateway base URL> \
  uv run python suites/lane_review/lr_runner.py --grug ../grug --pipeline --out suites/lane_review/results/x.json
```

`--pipeline` (`lr_pipeline.py`) drives the checkout's own
`dispatch_code_review`, the entry point production calls, with each fixture
standing in for the pull request: the review arms, the judge, verify and
refute gates, the deep pass when it escalates, the deterministic checks and
the filters between them. The verdict is the last evaluation dispatch hands
to its publish gate. Run it with the grug checkout's own dependencies, for
example `uv run --with-requirements ../grug/services/webhook/requirements.txt
--with pyyaml python suites/lane_review/lr_runner.py ...`.

- Models: the review-routing settings (chain order, depth, deep sampling,
  disabled backends) are read from the checkout's
  `k8s/consumer-deployment.yaml`, so the replay follows what is deployed.
  Only keyless routes run: the inference gateway's free provider pool and
  the GPU hosts behind it. Keyed tiers get an empty key and are skipped, so
  no paid key is read. The gateway address is private and never committed:
  pass it in `LR_GATEWAY_URL`. Set `LR_DEBUG=1` to print per-call model
  traces to stderr.
- Isolation: every HTTP request to a host other than the gateway fails as a
  connection error, which dispatch already treats as missing context. No
  GitHub token, database or cloud credential is used.
- Cache: each model call's outcome is stored under `.cache/lane_review/`
  (ignored by git) using schema v2 keyed by
  `(scope, tier, config, messages, occurrence)`. `scope` is the fixture ID
  (so concurrent workers never share or race on occurrence counters),
  `tier` is the backend and route, `config` uses `_config_fingerprint`
  (canonicalized model and sampling parameters), `messages` is the exact
  prompt payload, and `occurrence` counts prior calls for that
  `(scope, digest)` pair. HTTP error statuses and `httpx` transport errors
  are cached and replayed so a rerun walks the review chain exactly as the
  first run did without calling a model; `_replayable()` skips non-`httpx`
  `RequestError` subclasses (such as a local rate limiter's error) from
  caching and replay so those calls run again instead of being replayed.
  `--cache` moves the cache directory; `--workers` (default `2`) sets how
  many fixtures are reviewed at once; `--seed` (default `0`) sets the
  per-fixture deterministic replay seed.
- A fixture whose review degraded (every model failed, partial coverage)
  is an error, left out of every denominator and counted apart.
- The fixtures' repositories were private, so the replay marks them
  private, which routes the free pool to the providers allowed private code,
  as production does for them.

A pull request is BLOCKED when a finding is high or critical (what holds a
merge) and FLAGGED when there is any finding (what a lane must answer).

Results and history: [results/index.md](results/index.md), regenerated by `lr_index.py` from run JSON (not committed).

## What this does not cover

Replay sees a capped diff and the head text of added files only, so a check
that needs the full text of a modified file fails open here and may do
better live. The full-pipeline replay gives modified files a blank base of
the recorded length, and runs on the keyless routes only, while production
also tries keyed cloud tiers first: its model answers come from whichever
free model the gateway serves at the time, recorded in the cache. About half the DAMAGING set is `semantic`. GOOD is a sample,
so a false-positive rate of 0 of 103 still allows a few in a thousand.
