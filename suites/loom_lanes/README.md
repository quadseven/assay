# loom_lanes

How does each Loom lane's model do on **real Loom tickets**?

Loom runs its tickets on many lanes, each lane on a different model, and
chooses among them by a hand-written order. None of those models had a
measurement on Loom's own work, although every lane already leaves a full
record on GitHub. This suite reads that record. It runs no model: the
"corpus" is the work Loom did in the window.

## What it reads

All of it is text Loom writes itself, with fixed wording:

- **The lane pull request.** Its head branch starts with `loom/`, and its
  body ends with a footer naming the ticket, the lane and the model:

  ```
  Loom ticket <owner>.<repo>-<n>, lane codex, model gpt-6-luna.
  Refs <owner>/<repo>#<n>
  ```

  A pull request on a `loom/` branch with no footer was written by hand and
  is not counted.

- **The ticket's comments.** The station records every run:

  ```
  Claimed for lane codex-2 (body sha256 0123456789ab)
  Lane codex-2 opened a pull request: https://github.com/owner/repo/pull/7
  Lane codex-2 pushed fixes to a pull request: https://github.com/owner/repo/pull/7
  Lane codex-2 failed: agent exited 1
  ```

  Comments name the lane *slot* (`codex-2`); slots are folded into their
  lane (`codex`), because a slot is parallelism, not a different model.

- **The review bot's inline comments** on each lane pull request. Each
  finding opens with a severity line (`high | _general_ | ...`); the bot's
  own replies ("Fixed in ...") are not findings.

## What it reports

One row per lane and model, over the window:

| Field | Meaning |
|---|---|
| tickets taken | distinct tickets the lane claimed in the window |
| PRs | lane pull requests opened in the window |
| merged, no fix round | of ticket-linked pull requests opened and merged in the window (`merged_with_ticket`), how many needed no fix round; unlinked merges (`merged_unlinked`) are counted in `merged` and shown separately |
| fix rounds / merged | each `pushed fixes` on a ticket-linked pull request opened and merged in the window, divided by `merged_with_ticket` (`None` when `merged_with_ticket` is `0`) so omitted tickets do not deflate the rate |
| failures | `Lane ... failed:` comments in the window, by class (below) |
| claim to PR | median minutes from the lane's last claim to its `opened` comment |
| findings / PR (high) | review-bot findings per pull request opened; high and critical in brackets |

Failure classes, first match wins: `stopped` (stopped by the brain or
operator), `timeout` (`agent exited 124`, the runner's timeout), `agent_exit`
(any other exit), `no_commit`, `brief_or_config` (the brief, the model or the
repo was refused before the agent ran), `git_or_github` (clone, commit, push
or pull request creation), `unrecorded`, and `other`. A reason nobody has
classified yet lands in `other`, so it shows up as a count instead of being
filed somewhere it does not belong.

**Which model a failure belongs to.** A failed run leaves no footer. Its
model is read, in order, from: the lane's pull request for the same ticket,
the ticket's own `Model:` line, the one model the lane used on every pull
request in the window, and otherwise `unknown`. Without the later steps a lane
that failed everything -- the case most worth seeing -- would have no row.

## Private repos

A private repo contributes **counts only**. The published
`results/scoreboard.json` names the public repos it read and says how many
private ones it read, nothing more: no repo name, no title, body, branch or
failure reason from a private repo, and no pull request reference. Failure
reasons are never published as text from any repo, only as their class.
`tests/test_loom_lanes.py` enforces this.

The raw collection (`results/collected-<date>.json`) does hold text from
every repo, private ones included, so a run can be re-scored later; it is
gitignored and never published.

## Run it

Needs an authenticated GitHub CLI (`gh auth status`) that can read every repo
named.

```bash
cd suites/loom_lanes
uv run python lanes_collect.py --repo <owner>/<repo-a> --repo <owner>/<repo-b> \
  --allow-cross-repo <owner>/<repo-c> --days 7 \
  --trusted-author <station-login> --out results/scoreboard.json
uv run python ../../tools/scoreboard.py --write     # regenerate the README table

# re-score and verify a saved collection offline (reuses saved trusted_authors and bot)
uv run python lanes_collect.py --rescore results/collected-<date>.json
uv run python lanes_collect.py --rescore results/collected-<date>.json --verify

# override saved trusted_authors, bot, or disable author filtering during --rescore
uv run python lanes_collect.py --rescore results/collected-<date>.json --trusted-author <station-login> --out results/scoreboard.json
uv run python lanes_collect.py --rescore results/collected-<date>.json --all-authors --out results/scoreboard.json
```

`--allow-cross-repo` (repeatable, `OWNER/NAME`) allowlists additional
repositories for cross-repo ticket lookups. Missing referenced tickets are read
only from repositories listed in `--repo` or `--allow-cross-repo`; references
to unallowlisted repositories are skipped with a count-only warning on `stderr`
advising `--allow-cross-repo`. Fresh runs persist `allowed_cross_repos` and
per-repo omission provenance (`unallowlisted`, `visibility_failed`,
`fetch_failed`) in gitignored `results/collected-<date>.json` so `--rescore`
reproduces the exact provenance. When an allowlisted cross-repo or a
referenced cross-repo ticket cannot be loaded, the collector prints a warning
to `stderr` and continues. Published `results/scoreboard.json` records only
aggregate omission counts in `dropped_cross_repo_tickets` (`total`,
`unallowlisted`, `visibility_failed`, `fetch_failed`) and never names
unallowlisted or private repositories; when `total` is non-zero, the rendered
scoreboard appends a count-only omission note. Every `--repo` and
`--allow-cross-repo` value must be a valid `owner/name` repository slug;
invalid slugs are rejected. `--out` sets the scoreboard output path (default
`results/scoreboard.json` on fresh runs).

Fresh runs persist unfiltered raw inline review comments for scored in-window
pull requests, `trusted_authors`, and the computed `summary` in gitignored
`results/collected-<date>.json`; bot and `--trusted-author` filtering happen at
scoring time in `lanes_score.py`. Running `--rescore` without `--out` or filter
overrides against a snapshot that carries `summary` verifies offline that the
recomputed summary matches the stored one (exiting non-zero with a diff on
`stderr` on mismatch) without overwriting `results/scoreboard.json`. Pass
`--verify` to enforce that check explicitly. Legacy snapshots lacking `summary`
or using flattened review comments remain supported.

`--trusted-author` is the login the station posts as (repeatable). On a public
repo anyone can write a comment that reads like a claim; on fresh runs,
omitting `--trusted-author` counts comments from every author. Fresh runs
persist `trusted_authors` in `results/collected-<date>.json` so `--rescore`
reuses the saved filter by default. During `--rescore`, pass `--all-authors`
to disable filtering or `--trusted-author` to override the saved list; legacy
snapshots lacking `trusted_authors` fall back to all authors with a warning
to `stderr`. Combining `--trusted-author` with `--all-authors` fails.
`--gh-workers` sets concurrent GitHub reads (default `6`). `--bot` names the
review bot's login if it is not the default (and overrides the saved bot during
`--rescore`).

## What these numbers are not

- **Not a controlled comparison.** The brain routes tickets by difficulty and
  by a hand-written order, so each lane gets different work. A row compares a
  lane with its own workload, not with another lane's.
- **Not a quality grade of the merged code.** "Merged with no fix round"
  means the review bot and the brain accepted it, not that it was right.
- **Not a measurement of the model alone.** A lane is a model plus its CLI,
  its sandbox and its subscription limits. `timeout` and `git_or_github`
  failures are often the harness, and are kept apart for that reason.
- **Small N.** A week of one operator's tickets. A lane with three tickets
  has three data points.
- **Comment history is what `gh` returns per ticket.** A ticket with an
  unusually long thread could be cut short; a run on it would then undercount.
