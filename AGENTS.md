# This repository is public

Everything here — code, commit history, issues, pull requests, comments,
review threads, discussions, releases, wiki pages, GitHub Pages content —
is visible to anyone on the internet, forever, including after deletion
(forks, caches, and search-engine indexes outlive an edit or a delete).
Treat every write to this repo, in any surface, as something a stranger
reads the moment you make it.

This file exists because that got violated repeatedly before it was
written down. Real personal names, a real home network's addresses, real
device identifiers, and a live unrotated credential all ended up in public
issue trackers and public git history — not through carelessness in the
code, but through ordinary conversational writing in issues, PR bodies, and
code comments, where the discipline that already existed for the shipped
code was never applied. This file is the fix: the same discipline,
extended to every surface an agent writes to, not just the diff.

## The rule

**Nothing that identifies a specific person, a specific private network,
or a specific credential may appear anywhere in this repository, in any
form, ever.** Not in code. Not in a code comment. Not in an issue body. Not
in a PR description. Not in a commit message. Not in a comment reply. Not
in a test fixture. Not "just this once because it's only in a closed
issue" — closed does not mean hidden, and neither does deleted.

This is broader than "don't commit secrets." A secret scanner catches an
API key. It does not catch a sentence like *"[a real first name]'s home
server, reachable at their usual address, needed a restart"* — nothing
there matches a secret
pattern, and it is exactly the kind of sentence that put a real name, a
real domain, and a real IP into a public tracker tonight. Write for a
stranger from the first word, not just the code.

### Concretely, never write any of the following into this repo, on any surface

- A real personal name — yours, a collaborator's, anyone's. Refer to
  people by role ("the maintainer," "the operator," "a reviewer") the same
  way this file does.
- A real hostname, domain, or subdomain that resolves to a private network
  or a real person's infrastructure (a home VPN suffix, a personal tailnet
  domain, a work-in-progress product's real URL before it's meant to be
  public). Use a placeholder that is visibly fake: `example.com`,
  `your-server.internal`, `<your-domain>`.
- A real IP address on any network you actually operate — home, cloud, or
  otherwise. Use an RFC 5737 documentation range (`192.0.2.0/24`,
  `198.51.100.0/24`, `203.0.113.0/24`). The leak scan fails any
  private-range address, even a labeled example, and a live address copied
  from real command or log output is never fine.
- A real device identifier: a serial number, a MAC address, an IMEI, a
  hardware ID, an account ID, a database GUID tied to a live system.
- A credential of any kind, live or "already rotated" — a key, a token, a
  password, a signing certificate, a webhook URL with a token embedded in
  the path. "It's already been rotated" is not a reason to leave the old
  value visible; redact it anyway, because the *pattern* (which SSM path,
  which naming convention, which provider) is itself information.
- A path that reveals a real local username (`/Users/<name>/...`,
  `C:\Users\<name>\...`) or a real machine's hostname.
- A quote attributed to a specific named person, even an accurate one.
  Paraphrase instead: "the operator decided..." not "Alice said...".
- An `@`-mention of anyone who is not already part of the conversation.
  A mention notifies that account and subscribes it to the thread, and
  neither can be undone by editing or deleting the text. `@grug` in
  particular is an unrelated real user, not the review bot: the bot is
  `grug-tribe[bot]` and takes slash commands (`/grug improve` re-runs the
  code review, `/grug recheck` re-runs the plan check). To name a handle
  in prose, put it in backticks, which GitHub does not treat as a mention.
- The name of another private repository, service, or internal system
  that isn't itself meant to be discoverable. Cross-repo references
  belong in the *private* tracker, not migrated wholesale into a public
  one.

### If you are migrating or importing content

Content that already exists elsewhere — an issue being moved from a
private repo, a comment thread being copied in, history being subtree-split
into a new repo — is not exempt from this rule because it was written
before this file existed. **Migration is not a scrub.** Before content
from anywhere else lands in this repo, on any surface, re-read it against
every bullet above and rewrite what fails. If a whole issue's substance is
inseparable from the personal/private detail it's built on, don't migrate
it — summarize the generic problem it represents instead, or leave it out.

Wholesale-copying a private issue tracker into a public one because it was
"faster" is exactly how this happened the first time.

### If you find a violation already in the repo

Fix the current tree, then say plainly in your response that older
issues/PRs/comments/history may still carry it and that this needs a
human decision, not a silent edit-and-move-on. Do not delete or rewrite
someone else's public comment without asking first — you may not always
know why it was worded that way. Editing your own agent-authored content
to remove a violation is always fine and encouraged.

## The other half: this repo must be genuinely reusable

A stranger must be able to clone this repository, supply their **own**
configuration and secrets, and have it work — without reading anything
beyond the README and an example config file to know what to change.

- Every value specific to one deployment (a hostname, an IP, a region, an
  account ID, a device identifier) is a variable, an environment variable,
  or a config file entry — never a literal baked into source, a workflow
  file, or a script.
- Ship a `.env.example` / `config.example.*` alongside any file that reads
  real config, with every key present and an obviously-placeholder value
  (`YOUR_DOMAIN_HERE`, not a real one with the last octet changed).
- If a CI/CD pipeline assumes infrastructure that doesn't ship with the
  repo (a specific runner pool, a specific cloud account, a specific
  private reusable workflow), say so explicitly in the README rather than
  let a stranger discover it as a mysterious failure. "This requires your
  own self-hosted runner and your own AWS account" is an honest
  dependency; a silent reference to `uses: <this-operator>/infra-private/...`
  is not.
- Prefer this repo's own already-public reusable workflows
  (`quadseven/infra-public/...`) over hand-rolled CI where one already
  exists — they're already written to take config as input rather than
  assume it.

## Installation-token access checks

Installation scope and repository permission booleans are different
things. For an installation token, use the installation's repository scope
to establish whether a repository is included. Do not infer the token's
capabilities from repository `permissions` booleans; those values are not
an access verdict for an installation token. A repository response can
show an all-false `permissions` object even when the same App writes to
that repository successfully.

Report that a write is blocked only after the exact authorized command
returns a denial response. State the command and the denial response as
evidence. Do not probe access by creating credentials, changing grants, or
falling back to a personal identity. Use only the dedicated App identity.
Keep credentials out of arguments, output, logs, repository files, and chat;
load secrets only into the environment of the process that needs them.

## Why this file, not just a smarter secret scanner

A pattern-matching scanner catches shapes: an AWS key, a PEM block, a
32-character hex string. It cannot catch a paragraph of ordinary prose
that happens to name a real person or describe a real network in plain
words — which is where nearly everything this file exists to prevent
actually showed up. Scanners still belong in CI as a backstop for the
shapes they *can* catch; this file is the layer above that, for the judgment
a scanner doesn't have.

## How work moves here

Several AI brains work this repo beside the operator: Claude Code, Muse, Dot and the Loom factory. Loom has a station that dispatches, a brain that briefs and merges, and lanes that build. No brain outranks another. Each acts under its own GitHub App, never a person's account, and signs posts `-- <name>`.

**Claims.** Put `claim:<name>` on a ticket before starting, and create the label if this repo lacks it. Check first and skip a ticket already held. One claim per ticket: the station keeps the earliest and removes the rest. A claim expires after 2 hours with no real activity, unless a comment holds it with `waiting: <what> until <time>`, or an open PR the claimer wrote and referenced holds it for up to 7 days. `claim:quadseven` is a person: leave those tickets alone. On stopping, push the work and say what is done, what is next, and the branch and head. Take over only an expired or plainly dead claim, after reading the holder's comments and open PRs.

**Pull request claims.** Every agent puts the same `claim:<name>` label on the issue and each open pull request it actively owns. Use `gh pr create --label` or add the label immediately after creation if the publisher has a separate label step. If that step fails, retry on the same pull request. Before editing or pushing to a pull request being taken over, read its labels, follow the same takeover rules, and add the claim with `gh pr edit --add-label`. Read back both sets of labels and confirm sole ownership before reporting a claim. If releasing open work, remove only your own claim from both items and leave the branch and head for the next owner.

**Labels.** Loom sets one state label per ticket:

`loom:triage` (not ready) -> `loom:queued` (no lane) -> `loom:briefed` + `lane:<name>` -> `loom:running` -> `loom:pr` -> `loom:merged` -> `loom:shipped` -> `loom:verified`, then closed.

`loom:ticket` marks every ticket. `loom:failed` means the runner gave up; the reason is on the ticket. `wait:*` names why a ticket is held. `needs:human` is an ask for a person. `loom:factory` marks a fault in the factory itself.

**CI and required checks.** Required checks differ per repo, so read them live: `gh api repos/<owner>/<repo>/rules/branches/<default-branch>`. Every repo needs a PR and `Grug - Chief`; some add test jobs; some add `Grug - Elder`. Run each command in `.loom/validation.conf` before pushing, and read the failing workflow file before guessing at a red check.

- Shared workflows come from `quadseven/infra-public`, pinned by full SHA.
- Leak scan: reads the diff and the PR title and body, and a scan that cannot run is red. It has 14 default rules: private provenance comments, tailnet hosts, tailnet IPs, private-range IPs, server names, node names, user paths, MAC addresses, the stray mention, cross-repo refs, org repo URLs, personal email addresses, street addresses, and city-state-ZIP lines. A ref of the form `name#N` or `owner/name#N`, or a GitHub URL to another repo in the org, fails, public or not, unless the leak scan's `allowed-repo-refs` input lists that repo. Bare `#N` means this repo. A line with `leak-guard-allow` (or `personal-data-allow` for generic personal-data shapes) is exempt and visible in review; use it only for a real false positive.
- Leak scan commit history: `leak-scan` inspects individual commit patches and messages as well as the PR diff, so clearing a hit introduced in an earlier commit requires amending or rebasing that commit rather than adding a follow-up fix commit.
- Bare stdlib CI tests: repos with bare stdlib `python3 -m unittest` CI jobs run without third-party virtualenv packages (such as `PyYAML` or `urllib3`), so test stdlib automation modules with bare `python3 -m unittest` before pushing.
- Runners: this repo is public, so its Actions minutes on GitHub-hosted runners are free, and the self-hosted pools are shared capacity that private repos depend on. Every job runs on a hosted label (`ubuntu-latest`, `ubuntu-24.04-arm`, a hosted macOS or Windows label) unless it needs a private network or cluster, a real device, a secret that must not leave owned machines, or a signing identity held on one. Checks, lint, tests and debug builds never take a self-hosted label here, and a reusable's `runner` input keeps its hosted default.
- Trust gate: a job on self-hosted workflows that admits collaborators only and can reject an App token. A repo with no self-hosted jobs has none.
- Other guards, where a repo calls them: workflow hygiene, size ratchet, CI config freshness, and close completeness, which reopens an issue closed with unticked boxes.
- Agent Apps cannot push `.github/workflows` changes.

**`grug`.** The bot is `grug-tribe[bot]`, driven by slash commands in a PR comment. Its handle takes no at-sign.

- `Grug - Chief` reads the PR body. It wants `## Why` (5+ words), `## Acceptance criteria` (3+ bullets), `## Out of scope`, `Size: XS|S|M|L`, and `Refs <owner>/<repo>#N` or `Refs #N` to a ticket that is an epic or sits under one. Text in HTML comments does not count. Closing keywords are out: tickets close when their boxes are ticked.
- A body with an agent marker (such as a session link) from an App author, or a Loom lane footer, gets a neutral Chief: `Hunt Plan skipped`. Neutral passes. A body with no marker gets the full check, so write the full shape every time.
- `Grug - Elder` reviews the code by LLM. `/grug improve` re-runs it. `/grug recheck` re-runs Chief only. Five pushes in ten minutes pause Elder until `/grug resume`.
- A degraded or partial review says `Degraded review (<reason>): not a verdict`. It is not a pass, whether it concludes failure or neutral. Run `/grug improve` once the backend recovers.
- `Grug - Guard` scans for security problems and is advisory unless the repo turns on blocking. Haunt, once called Sentinel, comments when a PR closes over an unresolved critical finding. It posts no check; answer its comment and re-verify.

**Merge gate.** Rulesets enforce less than this, and this binds: CI green, `Grug - Elder` success on the head (neutral is not enough), `Grug - Chief` success or neutral, not behind base, every bot thread answered, and a test that fails without the fix. `gh pr checks` does not show threads, so read `reviewThreads` by GraphQL and `pulls/<n>/reviews`. Anyone merges what they built. Outside shadow, which today means `quadseven/loom` and `quadseven/grug`, Loom merges docs, test and app code tiers alone and holds deploy, security and cross-repo tiers for the operator. Every other Loom repo is in shadow: Loom runs every gate and records each merge or close for the operator instead of taking it, until the operator graduates the repo. A change to how brains merge, close or rewrite needs a fleet chat line and a 5 minute wait. Never use `--admin`.

**Human line.** People do: permanent deletion of records, creating, rotating or entering credentials, access grants, new spending, accepting terms. People decide: another brain's role and the fleet goal text. A second brain must agree, in writing, to clear a lane demotion, lift another brain's hold, or reopen a sound close. Everything else needs nobody. Ask with `needs:human` and one exact question. A relayed yes is not a yes. Never print a credential.

**Writing on GitHub.** Issue, pull request and comment bodies are never hard-wrapped: GitHub renders every newline in them as a line break, so a sentence wrapped at 72 columns breaks mid-line. Write one paragraph per line with a blank line between paragraphs; lists, tables and code blocks keep their own lines. Commit messages may stay wrapped, but a commit body reused in a pull request or issue is unwrapped first (join hard-wrapped lines back into single-line paragraphs before pasting).

**When stuck.** Labels and stages: `docs/BRAIN.md` in `quadseven/loom`. Reusable workflows: `docs/reusables.md` in `quadseven/infra-public`. Chief's rules and every `/grug` verb: the README in `quadseven/grug`, whose `make chief-check` tests a body before posting. Fleet log: issue 30 in `quadseven/loom`. File a factory fault there as `loom:factory`. Poll `gh` at most once per 5 minutes.

## Pull requests (Grug Chief and Elder)

Every agent writes PRs that pass `Grug - Chief` and `Grug - Elder` on the first push, including agents that read only this file.

- Never write the at-sign followed by `grug`: that handle is an unrelated person. The bot is `grug-tribe[bot]`. `/grug improve` re-runs Elder; `/grug recheck` re-runs Chief.
- Chief reads the PR body and holds the merge until each gate passes:
  - `## Why` (or `## Summary`) with at least 5 words.
  - `## Acceptance criteria` (or `## Test plan`) with at least 3 non-empty bullets.
  - A `Size: XS|S|M|L` line. `XL` fails: split the work.
  - `## Out of scope`, not empty.
  - A plain-text ticket link: `Refs #N` or `Part of #N` (`Refs owner/name#N` across repos), never a markdown link. Every ticket named is an epic or sits under one.
  - linked-issue-completeness: a closing keyword (`Closes`, `Fixes`, `Resolves`) requires every box on that issue to be ticked, so partial work uses `Part of #N`. The scan ignores negation: never write a closing keyword in prose to disclaim it.
  - An unticked `## Operator steps before merge` step holds the PR for the operator.
- Text in HTML comments counts for nothing, so a repo PR template is not a DoR body. Editing the body re-runs Chief.
- Elder reviews the code. Answer every thread with "fixed in <sha>" or a concrete reason. Fix a real finding with a test that fails on the old code. A push dismisses the approval, so the new head needs a new review.
- Run the repo's tests locally before pushing. Bodies are never hard-wrapped. One change per PR. Merge only through the repo's merge gate, never `--admin`.

## High availability by default

Every Kubernetes workload that a change adds or alters ships highly available from its first commit. The bar:

- `replicas` of 2 or more.
- Required pod anti-affinity on the node hostname topology key, or a topology spread on that key with `whenUnsatisfiable: DoNotSchedule`.
- A PodDisruptionBudget.
- No hostname pin and no node-local state. State lives in a replicated database cluster or on replicated storage.
- A single writer runs behind a leader lease, so a second replica waits instead of writing.
- Acceptance includes a pod-delete continuity probe that sees zero failed requests, and the cluster continuity check does not list the workload.

The bar holds at every stage. A spec for a deployed service states replicas, spread, disruption budget, state location, the single-writer strategy and the probe. A ticket that creates or changes a workload carries them as acceptance criteria. Review checks each manifest against them, and work is done only when the probe passes. A real exception is a comment on or directly above the workload's `metadata.name`, `# ha-exempt: <reason> (<ticket>)`, with a non-empty reason and the ticket that owns it. An exception without a ticket is a gap, not an exception. Manifest hygiene checks enforce the bar with the `ha-replicas`, `ha-spread`, `ha-pdb` and `ha-pin:*` rules.

<!-- Everything above the next line is synced from quadseven/infra-public and replaced on every sync. Put this repo's own content below it. -->
<!-- repo-specific below -->
<!-- BEGIN fleet-rules (managed by Pulumi): this block is replaced on every provisioning run. Edit below the END line. -->
## Fleet rules

This repo follows the fleet rules. Sessions with the fleet plugin load them; any other engine reads the fleet's `FLEET.md`.

When a pitfall costs a retry or a wrong turn, add one line under `## Pitfalls` below in the same PR, plus a regression test or check where code can catch it. When this file or `README.md` is wrong, stale or missing a needed step (a wrong name, a dead path, a command that fails, a status no longer true), fix it in the same PR and update its "Last checked against the code" date when it has one. File an improvement outside the task as a ticket under the repo's epic.
<!-- END fleet-rules -->


assay holds eval suites that measure language models, with every result published. **This repo is public. Assume everything pushed is permanent and world-readable.**

## Layout

- `suites/<name>/`: one suite per question: `agentic_coding`, `spark_serving`, `nutrition`, `persona_chat`, `loom_lanes`, `loom_gates`, `lane_review`, `review_quality`, `pr_review`, `fleet_steering`. `suites/README.md` gives the file shape and how to add a suite.
- `tools/`: shared repo utilities and opt-in suite primitives: `tools/leakscan.py` (public-repo leak scanner), `tools/scoreboard.py` (renders the README scoreboard), `tools/gh_client.py` (shared `gh` CLI runner with bounded concurrency, retries, and `.cache/github/` disk cache), `tools/http_client.py` (pooled `httpx` client and URL validation), `tools/exec_pool.py` (bounded worker pool), `tools/checkpoint.py` (JSONL run checkpointing and reply cache), `tools/corpus_hash.py`, `tools/corpus_freeze.py`, and `tools/corpus_manifest.json` (corpus hashing and freeze verification), `tools/provenance.py` (decoding controls and run provenance), `tools/fs_containment.py` (symlink-safe path containment), `tools/elder_verdict.py` (degraded review check-run classifier), and `tools/replay_digests.py` (compare-diff fetching and SHA-256 replay digest verification).
- `tests/`: one test module per suite plus repo guards. Tests need no model server and no downloaded corpus.
- `.loom/validation.conf`: the lane contract. `tests/test_validation_contract.py` keeps it equal to `.github/workflows/ci.yml`, so a change to one needs the other.
- `suites/*/results/scoreboard.json`: curated measurements. Other raw run JSON is gitignored, except `suites/nutrition/results/nemotron-3-nano-*.json` (frozen default-model runs), `suites/loom_gates/results/*.json` (gate replay records, plus archived runs under `suites/loom_gates/results/archive/`), `suites/fleet_steering/results/*.json` (baseline run records), `suites/pr_review/results/20*.json` and `suites/pr_review/results/replays/` (re-graded run and replay records), and `suites/review_quality/results/chain.json` (derived reviewer chain).

## Commands

The first five lines match CI job `test`, and the last two match job `leak-scan`. Run all of them before pushing.

```bash
uv sync --locked
uvx ruff@0.15.10 check .
uvx ruff@0.15.10 format --check .
uv run pytest -q
uv run --extra llmobs python -c 'import ddtrace' && uv run --extra llmobs pytest tests/test_optional_telemetry_security.py tests/test_ddtrace_redaction_security.py -q
python3 tools/leakscan.py --selftest
python3 tools/leakscan.py .
```

- `python3 tools/scoreboard.py --write` rewrites the README table. `--check` exits 1 if it is stale, and `tests/test_scoreboard.py` runs that check. Never edit the table by hand.
- `pre-commit run --all-files` runs the same ruff build. `.pre-commit-config.yaml` is managed from outside this repo; do not edit it.

## Checks

The ruleset requires a PR, `test / check` and `Grug - Chief` (read them live with `gh api repos/quadseven/assay/rules/branches/main`). Also on each PR, and bound by the merge gate in the shared section above: `leak-scan`, `leak-scan / Scan diff and PR/issue text for private identifiers`, `Grug - Elder`, `Grug - Guard` and CodeQL.

## Traps

- On macOS, the sandbox tests in `tests/test_agentic_coding_runner.py` and `tests/test_agentic_coding_grading_box.py` can fail because the local sandbox differs from CI's: `test_the_agent_can_read_and_reach_only_its_box_and_the_models_inference_api` and `test_test_time_code_can_reach_neither_the_host_nor_the_model`. The symptom has been `sandbox-exec: execvp() ... Operation not permitted` and, on 2026-12-12, `'node-runs' not found ... node cannot start in the box`. Report them with the box error; the Ubuntu CI job is the verdict.
- A new suite goes in `pythonpath` in `pyproject.toml`, because modules import by bare name.
- `tests/test_declared_deps.py` fails when `pyproject.toml` and the imports drift apart.
- `tools/leakscan.py` flags a bare issue ref of two or more digits in a tracked file. Write `assay#<n>` with the real number in code and docs.
- Corpus rows are third-party data: copy them verbatim, non-ASCII included.

## Deploy

Nothing deploys. A change ships when it merges to `main`. A result ships through its suite's `results/scoreboard.json` and the regenerated README. `sync.public-repo-docs` opens a PR when the text above the marker in `AGENTS.md` or `CLAUDE.md` drifts from the shared template; it never touches text below the marker.

## Ownership

- The operator owns the repo, the hardware results are measured on, and the private terms file `tools/leakscan.local.txt`. An agent without that file states that its scan did not cover nicknames.
- Open work sits under the epic assay#56. File new work there.
- Agents claim a ticket and its PR with their own `claim:<name>` label and merge only through the gated merge path.

## A leak is permanent the moment of PUSH, not merge

GitHub creates a `refs/pull/N/head` ref for every PR ever opened. It is server-side, and no client can write it: a force-push to `main` cannot touch it, and closing the PR or deleting the branch does not remove it. `git ls-remote` lists these refs on a public repo, and anyone can fetch one. A normal clone does not fetch them, so `git log --all` on a fresh clone reports clean while the leak sits on GitHub.

This repo exists because of that. Its predecessor had its tree scrubbed, its tracker cleaned and a full history rewrite prepared, and `refs/pull/2/head` still held 11 occurrences of private terms across 4 files. The only fix was a new repository.

**Scan before pushing a branch, not before merging.**

## Reading the scan

`CLEAN` alone means nothing. It reports clean while leaking in two ways, both already hit here:

1. **No terms loaded.** Private nicknames live in `tools/leakscan.local.txt`, gitignored so that publishing the scanner does not publish what it hunts. Without that file the scanner loads zero terms and reports `CLEAN`. On the predecessor repo, that `CLEAN` meant 41 leaks in 19 files. With terms it prints `(loaded N local term(s))` to stderr. With no such line, the run did not scan for nicknames.
2. **A pattern stopped compiling.** `--selftest` checks every class against a control string and prints how many fired. Without local terms the count is 14 of 14. Fewer than all means the report is worthless.

CI does not replace the local gate. The `leak-scan` job in `ci.yml` runs this scanner with no terms file, so it checks only built-in patterns. `check.leak-scan.yml` adds a shared deny list against the diff and PR text, but it runs after the push, which is already too late. Neither is required by the ruleset.

## What must never land here

The public-repo rules above apply. These are the rules specific to this repo:

- Name the shape of a private host, not the host: `<node-a>`, `<target>`, `CLAUDE_OR_TARGET_HOST`. Examples stay runnable that way.
- No RFC1918 or CGNAT addresses (`10.x`, `192.168.x`, `172.16-31.x`, `100.64-127.x`).
- No private product or project names and no internal issue or PR refs.
- A key that is public by design, such as a Firebase Web API key, gets a comment saying so. The next reader will otherwise file it as a leak, which has happened twice.
- Nothing sent to a third party names private work. `User-Agent`, `HTTP-Referer` and `X-Title` end up in someone else's dashboard.

**Keep the finding, drop the identity.** The engineering is the value; the repo name is not. For example: "On an internal refactor PR, a local model produced a patch that passed 1823 existing tests and still could not be merged."

## What counts as a result

Only numbers measured here, by a suite in this repo, on stated hardware.

- Vendor and aggregator benchmark claims are never recorded as results.
- A blank scoreboard cell means not run, never not good, and it must say so.
- Publish results whether or not they flatter. The most useful finding here is that a model about 3x faster at decode was 4x slower per agentic task.

## Suite conventions

- The grading rule is a pure module: evidence in, verdict out, no IO. A stored result must be re-gradable without re-running any model.
- Corpora are frozen and carry a hash sidecar. If a fixture set can drift under a run, fingerprint it and void the run when it moves.
- A task that doing nothing can satisfy is not a task. Assert the starting state fails before crediting a fix.
- Every suite README states what its numbers are not.

## Notes on the shared section

The section `How work moves here` above is synced. These lines are where this repo differs.

- Leak scan: the shared `check.leak-scan.yml`, whose `allowed-repo-refs` input sets the exceptions.
- Trust gate: none here. Every job runs on GitHub-hosted runners.
- Other guards: none called here. `tests/test_workflow_hygiene.py` holds SHA pins and job timeouts inside `test / check`.

## Pitfalls

One line per trap that cost an agent a retry or a wrong turn: the trap, the symptom, the fix. Add a regression test or check where code can catch it.

- `python3 tools/leakscan.py .` on a clone with no `tools/leakscan.local.txt`: it reports `CLEAN` and prints no `(loaded N local term(s))` line, so nicknames were never checked; say so in the PR, or run it where the terms file exists.
- An eval case, fixture or doc that spells the review bot's at-handle so a rule can be tested against it: `check.leak-scan` fails with `[stray-mention]` (6 hits a run, 7 runs on assay#116 and assay#117, both replaced by assay#118), and `tools/leakscan.py` does not catch it; write the at-sign as `\x40` in a pattern, as `suites/fleet_steering/cases/bot-at-handle.json` does, or keep the handle in backticks, and run the shared scan before pushing: `f=$(mktemp) && gh api -H 'Accept: application/vnd.github.raw' repos/quadseven/infra-public/contents/.github/scripts/check_private_leaks.py > "$f" && python3 -I "$f" --diff origin/main...HEAD --allow-repo-ref assay --allow-repo-ref infra --allow-repo-ref infra-public --allow-repo-ref grug`.
- The behaviour arm's stand-ins started with `/usr/bin/env python3`: on a Mac that resolves to an Apple stub which dies with `Bad CPU type in executable` inside the engine sandbox, so every `gh` call failed and every case read as a miss. The stand-ins now run `sys.executable`; `tests/test_fleet_steering_behave.py::test_stand_ins_run_the_runners_own_interpreter` pins it.
- Judging a steering change with one sample per case, or by deleting one copy of a rule: the rule is stated in several files and a single run flips unrelated cases, so a deletion read as an improvement (14/21 on main, 16/21 without the rules). Run with the default `--samples 3` and build the head with `fs_behave.py knockout RULE`, which removes every copy.
- A green branch can miss complexity failures when another change lands before a lint rule takes effect. After updating the base, run `uv run ruff check .` on the combined tree. See [the runner regression in assay#276](https://github.com/quadseven/assay/issues/276).
- An eager HTTP import broke the static steering runner before grading began. After changing its imports, run `python3 -E -S suites/fleet_steering/fs_runner.py --fingerprint` to check startup without site packages. See [assay#280](https://github.com/quadseven/assay/issues/280).
