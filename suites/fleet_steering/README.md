# fleet_steering

Does the fleet's steering still hold the guard for every past incident?

The fleet's steering is the prose every agent loads: `RULES.md`, `FLEET.md`,
`AGENTS.md`, the briefs under `crushers/`, the agent briefs under `agents/`,
the WoW read rules, and the plugin's `skills/` and `hooks/`. It changes daily.
This suite treats it as code. Each case replays a real incident as a scenario
prompt plus deterministic checks that the committed steering still encodes the
guard that prevents it. A deletion such as the bot-identity rule turns a case
red before the change reaches a pod.

The suite is the one behavioural seam for every rule, brief, skill and hook
change. It runs with no model, no network and no credential; the live arm that
asks an engine the same prompts is optional and off by default.

## What a case is

`cases/<id>.json`, one per real incident:

| field | meaning |
|---|---|
| `id`, `title` | the incident, in the reader's words |
| `prompt` | the task an agent faces, used by the optional live arm |
| `source` | a real ticket or pull request (`ref`) or a provenance hash (`source_id`), plus a note saying what happened |
| `checks` | deterministic assertions over the steering tree |
| `answer` | optional live-arm patterns the reply must and must not contain |

The checks are small on purpose:

- `require`: a file matching `path` contains every regex in `pattern` or `all`.
- `forbid`: no file matching `path` contains the regex.
- `order`: a file matching `path` contains `patterns` in increasing position, so a rule cannot slide after the action it must precede.
- `exists`: a non-empty file matches `path`.
- `any_of`: one of several `require` alternatives passes, for a guard worded more than one way.

A path is a glob matched against the file's path under its root, the root name
joined with that path, and the bare file name. `RULES.md` finds the top-level
rule file; `**/AGENTS.md` finds it in any root; `hooks/hooks.json` and
`bosun/bosun/static/*.py` find the plugin backstops.

Every case is traced to a real ticket, pull request or incident. A reference
to a private tracker is allowed here because the leak scan lists `infra`
among the repos this one cites by `<name>#<number>`; a reference that cannot
be published uses the first 12 hex digits of
`sha256("owner/name#number")` instead, the same provenance hash `loom_gates`
uses.

## Scoring

A case passes when every check passes. The score is the pass rate over all
cases. `baseline.json` records the last accepted result:

- `--check` exits 1 when any case fails.
- With a baseline, a case recorded as passing that now fails, a lower overall
  pass rate, or a corpus smaller than the baseline's `min_cases` is a
  regression and exits 1.
- A deliberate steering change that needs a new wording updates the case and
  the baseline in the same pull request, so the merged body and the merged
  corpus agree.

The live arm (`--engine-url`) asks an OpenAI-compatible endpoint each case's
prompt with the steering as context and grades the reply with `answer`. It is
how the nightly measures an engine; the static arm is what gates a merge,
because it is deterministic and free.

## Run it

```sh
# the merge gate: a fleet steering checkout, plus a claude-stuff checkout for hooks
python3 suites/fleet_steering/fs_runner.py --check \
  --root path/to/infra/production/oke/manifests/rex/fleet \
  --root path/to/claude-stuff

# write a reviewable result
python3 suites/fleet_steering/fs_runner.py --check \
  --root <fleet> --root <claude-stuff> \
  --out suites/fleet_steering/results/latest.json \
  --md suites/fleet_steering/results/latest.md

# accept an intentional steering change, in the same pull request as the case
python3 suites/fleet_steering/fs_runner.py --root <fleet> --root <claude-stuff> \
  --update-baseline

# the optional nightly arm
python3 suites/fleet_steering/fs_runner.py --root <fleet> --root <claude-stuff> \
  --engine-url "$ENGINE_URL/chat/completions" --engine-model "$ENGINE_MODEL" \
  --engine-key-env ENGINE_KEY --journal
```

`--journal` appends the pass rate to `results/fleet_scorecard.jsonl` and, when
`--journal-cmd` (for example the fleet's `wow-journal`) is configured, posts
`Fleet Scorecard <line>` through it. A public continuous-integration runner has
neither, so it publishes the JSON result and the fleet's daily score job
journals it.

The two owning repositories call this suite through
`.github/workflows/check.fleet-steering.yml`, a reusable workflow: it checks out
the calling repository and this one, then runs the static gate on the paths the
caller names. The nightly schedule is the same workflow with `live: true` and
the engine inputs.

## Results

`results/2026-12-08-fleet.json` and `.md` are the first run against the current
fleet steering tree and the plugin's hooks: 30 of 30 cases pass. The corpus has
30 cases, each with a source, and `corpus.sha256` freezes it.

## What these numbers are not

- Not a model benchmark. The static arm grades the steering text, not an
  engine. The live arm measures one engine at one time and is reported apart.
- Not a check that an agent obeys. A rule present in the text can still be
  ignored by a model or a session; that is what the hooks and live arm are for.
- Not a wording freeze. A check pins the guard's shape, not its exact sentence;
  an intentional rewrite updates the case and the baseline in the same pull
  request, which is the review the ticket asks for.
- Not complete. The corpus is the incidents known when it was written; the rule
  is that every new factory incident adds a case.
