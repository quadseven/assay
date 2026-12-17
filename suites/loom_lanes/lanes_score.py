"""The grading rule for loom_lanes: recorded pull requests and tickets in,
one row per (lane, model) out. Pure -- no IO, no clock, no network -- so a
stored collection can be re-scored later without asking GitHub again.

What it reads, all of it written by Loom itself:

- A lane pull request's body ends with a footer naming its ticket, lane and
  model, followed by the issue it refers to:

      Loom ticket <owner>.<repo>-<n>, lane codex, model gpt-6-luna.
      Refs <owner>/<repo>#<n>

- A ticket's comments record each run. The station writes them with fixed
  wording, so they parse exactly:

      Claimed for lane codex-2 (body sha256 0123456789ab)
      Lane codex-2 opened a pull request: https://github.com/owner/repo/pull/7
      Lane codex-2 pushed fixes to a pull request: https://github.com/owner/repo/pull/7
      Lane codex-2 failed: agent exited 1

  A comment names the lane SLOT (codex-2); the footer names the lane (codex).
  Slots are folded into their lane, because the slot is a parallelism knob,
  not a different model.

- The review bot's inline comments open with a severity line such as
  "<emoji> high | _general_ | `rule`". Replies (the bot's own "Fixed in ...")
  are not findings.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_freeze  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_FIXTURE = HERE / "fixtures" / "collected.json"

_OWNER_RE = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_REPO_NAME_RE = r"[A-Za-z0-9._][A-Za-z0-9._-]*"
REPO_SLUG_RE = re.compile(rf"^{_OWNER_RE}/{_REPO_NAME_RE}$")

FOOTER_RE = re.compile(r"^Loom ticket (\S+), lane ([a-z0-9-]+), model (\S+)\.[ \t]*$", re.M)
REFS_RE = re.compile(rf"^Refs ({_OWNER_RE}/{_REPO_NAME_RE})#([0-9]+)[ \t]*$", re.M)
# owner.repo-N, with an optional -rK when the ticket was re-briefed. Owners
# cannot contain a dot, repos can.
TICKET_ID_RE = re.compile(rf"^({_OWNER_RE})\.([A-Za-z0-9._][A-Za-z0-9._-]*?)-([0-9]+)(?:-r[0-9]+)?$")
CLAIM_RE = re.compile(r"^Claimed for lane ([a-z0-9-]+) \(body sha256 [0-9a-f]{12}\)")
OPENED_RE = re.compile(r"^Lane ([a-z0-9-]+) opened a pull request: (\S+)")
PUSHED_RE = re.compile(r"^Lane ([a-z0-9-]+) pushed fixes to a pull request: (\S+)")
FAILED_RE = re.compile(r"^Lane ([a-z0-9-]+) failed: (.*)$", re.S)
PR_URL_RE = re.compile(rf"github\.com/({_OWNER_RE}/{_REPO_NAME_RE})/pull/([0-9]+)")
MODEL_LINE_RE = re.compile(r"^Model:[ \t]*(\S+)[ \t]*$", re.M)
SEVERITY_RE = re.compile(r"^\W*(critical|high|medium|low|info)\b\s*\|", re.I)
SLOT_RE = re.compile(r"-[0-9]+$")

UNKNOWN_MODEL = "unknown"
HIGH = {"critical", "high"}
OMISSION_REASONS = ("unallowlisted", "visibility_failed", "fetch_failed")

# Failure classes, first match wins. Each pattern is a reason the lane runner
# or the station actually writes; anything else is `other`, so a new reason
# shows up as a count rather than being filed somewhere it does not belong.
FAILURE_CLASSES: list[tuple[str, re.Pattern[str]]] = [
    ("stopped", re.compile(r"^stopped by\b", re.I)),
    # GNU timeout exits 124 when it kills the agent at LOOM_AGENT_TIMEOUT.
    ("timeout", re.compile(r"^agent exited 124\b")),
    ("agent_exit", re.compile(r"^agent exited [0-9]+")),
    ("no_commit", re.compile(r"^agent made no commit\b")),
    (
        "brief_or_config",
        re.compile(
            r"no usable model|is not an? [a-z-]+ model|models only|not in the agy catalog|"
            r"not in LOOM_REPO_OWNERS|is private; lane|^ticket name must|^brief needs|"
            r"^brief Base:|^brief Fix-PR:|^unusable brief"
        ),
    ),
    (
        "git_or_github",
        re.compile(
            r"^clone or branch failed|^push failed|^pr create failed|^could not commit|"
            r"^could not check pull request|^pull request #[0-9]+ is no longer open"
        ),
    ),
    ("unrecorded", re.compile(r"^no reason was recorded")),
]


def is_valid_repo_slug(repo: str) -> bool:
    """Return True when `repo` is a valid GitHub `owner/name` slug."""
    if not isinstance(repo, str) or not REPO_SLUG_RE.fullmatch(repo):
        return False
    _, name = repo.split("/", 1)
    return name not in {".", ".."}


def validate_repo_slug(repo: str) -> str:
    """Validate and return a GitHub `owner/name` slug, or raise ValueError."""
    if not is_valid_repo_slug(repo):
        raise ValueError(f"invalid repository slug: {repo!r}")
    return repo


def lane_of(slot: str) -> str:
    """codex-2 -> codex. A lane whose own name ends in digits would be folded
    too; no Loom lane does, and the footer already names lanes this way."""
    return SLOT_RE.sub("", slot)


def parse_footer(body: str | None) -> dict | None:
    """The last Loom footer in a pull request body, or None for a pull request
    Loom's runner did not open (a hand-written one on a loom/ branch)."""
    matches = list(FOOTER_RE.finditer(body or ""))
    if not matches:
        return None
    m = matches[-1]
    ticket_id, lane, model = m.group(1), m.group(2), m.group(3)
    issue = None
    refs = [r for r in REFS_RE.finditer(body or "") if is_valid_repo_slug(r.group(1))]
    if refs:
        issue = (refs[-1].group(1), int(refs[-1].group(2)))
    else:
        t = TICKET_ID_RE.match(ticket_id)
        if t:
            candidate = f"{t.group(1)}/{t.group(2)}"
            if is_valid_repo_slug(candidate):
                issue = (candidate, int(t.group(3)))
    return {"ticket": ticket_id, "lane": lane_of(lane), "model": model, "issue": issue}


def classify_failure(reason: str) -> str:
    reason = (reason or "").strip()
    for name, pattern in FAILURE_CLASSES:
        if pattern.search(reason):
            return name
    return "other"


def _pr_ref(url: str) -> tuple[str, int] | None:
    m = PR_URL_RE.search(url or "")
    return (m.group(1), int(m.group(2))) if m else None


def ticket_events(comments: Iterable[dict], trusted: set[str] | None = None) -> list[dict]:
    """Loom's own comments on a ticket, as events in posting order. Anything
    else (a human note, a fix request, a brain journal line) is skipped.

    `trusted`, when given, is the set of logins whose comments count. On a
    public repo anyone can post a line that looks like a claim."""
    out = []
    for c in comments:
        author = (c.get("author") or {}).get("login", "")
        if trusted is not None and author not in trusted:
            continue
        body = (c.get("body") or "").strip()
        at = c.get("createdAt", "")
        if m := CLAIM_RE.match(body):
            out.append({"kind": "claim", "lane": lane_of(m.group(1)), "at": at})
        elif m := OPENED_RE.match(body):
            out.append({"kind": "opened", "lane": lane_of(m.group(1)), "at": at, "pr": _pr_ref(m.group(2))})
        elif m := PUSHED_RE.match(body):
            out.append({"kind": "pushed", "lane": lane_of(m.group(1)), "at": at, "pr": _pr_ref(m.group(2))})
        elif m := FAILED_RE.match(body):
            reason = m.group(2).strip()
            out.append(
                {
                    "kind": "failed",
                    "lane": lane_of(m.group(1)),
                    "at": at,
                    "reason": reason,
                    "class": classify_failure(reason),
                }
            )
    out.sort(key=lambda e: _ts_sort_key(e["at"]))
    return out


def fix_rounds(events: Iterable[dict], pr: tuple[str, int]) -> int:
    """Fix rounds on one pull request: each time a lane pushed fixes to it.
    A fix REQUEST that never produced a push is not a round -- the run that
    picked it up either pushed (counted here) or failed (counted as a
    failure)."""
    return sum(1 for e in events if e["kind"] == "pushed" and e.get("pr") == pr)


def _review_comment_login(comment: dict) -> str:
    """Return author login from a raw GitHub review comment or legacy flattened dict."""
    user = comment.get("user")
    if isinstance(user, dict) and isinstance(user.get("login"), str):
        return user["login"]
    login = comment.get("login")
    return login if isinstance(login, str) else ""


def _review_comment_is_reply(comment: dict) -> bool:
    """Return True when a review comment is a reply in either raw or legacy format."""
    if "in_reply_to_id" in comment:
        return comment.get("in_reply_to_id") is not None
    return bool(comment.get("reply"))


def review_findings(review_comments: Iterable[dict], bot: str) -> tuple[int, int]:
    """(findings, high-severity findings) the review bot raised inline."""
    total = high = 0
    for c in review_comments:
        if not isinstance(c, dict):
            continue
        if _review_comment_login(c) != bot or _review_comment_is_reply(c):
            continue
        m = SEVERITY_RE.match((c.get("body") or "").lstrip())
        if not m:
            continue
        total += 1
        if m.group(1).lower() in HIGH:
            high += 1
    return total, high


_EPOCH = datetime.min.replace(tzinfo=UTC)


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _ts_sort_key(ts: str | None) -> tuple[int, datetime, str]:
    dt = _parse_ts(ts)
    if dt is None:
        return (1, _EPOCH, ts or "")
    return (0, dt, ts or "")


def _minutes(start: str, end: str) -> float:
    a = _parse_ts(start)
    b = _parse_ts(end)
    if a is None or b is None:
        raise ValueError(f"invalid ISO-8601 timestamp: {start!r}, {end!r}")
    return (b - a).total_seconds() / 60


def in_window(at: str | None, start: str, end: str | None = None) -> bool:
    """Return True when `at` parses as an ISO-8601 timestamp in `[start, end)` (or `>= start` when `end` is None)."""
    dt = _parse_ts(at)
    start_dt = _parse_ts(start)
    if dt is None or start_dt is None:
        return False
    if end is None:
        return dt >= start_dt
    end_dt = _parse_ts(end)
    if end_dt is None:
        return False
    return start_dt <= dt < end_dt


def _in(at: str, window: tuple[str, str]) -> bool:
    return in_window(at, window[0], window[1])


def _row(rows: dict, lane: str, model: str) -> dict:
    key = (lane, model)
    if key not in rows:
        rows[key] = {
            "lane": lane,
            "model": model,
            "tickets": set(),
            "prs_opened": 0,
            "merged": 0,
            "merged_with_ticket": 0,
            "merged_unlinked": 0,
            "merged_no_fix": 0,
            "fix_rounds_on_merged": 0,
            "failures": {},
            "claim_to_pr": [],
            "findings": 0,
            "high_findings": 0,
            "public_prs": [],
        }
    return rows[key]


def _lane_prs(repos: list[dict], window: tuple[str, str]) -> tuple[list, dict, dict]:
    lane_models: dict[str, set[str]] = {}
    pr_models: dict[tuple[str, str, str], set[str]] = {}
    footers = []
    for repo in repos:
        ordered_prs = sorted(
            repo["prs"],
            key=lambda p: (_ts_sort_key(p.get("createdAt")), int(p.get("number", 0))),
        )
        for pr in ordered_prs:
            if not (pr.get("headRefName") or "").startswith("loom/"):
                continue
            footer = parse_footer(pr.get("body"))
            if footer is None:
                continue
            footers.append((repo, pr, footer))
            if _in(pr.get("createdAt", ""), window):
                lane_models.setdefault(footer["lane"], set()).add(footer["model"])
                if footer["issue"]:
                    key = (footer["issue"][0], str(footer["issue"][1]), footer["lane"])
                    pr_models.setdefault(key, set()).add(footer["model"])
    pr_model = {key: next(iter(models)) for key, models in pr_models.items() if len(models) == 1}
    return footers, lane_models, pr_model


def _model_for(repo: str, ticket: dict, lane: str, lane_models: dict, pr_model: dict) -> str:
    if model := pr_model.get((repo, str(ticket["number"]), lane)):
        return model
    if match := MODEL_LINE_RE.search(ticket.get("body") or ""):
        return match.group(1)
    seen = lane_models.get(lane, set())
    return next(iter(seen)) if len(seen) == 1 else UNKNOWN_MODEL


def _ticket_rows(
    repos: list[dict],
    window: tuple[str, str],
    trusted: set[str] | None,
    lane_models: dict,
    pr_model: dict,
    rows: dict,
) -> dict:
    events_of = {}
    for repo in repos:
        for ticket in repo["tickets"]:
            ticket_repo = ticket.get("repo") or repo["repo"]
            ticket_key = (ticket_repo, int(ticket["number"]))
            if ticket_key in events_of:
                continue
            events = ticket_events(ticket.get("comments") or [], trusted)
            events_of[ticket_key] = events
            for event in events:
                if not _in(event["at"], window) or event["kind"] not in {"claim", "failed"}:
                    continue
                model = _model_for(ticket_repo, ticket, event["lane"], lane_models, pr_model)
                row = _row(rows, event["lane"], model)
                if event["kind"] == "claim":
                    row["tickets"].add(ticket_key)
                else:
                    failures = row["failures"]
                    failures[event["class"]] = failures.get(event["class"], 0) + 1
    return events_of


def _claim_to_pr(events: list[dict], ref: tuple[str, int], lane: str) -> float | None:
    opened = next((e for e in events if e["kind"] == "opened" and e.get("pr") == ref), None)
    if opened is None:
        return None
    opened_at = _parse_ts(opened.get("at"))
    if opened_at is None:
        return None
    claims = [
        (claim_at, e)
        for e in events
        if e["kind"] == "claim"
        and e["lane"] == lane
        and (claim_at := _parse_ts(e.get("at"))) is not None
        and claim_at <= opened_at
    ]
    if not claims:
        return None
    claims.sort(key=lambda item: item[0])
    return _minutes(claims[-1][1]["at"], opened["at"])


def _add_pr(
    rows: dict,
    repo: dict,
    pr: dict,
    footer: dict,
    events_of: dict,
    bot: str,
    window: tuple[str, str],
) -> None:
    row = _row(rows, footer["lane"], footer["model"])
    row["prs_opened"] += 1
    ref = (repo["repo"], int(pr["number"]))
    issue = footer["issue"]
    has_ticket = issue is not None and issue in events_of
    events = events_of[issue] if has_ticket else []
    merged_at = pr.get("mergedAt")
    if merged_at and _in(merged_at, window):
        row["merged"] += 1
        if has_ticket:
            row["merged_with_ticket"] += 1
            rounds = fix_rounds(events, ref)
            row["fix_rounds_on_merged"] += rounds
            if rounds == 0:
                row["merged_no_fix"] += 1
        else:
            row["merged_unlinked"] += 1
    minutes = _claim_to_pr(events, ref, footer["lane"])
    if minutes is not None:
        row["claim_to_pr"].append(minutes)
    found, high = review_findings(repo.get("reviews", {}).get(str(pr["number"]), []), bot)
    row["findings"] += found
    row["high_findings"] += high
    if not repo["private"]:
        row["public_prs"].append(f"{ref[0]}#{ref[1]}")


def _result_rows(rows: dict) -> list[dict]:
    out = []
    for (lane, model), row in sorted(rows.items()):
        opened = row["prs_opened"]
        merged = row["merged"]
        merged_with_ticket = row["merged_with_ticket"]
        merged_unlinked = row["merged_unlinked"]
        times = row["claim_to_pr"]
        out.append(
            {
                "lane": lane,
                "model": model,
                "tickets_taken": len(row["tickets"]),
                "prs_opened": opened,
                "merged": merged,
                "merged_with_ticket": merged_with_ticket,
                "merged_unlinked": merged_unlinked,
                "merged_no_fix": row["merged_no_fix"],
                "fix_rounds_per_merged": (
                    round(row["fix_rounds_on_merged"] / merged_with_ticket, 2) if merged_with_ticket else None
                ),
                "failures": dict(sorted(row["failures"].items())),
                "median_minutes_claim_to_pr": round(statistics.median(times), 1) if times else None,
                "findings_per_pr": round(row["findings"] / opened, 2) if opened else None,
                "high_findings_per_pr": round(row["high_findings"] / opened, 2) if opened else None,
                "prs": sorted(row["public_prs"]),
            }
        )
    return out


def score(
    repos: list[dict], window: tuple[str, str], bot: str, trusted: set[str] | None = None
) -> list[dict]:
    """One row per (lane, model) over every repo given.

    A failed run's model comes from its PR footer, ticket Model line, or the
    sole model that lane used in the window, in that order. Otherwise it is
    unknown. The passes preserve ticket events for fix and timing counts.
    """
    rows: dict[tuple[str, str], dict] = {}
    footers, lane_models, pr_model = _lane_prs(repos, window)
    events_of = _ticket_rows(repos, window, trusted, lane_models, pr_model, rows)
    for repo, pr, footer in footers:
        if _in(pr.get("createdAt", ""), window):
            _add_pr(rows, repo, pr, footer, events_of, bot, window)
    return _result_rows(rows)


def _dropped_cross_repo_tickets(repos: list[dict]) -> dict[str, int]:
    """Aggregate count-only cross-repo omission totals across repos."""
    counts = {reason: 0 for reason in OMISSION_REASONS}
    total = 0
    for repo in repos:
        for item in repo.get("omitted_cross_repo_tickets") or ():
            if not isinstance(item, dict):
                continue
            reason = item.get("reason")
            if reason in counts:
                counts[reason] += 1
                total += 1
    return {"total": total, **counts}


def publish(
    repos: list[dict], window: tuple[str, str], bot: str, measured: str, trusted: set[str] | None = None
) -> dict:
    """The scoreboard document. Names public repos, counts private ones."""
    return {
        "suite": "loom_lanes",
        "table": "Loom lanes",
        "note": (
            "one row per lane and model over the window: tickets taken, pull requests opened, "
            "merged with no fix round, fix rounds per merged pull request, failures by reason, "
            "median minutes from claim to pull request, review-bot findings per pull request"
        ),
        "measured": measured,
        "window": {"start": window[0], "end": window[1]},
        "repos": {
            "public": sorted(r["repo"] for r in repos if not r["private"]),
            "private": sum(1 for r in repos if r["private"]),
        },
        "dropped_cross_repo_tickets": _dropped_cross_repo_tickets(repos),
        "caveat": (
            "Measured from what Loom wrote on GitHub, not from a controlled run: lanes take "
            "different tickets, so a row compares a lane with its own workload, not with "
            "another lane's. A failure's model is inferred when no pull request names it."
        ),
        "rows": score(repos, window, bot, trusted),
    }


def _parse_window(raw_window: object) -> tuple[str, str]:
    """Validate and return a (start, end) ISO-8601 window tuple."""
    if (
        not isinstance(raw_window, (list, tuple))
        or len(raw_window) != 2
        or not all(isinstance(v, str) and v for v in raw_window)
    ):
        raise ValueError("saved collection is missing a 2-element string 'window'")
    return (raw_window[0], raw_window[1])


def _parse_trusted_authors(raw_trusted: object) -> set[str] | None:
    """Validate saved trusted_authors (list of strings or None)."""
    if raw_trusted is None:
        return None
    if isinstance(raw_trusted, list) and all(isinstance(a, str) for a in raw_trusted):
        return set(raw_trusted)
    raise ValueError("saved collection has invalid trusted_authors")


def rescore_collection(
    saved: object,
    *,
    bot: str | None = None,
    trusted: set[str] | None = None,
    use_saved_trusted: bool = True,
    default_bot: str = "grug-tribe[bot]",
) -> dict:
    """Re-grade a saved loom_lanes collection dict offline without IO."""
    if not isinstance(saved, dict):
        raise ValueError("saved collection must be a JSON object")
    repos = saved.get("repos")
    if not isinstance(repos, list):
        raise ValueError("saved collection is missing list 'repos'")
    window = _parse_window(saved.get("window"))
    measured = saved.get("measured")
    if not isinstance(measured, str) or not measured:
        raise ValueError("saved collection is missing string 'measured'")
    saved_bot = saved.get("bot")
    if bot is not None:
        resolved_bot = bot
    elif isinstance(saved_bot, str) and saved_bot:
        resolved_bot = saved_bot
    elif saved_bot is None:
        resolved_bot = default_bot
    else:
        raise ValueError("saved collection has invalid 'bot'")
    resolved_trusted = _parse_trusted_authors(saved.get("trusted_authors")) if use_saved_trusted else trusted
    return publish(repos, window, resolved_bot, measured, resolved_trusted)


def summary_diff(stored: dict, recomputed: dict) -> str:
    """Return a unified diff between stored and recomputed summaries, or empty string if equal."""
    if stored == recomputed:
        return ""
    stored_lines = json.dumps(stored, indent=2, sort_keys=True).splitlines(keepends=True)
    recomputed_lines = json.dumps(recomputed, indent=2, sort_keys=True).splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(stored_lines, recomputed_lines, fromfile="stored", tofile="recomputed")
    )


def verify_corpus(
    *,
    allow_unfrozen: bool = False,
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
) -> corpus_freeze.VerificationResult:
    """Verify the frozen loom_lanes corpus sidecar unless `--allow-unfrozen` is set."""
    return corpus_freeze.verify_corpus(
        "loom_lanes",
        manifest_path=manifest_path,
        repo_root=repo_root,
        allow_unfrozen=allow_unfrozen,
    )


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Score a saved loom_lanes collection offline.")
    ap.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_FIXTURE,
        help="Path to a collected loom_lanes JSON file (default: fixtures/collected.json).",
    )
    ap.add_argument("--bot", default=None, help="Override review bot login.")
    ap.add_argument(
        "--trusted-author",
        dest="commenter_filter",
        action="append",
        default=None,
        help="Count only ticket comments by this login; repeatable.",
    )
    ap.add_argument(
        "--all-authors",
        action="store_true",
        default=False,
        help="Disable trusted-author filtering.",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        default=False,
        help="Allow running when suites/loom_lanes/corpus.sha256 is missing or drifted (records frozen=false).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: verify corpus freeze, score a collection offline, and emit JSON."""
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.commenter_filter and args.all_authors:
        ap.error("cannot combine --trusted-author with --all-authors")
    try:
        verification = verify_corpus(allow_unfrozen=args.allow_unfrozen)
    except (corpus_freeze.CorpusFreezeError, corpus_freeze.ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        saved = json.loads(args.input.read_text(encoding="utf-8"))
        commenter_filter = set(args.commenter_filter) if args.commenter_filter else None
        use_saved_trusted = not (args.commenter_filter or args.all_authors)
        doc = rescore_collection(
            saved,
            bot=args.bot,
            trusted=commenter_filter,
            use_saved_trusted=use_saved_trusted,
        )
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: failed to score {args.input}: {exc}", file=sys.stderr)
        return 1
    doc["frozen"] = verification.frozen
    doc["corpus_freeze"] = verification.to_dict()
    rendered = json.dumps(doc, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
