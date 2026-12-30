#!/usr/bin/env python3
"""Collect Loom lane work from GitHub and publish the loom_lanes scoreboard.

    python3 lanes_collect.py --repo owner/a --repo owner/b --days 7
    python3 lanes_collect.py --repo owner/a --days 7 --trusted-author <station-login>
    python3 lanes_collect.py --rescore results/collected-2026-10-12.json

Reads with the GitHub CLI (`gh`, already authenticated): the repo's
visibility, its pull requests on `loom/...` branches, its `loom:ticket`
issues with their comments, any missing referenced ticket from a repository
in `--repo` or `--allow-cross-repo` that the label search missed, and the
review bot's inline comments on each lane pull request. Scoring is
`lanes_score.py`, which does no IO.

The raw collection is written next to the scoreboard as
`results/collected-<date>.json` so a run can be re-scored without asking
GitHub again. It holds titles, bodies and comments, private repos included,
and is gitignored for that reason; only `results/scoreboard.json` is
published, and that file names no private repo and carries no text from one.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import lanes_score

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import gh_client  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_BOT = "grug-tribe[bot]"
LIMIT = "1000"
GH_ATTEMPTS = 3


def gh(*args: str, semaphore: threading.Semaphore | None = None) -> str:
    try:
        return gh_client.gh(
            *args,
            attempts=GH_ATTEMPTS,
            run_fn=subprocess.run,
            sleep_fn=time.sleep,
            semaphore=semaphore,
        )
    except gh_client.GitHubError as exc:
        raise SystemExit(str(exc)) from exc


def gh_json(*args: str, semaphore: threading.Semaphore | None = None):
    try:
        return gh_client.gh_json(
            *args,
            attempts=GH_ATTEMPTS,
            run_fn=subprocess.run,
            sleep_fn=time.sleep,
            semaphore=semaphore,
        )
    except gh_client.GitHubError as exc:
        raise SystemExit(str(exc)) from exc


def _repo_is_private(repo: str, call) -> bool:
    lanes_score.validate_repo_slug(repo)
    visibility = call(gh_json, "repo", "view", "--json", "isPrivate", "--", repo)
    if not isinstance(visibility, dict) or not isinstance(visibility.get("isPrivate"), bool):
        raise ValueError("gh repo view did not return repository visibility")
    return visibility["isPrivate"]


def _resolve_allowed_repos(repo: str, allowed_cross_repos: Iterable[str] | None) -> set[str]:
    allowed = {lanes_score.validate_repo_slug(repo)}
    if allowed_cross_repos is not None:
        for other in allowed_cross_repos:
            allowed.add(lanes_score.validate_repo_slug(other))
    return allowed


def _collect_missing_issue_keys(
    repo: str,
    prs: list[dict],
    tickets: list[dict],
    allowed: set[str],
) -> tuple[list[tuple[str, int]], list[dict]]:
    """Return missing issue keys to fetch and deduplicated unallowlisted omissions."""
    have = {(t.get("repo") or repo, int(t["number"])) for t in tickets}
    seen_omitted: set[tuple[str, int]] = set()
    missing_issues: list[tuple[str, int]] = []
    omitted: list[dict] = []
    for pr in prs:
        footer = lanes_score.parse_footer(pr.get("body"))
        issue = footer["issue"] if footer else None
        if issue is None:
            continue
        issue_repo, issue_num = issue[0], int(issue[1])
        if not lanes_score.is_valid_repo_slug(issue_repo):
            continue
        issue_key = (issue_repo, issue_num)
        if issue_key in have:
            continue
        if issue_repo != repo and issue_repo not in allowed:
            if issue_key not in seen_omitted:
                seen_omitted.add(issue_key)
                omitted.append({"repo": issue_repo, "number": issue_num, "reason": "unallowlisted"})
            continue
        missing_issues.append(issue_key)
        have.add(issue_key)
    return missing_issues, omitted


def _warn_unallowlisted_omissions(omitted: list[dict]) -> None:
    """Emit a count-only warning on stderr when unallowlisted cross-repo tickets are skipped."""
    if not omitted:
        return
    repo_count = len({item["repo"] for item in omitted})
    print(
        f"warning: skipped {len(omitted)} unallowlisted cross-repo ticket(s) "
        f"across {repo_count} repo(s); pass --allow-cross-repo if they belong in this run",
        file=sys.stderr,
    )


def _fetch_cross_repo_visibility(
    cross_repos: list[str],
    call,
    gh_workers: int,
) -> dict[str, bool]:
    def _check_one(other: str) -> tuple[str, bool] | None:
        try:
            return other, _repo_is_private(other, call)
        except (SystemExit, gh_client.GitHubError) as exc:
            print(f"warning: skipping cross-repo {other}: {exc}", file=sys.stderr)
            return None

    results = gh_client.map_bounded(cross_repos, _check_one, max_workers=gh_workers)
    return dict(item for item in results if item is not None)


def _fetch_missing_tickets(
    repo: str,
    prs: list[dict],
    tickets: list[dict],
    fields: str,
    call,
    gh_workers: int,
    allowed_cross_repos: Iterable[str] | None = None,
    omissions: list[dict] | None = None,
) -> list[dict]:
    allowed = _resolve_allowed_repos(repo, allowed_cross_repos)
    missing_issues, unallowlisted = _collect_missing_issue_keys(repo, prs, tickets, allowed)
    _warn_unallowlisted_omissions(unallowlisted)
    recorded = list(unallowlisted)
    if not missing_issues:
        if omissions is not None:
            omissions.extend(sorted(recorded, key=lambda o: (o["reason"], o["repo"], o["number"])))
        return []
    cross_repos = sorted({issue_repo for issue_repo, _ in missing_issues if issue_repo != repo})
    cross_visibility = _fetch_cross_repo_visibility(cross_repos, call, gh_workers)

    def _fetch_one(issue_key: tuple[str, int]) -> tuple[dict | None, dict | None]:
        issue_repo, num = issue_key
        if issue_repo != repo:
            if issue_repo not in cross_visibility:
                return None, {"repo": issue_repo, "number": num, "reason": "visibility_failed"}
            try:
                ticket = call(gh_json, "issue", "view", str(num), "-R", issue_repo, "--json", fields)
            except (SystemExit, gh_client.GitHubError) as exc:
                print(f"warning: skipping cross-repo ticket {issue_repo}#{num}: {exc}", file=sys.stderr)
                return None, {"repo": issue_repo, "number": num, "reason": "fetch_failed"}
            return {**ticket, "repo": issue_repo, "private": cross_visibility[issue_repo]}, None
        return call(gh_json, "issue", "view", str(num), "-R", issue_repo, "--json", fields), None

    fetched = gh_client.map_bounded(missing_issues, _fetch_one, max_workers=gh_workers)
    tickets_out = [ticket for ticket, _ in fetched if ticket is not None]
    recorded.extend(omission for _, omission in fetched if omission is not None)
    if omissions is not None:
        omissions.extend(sorted(recorded, key=lambda o: (o["reason"], o["repo"], o["number"])))
    return tickets_out


def _review_target_prs(prs: list[dict], since: str, until: str | None = None) -> list[dict]:
    """Return in-window PRs with a valid Loom footer whose reviews are consumed by scoring."""
    return [
        pr
        for pr in prs
        if lanes_score.in_window(pr.get("createdAt"), since, until)
        and lanes_score.parse_footer(pr.get("body")) is not None
    ]


def _fetch_pr_reviews(
    repo: str,
    prs: list[dict],
    call,
    gh_workers: int,
) -> dict[str, list[dict]]:
    """Fetch all raw inline review comments for scored in-window PRs without author filtering."""

    def _fetch_one(pr: dict) -> tuple[str, list[dict]]:
        out = call(
            gh,
            "api",
            "--paginate",
            f"repos/{repo}/pulls/{pr['number']}/comments?per_page=100",
            "--jq",
            ".[]",
        )
        items = [json.loads(line) for line in out.splitlines() if line.strip()]
        return str(pr["number"]), items

    return dict(gh_client.map_bounded(prs, _fetch_one, max_workers=gh_workers))


def _collect_tickets_and_reviews(
    repo: str,
    prs: list[dict],
    review_prs: list[dict],
    tickets: list[dict],
    fields: str,
    call,
    gh_workers: int,
    allowed_cross_repos: Iterable[str] | None = None,
    omissions: list[dict] | None = None,
) -> tuple[list[dict], dict[str, list[dict]]]:
    if gh_workers == 1:
        return (
            _fetch_missing_tickets(
                repo, prs, tickets, fields, call, gh_workers, allowed_cross_repos, omissions=omissions
            ),
            _fetch_pr_reviews(repo, review_prs, call, gh_workers),
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        missing_fut = pool.submit(
            _fetch_missing_tickets,
            repo,
            prs,
            tickets,
            fields,
            call,
            gh_workers,
            allowed_cross_repos,
            omissions,
        )
        reviews_fut = pool.submit(_fetch_pr_reviews, repo, review_prs, call, gh_workers)
        try:
            return missing_fut.result(), reviews_fut.result()
        except BaseException:
            missing_fut.cancel()
            reviews_fut.cancel()
            raise


def collect_repo(
    repo: str,
    since: str,
    bot: str,
    *,
    until: str | None = None,
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    semaphore: threading.Semaphore | None = None,
    allowed_cross_repos: Iterable[str] | None = None,
) -> dict:
    allowed = _resolve_allowed_repos(repo, allowed_cross_repos)
    if gh_workers < 1:
        raise ValueError("gh_workers must be >= 1")
    sem = semaphore if semaphore is not None else threading.Semaphore(gh_workers)

    def _guarded(fn, *args: str):
        return gh_client.call_with_semaphore(fn, *args, semaphore=sem)

    private = _repo_is_private(repo, _guarded)
    search = f"updated:>={since[:10]}"
    fields = "number,title,body,comments,createdAt,url"
    pr_args = (
        "pr",
        "list",
        "-R",
        repo,
        "--state",
        "all",
        "--limit",
        LIMIT,
        "--search",
        search,
        "--json",
        "number,title,headRefName,body,state,createdAt,mergedAt,url",
    )
    ticket_args = (
        "issue",
        "list",
        "-R",
        repo,
        "--state",
        "all",
        "--limit",
        LIMIT,
        "--label",
        "loom:ticket",
        "--search",
        search,
        "--json",
        fields,
    )

    def _fetch_list(call_args: tuple[str, ...]) -> list[dict]:
        try:
            return _guarded(gh_json, *call_args)
        except (SystemExit, gh_client.GitHubError) as exc:
            if call_args[:2] == ("issue", "list") and "has disabled issues" in str(exc).lower():
                label = "a private repository" if private else repo
                print(
                    f"warning: skipping issue list for {label}: repository has disabled issues",
                    file=sys.stderr,
                )
                return []
            raise

    prs_raw, tickets = gh_client.map_bounded(
        [pr_args, ticket_args],
        _fetch_list,
        max_workers=min(2, gh_workers),
    )
    limit = int(LIMIT)
    if len(prs_raw) >= limit:
        raise RuntimeError(
            f"gh pr list for {repo} returned {len(prs_raw)} items (LIMIT={limit}); "
            "results may be truncated — shorten --days or paginate"
        )
    if len(tickets) >= limit:
        raise RuntimeError(
            f"gh issue list for {repo} returned {len(tickets)} items (LIMIT={limit}); "
            "results may be truncated — shorten --days or paginate"
        )
    prs = [p for p in prs_raw if (p.get("headRefName") or "").startswith("loom/")]
    review_prs = _review_target_prs(prs, since, until)
    omitted: list[dict] = []
    missing_tickets, reviews = _collect_tickets_and_reviews(
        repo,
        prs,
        review_prs,
        tickets,
        fields,
        _guarded,
        gh_workers,
        allowed_cross_repos=allowed,
        omissions=omitted,
    )
    tickets.extend(missing_tickets)
    return {
        "repo": repo,
        "private": private,
        "prs": prs,
        "tickets": tickets,
        "reviews": reviews,
        "omitted_cross_repo_tickets": omitted,
    }


def _validate_cli_slugs(ap: argparse.ArgumentParser, slugs: Iterable[str]) -> None:
    for slug in slugs:
        try:
            lanes_score.validate_repo_slug(slug)
        except ValueError as exc:
            ap.error(str(exc))


def _resolve_rescore_filter(args: argparse.Namespace, saved: dict) -> tuple[set[str] | None, bool]:
    """Resolve trusted-author filter for --rescore and whether saved trusted_authors is used."""
    if args.commenter_filter:
        return set(args.commenter_filter), False
    if args.all_authors:
        return None, False
    if "trusted_authors" not in saved:
        print(
            "warning: saved collection has no trusted_authors field; scoring without author filtering "
            "(pass --trusted-author or --all-authors)",
            file=sys.stderr,
        )
        return None, False
    return None, True


def _print_rows(doc: dict) -> None:
    """Print one summary line per (lane, model) row."""
    for r in doc["rows"]:
        print(
            f"{r['lane']:<12} {r['model']:<34} taken {r['tickets_taken']:2}  prs {r['prs_opened']:2}  "
            f"merged {r['merged']:2} (clean {r['merged_no_fix']:2})  failed {sum(r['failures'].values()):2}"
        )


def _run_rescore(args: argparse.Namespace) -> int:
    """Re-grade a saved collection offline, verifying stored summary when applicable."""
    try:
        saved = json.loads(args.rescore.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("saved collection must be a JSON object")
        commenter_filter, use_saved_trusted = _resolve_rescore_filter(args, saved)
        doc = lanes_score.rescore_collection(
            saved,
            bot=args.bot,
            trusted=commenter_filter,
            use_saved_trusted=use_saved_trusted,
            default_bot=DEFAULT_BOT,
        )
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        print(f"error: failed to rescore {args.rescore}: {exc}", file=sys.stderr)
        return 1

    has_overrides = bool(args.commenter_filter or args.all_authors or args.bot is not None)
    should_verify = args.verify or (args.out is None and "summary" in saved and not has_overrides)
    if should_verify:
        stored_summary = saved.get("summary")
        if not isinstance(stored_summary, dict):
            print(
                f"error: failed to rescore {args.rescore}: missing object 'summary'",
                file=sys.stderr,
            )
            return 1
        diff = lanes_score.summary_diff(stored_summary, doc)
        if diff:
            print(
                f"error: stored summary in {args.rescore} does not match offline re-grade:\n{diff}",
                file=sys.stderr,
            )
            return 1

    _print_rows(doc)
    write_path = (
        args.out if args.out is not None else (None if should_verify else RESULTS / "scoreboard.json")
    )
    if write_path is not None:
        write_path.parent.mkdir(parents=True, exist_ok=True)
        write_path.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"wrote {write_path}; now run python3 tools/scoreboard.py --write", file=sys.stderr)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", action="append", default=[], help="owner/name; repeat for each repo")
    ap.add_argument(
        "--allow-cross-repo",
        action="append",
        default=[],
        metavar="OWNER/NAME",
        help="additional owner/name repository allowed for cross-repo ticket lookups; repeatable",
    )
    ap.add_argument("--days", type=int, default=7, help="window length, ending now (default 7)")
    ap.add_argument(
        "--bot",
        default=None,
        help=f"login of the review bot (default {DEFAULT_BOT}; overrides saved bot during --rescore)",
    )
    ap.add_argument(
        "--trusted-author",
        dest="commenter_filter",
        metavar="AUTHOR",
        action="append",
        default=None,
        help=(
            "count only ticket comments by this login; repeatable. "
            "Omitting it counts all authors on fresh runs; --rescore reuses saved "
            "trusted_authors unless --all-authors is passed."
        ),
    )
    ap.add_argument(
        "--all-authors",
        action="store_true",
        default=False,
        help="explicitly disable author filtering (overrides saved trusted_authors during --rescore)",
    )
    ap.add_argument("--rescore", type=Path, help="score a saved collection instead of reading GitHub")
    ap.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="verify stored summary matches offline re-grade during --rescore (exit non-zero on mismatch)",
    )
    ap.add_argument("--out", type=Path, default=None, help="scoreboard output path")
    ap.add_argument(
        "--gh-workers",
        type=int,
        default=gh_client.DEFAULT_WORKERS,
        help="concurrent GitHub reads (default %(default)s)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.gh_workers < 1:
        ap.error("--gh-workers must be >= 1")
    if args.commenter_filter and args.all_authors:
        ap.error("cannot combine --trusted-author with --all-authors")
    if args.verify and not args.rescore:
        ap.error("--verify requires --rescore")
    if args.rescore and (args.repo or args.allow_cross_repo):
        ap.error("cannot combine --rescore with --repo or --allow-cross-repo")
    _validate_cli_slugs(ap, (*args.repo, *args.allow_cross_repo))

    if args.rescore:
        return _run_rescore(args)

    if not args.repo:
        ap.error("give at least one --repo, or --rescore")
    commenter_filter = set(args.commenter_filter) if args.commenter_filter else None
    now = datetime.now(UTC).replace(microsecond=0)
    window = (
        (now - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    measured = now.date().isoformat()
    bot = args.bot if args.bot is not None else DEFAULT_BOT
    sem = threading.Semaphore(args.gh_workers)
    allowed_cross_repos = set(args.repo) | set(args.allow_cross_repo)
    repos = gh_client.map_bounded(
        args.repo,
        lambda r: collect_repo(
            r,
            window[0],
            bot,
            until=window[1],
            gh_workers=args.gh_workers,
            semaphore=sem,
            allowed_cross_repos=allowed_cross_repos,
        ),
        max_workers=args.gh_workers,
    )
    doc = lanes_score.publish(repos, window, bot, measured, commenter_filter)
    RESULTS.mkdir(exist_ok=True)
    raw = RESULTS / f"collected-{measured}.json"
    raw.write_text(
        json.dumps(
            {
                "measured": measured,
                "window": window,
                "bot": bot,
                "trusted_authors": sorted(commenter_filter) if commenter_filter is not None else None,
                "allowed_cross_repos": sorted(allowed_cross_repos),
                "repos": repos,
                "summary": doc,
            },
            indent=1,
        )
    )
    print(f"raw collection (gitignored): {raw.relative_to(HERE)}", file=sys.stderr)

    out_path = args.out if args.out is not None else RESULTS / "scoreboard.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    _print_rows(doc)
    print(f"wrote {out_path}; now run python3 tools/scoreboard.py --write", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
