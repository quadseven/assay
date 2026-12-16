#!/usr/bin/env python3
"""Collect Loom lane work from GitHub and publish the loom_lanes scoreboard.

    python3 lanes_collect.py --repo owner/a --repo owner/b --days 7
    python3 lanes_collect.py --repo owner/a --days 7 --trusted-author <station-login>
    python3 lanes_collect.py --rescore results/collected-2026-10-12.json

Reads with the GitHub CLI (`gh`, already authenticated): the repo's
visibility, its pull requests on `loom/...` branches, its `loom:ticket`
issues with their comments, any ticket a lane pull request refers to that the
label search missed, and the review bot's inline comments on each lane pull
request. Scoring is `lanes_score.py`, which does no IO.

The raw collection is written next to the scoreboard as
`results/collected-<date>.json` so a run can be re-scored without asking
GitHub again. It holds titles, bodies and comments, private repos included,
and is gitignored for that reason; only `results/scoreboard.json` is
published, and that file names no private repo and carries no text from one.
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import threading
import time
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


def _accepts_semaphore(fn) -> bool:
    try:
        param = inspect.signature(fn).parameters.get("semaphore")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _repo_is_private(repo: str, call) -> bool:
    visibility = call(gh_json, "repo", "view", repo, "--json", "isPrivate")
    if not isinstance(visibility, dict) or not isinstance(visibility.get("isPrivate"), bool):
        raise ValueError("gh repo view did not return repository visibility")
    return visibility["isPrivate"]


def _fetch_missing_tickets(
    repo: str,
    prs: list[dict],
    tickets: list[dict],
    fields: str,
    call,
    gh_workers: int,
) -> list[dict]:
    have = {(t.get("repo") or repo, int(t["number"])) for t in tickets}
    missing_issues: list[tuple[str, int]] = []
    for pr in prs:
        footer = lanes_score.parse_footer(pr.get("body"))
        issue = footer["issue"] if footer else None
        if issue is not None:
            issue_key = (issue[0], int(issue[1]))
            if issue_key not in have:
                missing_issues.append(issue_key)
                have.add(issue_key)
    if not missing_issues:
        return []
    cross_repos = sorted({issue_repo for issue_repo, _ in missing_issues if issue_repo != repo})
    cross_visibility = dict(
        gh_client.map_bounded(
            cross_repos,
            lambda other: (other, _repo_is_private(other, call)),
            max_workers=gh_workers,
        )
    )

    def _fetch_one(issue_key: tuple[str, int]) -> dict:
        issue_repo, num = issue_key
        ticket = call(gh_json, "issue", "view", str(num), "-R", issue_repo, "--json", fields)
        if issue_repo != repo:
            return {**ticket, "repo": issue_repo, "private": cross_visibility[issue_repo]}
        return ticket

    return gh_client.map_bounded(missing_issues, _fetch_one, max_workers=gh_workers)


def _fetch_pr_reviews(
    repo: str,
    prs: list[dict],
    bot: str,
    call,
    gh_workers: int,
) -> dict[str, list[dict]]:
    def _fetch_one(pr: dict) -> tuple[str, list[dict]]:
        out = call(
            gh,
            "api",
            "--paginate",
            f"repos/{repo}/pulls/{pr['number']}/comments",
            "--jq",
            ".[] | {login: .user.login, body: .body, reply: .in_reply_to_id}",
        )
        items = [
            comment
            for comment in (json.loads(line) for line in out.splitlines() if line.strip())
            if comment["login"] == bot
        ]
        return str(pr["number"]), items

    return dict(gh_client.map_bounded(prs, _fetch_one, max_workers=gh_workers))


def _collect_tickets_and_reviews(
    repo: str,
    prs: list[dict],
    tickets: list[dict],
    fields: str,
    bot: str,
    call,
    gh_workers: int,
) -> tuple[list[dict], dict[str, list[dict]]]:
    if gh_workers == 1:
        return (
            _fetch_missing_tickets(repo, prs, tickets, fields, call, gh_workers),
            _fetch_pr_reviews(repo, prs, bot, call, gh_workers),
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        missing_fut = pool.submit(_fetch_missing_tickets, repo, prs, tickets, fields, call, gh_workers)
        reviews_fut = pool.submit(_fetch_pr_reviews, repo, prs, bot, call, gh_workers)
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
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    semaphore: threading.Semaphore | None = None,
) -> dict:
    if gh_workers < 1:
        raise ValueError("gh_workers must be >= 1")
    sem = semaphore if semaphore is not None else threading.Semaphore(gh_workers)

    def _guarded(fn, *args: str):
        if _accepts_semaphore(fn):
            return fn(*args, semaphore=sem)
        with sem:
            return fn(*args)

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
    prs_raw, tickets = gh_client.map_bounded(
        [pr_args, ticket_args],
        lambda call_args: _guarded(gh_json, *call_args),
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
    missing_tickets, reviews = _collect_tickets_and_reviews(
        repo, prs, tickets, fields, bot, _guarded, gh_workers
    )
    tickets.extend(missing_tickets)
    return {"repo": repo, "private": private, "prs": prs, "tickets": tickets, "reviews": reviews}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", action="append", default=[], help="owner/name; repeat for each repo")
    ap.add_argument("--days", type=int, default=7, help="window length, ending now (default 7)")
    ap.add_argument("--bot", default=DEFAULT_BOT, help="login of the review bot (default %(default)s)")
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
    ap.add_argument("--out", type=Path, default=RESULTS / "scoreboard.json")
    ap.add_argument(
        "--gh-workers",
        type=int,
        default=gh_client.DEFAULT_WORKERS,
        help="concurrent GitHub reads (default %(default)s)",
    )
    args = ap.parse_args(argv)
    if args.gh_workers < 1:
        ap.error("--gh-workers must be >= 1")
    if args.commenter_filter and args.all_authors:
        ap.error("cannot combine --trusted-author with --all-authors")

    if args.rescore:
        saved = json.loads(args.rescore.read_text())
        repos, window, measured = saved["repos"], tuple(saved["window"]), saved["measured"]
        bot = saved.get("bot", args.bot)
        if args.commenter_filter:
            commenter_filter = set(args.commenter_filter)
        elif args.all_authors:
            commenter_filter = None
        elif "trusted_authors" in saved:
            raw_filter = saved["trusted_authors"]
            if raw_filter is None:
                commenter_filter = None
            elif isinstance(raw_filter, list) and all(isinstance(a, str) for a in raw_filter):
                commenter_filter = set(raw_filter)
            else:
                raise ValueError("saved collection has invalid trusted_authors")
        else:
            commenter_filter = None
            print(
                "warning: saved collection has no trusted_authors field; scoring without author filtering "
                "(pass --trusted-author or --all-authors)",
                file=sys.stderr,
            )
    else:
        if not args.repo:
            ap.error("give at least one --repo, or --rescore")
        commenter_filter = set(args.commenter_filter) if args.commenter_filter else None
        now = datetime.now(UTC).replace(microsecond=0)
        window = (
            (now - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        measured, bot = now.date().isoformat(), args.bot
        sem = threading.Semaphore(args.gh_workers)
        repos = gh_client.map_bounded(
            args.repo,
            lambda r: collect_repo(r, window[0], bot, gh_workers=args.gh_workers, semaphore=sem),
            max_workers=args.gh_workers,
        )
        RESULTS.mkdir(exist_ok=True)
        raw = RESULTS / f"collected-{measured}.json"
        raw.write_text(
            json.dumps(
                {
                    "measured": measured,
                    "window": window,
                    "bot": bot,
                    "trusted_authors": sorted(commenter_filter) if commenter_filter is not None else None,
                    "repos": repos,
                },
                indent=1,
            )
        )
        print(f"raw collection (gitignored): {raw.relative_to(HERE)}", file=sys.stderr)

    doc = lanes_score.publish(repos, window, bot, measured, commenter_filter)
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    for r in doc["rows"]:
        print(
            f"{r['lane']:<12} {r['model']:<34} taken {r['tickets_taken']:2}  prs {r['prs_opened']:2}  "
            f"merged {r['merged']:2} (clean {r['merged_no_fix']:2})  failed {sum(r['failures'].values()):2}"
        )
    print(f"wrote {args.out}; now run python3 tools/scoreboard.py --write", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
