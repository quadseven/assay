"""Read what the review bot actually posted on a pull request, and when.

The parsing here is pure and unit-tested; `collect` does the GitHub reads.

Findings are the bot's inline review comments. Each opens with a header line
such as `high | _correctness_ | `inverted-logic``, after an optional marker
emoji and, once a later push addressed it, inside `~~strikethrough~~`. GitHub
reports `line` against the pull request's final diff, so a comment whose code
survived to merge is placed on the merged head; a comment on code a later push
changed has `line` null and keeps its `original_line`, which is marked
`outdated` and placed where it was posted. Comments created after the merge
are ignored: they could not have stopped it.

The verdict is the bot's `Grug - Elder` check run on the merged head sha.
Time to verdict runs from the head push (the earliest check suite GitHub
created for that sha, else the commit's committer date) to that run's
completion.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from prr_corpus import GitHubError, gh, gh_json

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import elder_verdict  # noqa: E402
import gh_client  # noqa: E402

BOT = "grug-tribe[bot]"
VERDICT_CHECK = "Grug - Elder"
_HEADER = re.compile(
    r"(?im)^[~\s]*\S*\s*(critical|high|medium|low|info)\s*\|\s*_([\w -]+)_\s*\|\s*`([^`]+)`",
)


def parse_header(body: str) -> tuple[str, str, str] | None:
    """(severity, category, rule) from a finding comment, or None for any other comment."""
    m = _HEADER.search(body or "")
    if not m:
        return None
    return m.group(1).lower(), m.group(2).strip(), m.group(3).strip()


def findings_from_comments(comments: list[dict], merged_at: str, bot: str = BOT) -> list[dict]:
    out = []
    for c in comments:
        if (c.get("user") or {}).get("login") != bot:
            continue
        if merged_at and c.get("created_at", "") > merged_at:
            continue
        header = parse_header(c.get("body", ""))
        if header is None:
            continue
        severity, category, rule = header
        line = c.get("line")
        outdated = line is None
        if outdated:
            line = c.get("original_line")
        out.append(
            {
                "path": c.get("path"),
                "line": line,
                "severity": severity,
                "category": category,
                "rule": rule,
                "outdated": outdated,
                "commit": (c.get("commit_id") or "")[:12],
            }
        )
    return out


def pick_verdict(check_runs: list[dict]) -> dict | None:
    """The first completed Elder run on the head that concluded, by completion time."""
    done = [
        r
        for r in check_runs
        if r.get("name") == VERDICT_CHECK
        and r.get("status") == "completed"
        and r.get("conclusion") not in (None, "cancelled", "skipped", "stale")
        and r.get("completed_at")
    ]
    if not done:
        return None
    first = min(done, key=lambda r: r["completed_at"])
    title = (first.get("output") or {}).get("title") or ""
    return {
        "completed_at": first["completed_at"],
        "conclusion": first["conclusion"],
        "title": title[:160],
        "degraded": elder_verdict.is_degraded_title(title),
    }


def pushed_at(check_suites: list[dict], committer_date: str | None) -> str | None:
    stamps = [s["created_at"] for s in check_suites if s.get("created_at")]
    return min(stamps) if stamps else committer_date


def _merge_paginated_pages(pages: object, key: str, context: str) -> list[dict]:
    """Merge `page[key]` across paginated `gh api --paginate --slurp` responses."""
    if isinstance(pages, dict):
        items = pages.get(key)
        if not isinstance(items, list):
            raise GitHubError(f"{context}: unreadable check data")
        return list(items)
    if isinstance(pages, list) and pages:
        merged: list[dict] = []
        for page in pages:
            if not isinstance(page, dict) or not isinstance(page.get(key), list):
                raise GitHubError(f"{context}: unreadable check data")
            merged.extend(page[key])
        return merged
    raise GitHubError(f"{context}: unreadable check data")


def _accepts_semaphore(fn) -> bool:
    try:
        param = inspect.signature(fn).parameters.get("semaphore")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _call_gh(semaphore: threading.Semaphore | None, *args: str) -> str:
    if semaphore is None:
        return gh(*args)
    if _accepts_semaphore(gh):
        return gh(*args, semaphore=semaphore)
    with semaphore:
        return gh(*args)


def _call_gh_json(semaphore: threading.Semaphore | None, *args: str):
    if semaphore is None:
        return gh_json(*args)
    if _accepts_semaphore(gh_json):
        return gh_json(*args, semaphore=semaphore)
    with semaphore:
        return gh_json(*args)


def _committer_date(data: dict) -> str | None:
    commit = data.get("commit")
    if not isinstance(commit, dict):
        return None
    return ((commit.get("commit") or {}).get("committer") or {}).get("date")


def _fetch_comments(repo: str, pr: int, semaphore: threading.Semaphore | None) -> list[dict]:
    raw = _call_gh(
        semaphore,
        "api",
        "--paginate",
        f"repos/{repo}/pulls/{pr}/comments?per_page=100",
        "--jq",
        ".[]",
    )
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def _fetch_runs(repo: str, head_sha: str, semaphore: threading.Semaphore | None):
    return _call_gh_json(
        semaphore,
        "api",
        f"repos/{repo}/commits/{head_sha}/check-runs?per_page=100&check_name={quote(VERDICT_CHECK)}",
        "--paginate",
        "--slurp",
    )


def _fetch_suites(repo: str, head_sha: str, semaphore: threading.Semaphore | None):
    return _call_gh_json(
        semaphore,
        "api",
        f"repos/{repo}/commits/{head_sha}/check-suites?per_page=100",
        "--paginate",
        "--slurp",
    )


def _fetch_independent(
    repo: str,
    pr: int,
    head_sha: str,
    semaphore: threading.Semaphore | None,
) -> tuple[list[dict], object, object]:
    if semaphore is None:
        return (
            _fetch_comments(repo, pr, None),
            _fetch_runs(repo, head_sha, None),
            _fetch_suites(repo, head_sha, None),
        )
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_comments = pool.submit(_fetch_comments, repo, pr, semaphore)
        f_runs = pool.submit(_fetch_runs, repo, head_sha, semaphore)
        f_suites = pool.submit(_fetch_suites, repo, head_sha, semaphore)
        return f_comments.result(), f_runs.result(), f_suites.result()


def _fetch_raw(
    repo: str,
    pr: int,
    head_sha: str,
    semaphore: threading.Semaphore | None,
) -> dict:
    comments, runs, suites = _fetch_independent(repo, pr, head_sha, semaphore)
    check_runs = _merge_paginated_pages(runs, "check_runs", f"{repo} {pr}")
    check_suites = _merge_paginated_pages(suites, "check_suites", f"{repo} {pr}")
    commit = None
    if not any(s.get("created_at") for s in check_suites):
        commit = _call_gh_json(semaphore, "api", f"repos/{repo}/commits/{head_sha}")
        if not isinstance(commit, dict):
            raise GitHubError(f"{repo} {pr}: unreadable check data")
    return {
        "comments": comments,
        "runs": {"check_runs": check_runs},
        "suites": {"check_suites": check_suites},
        "commit": commit,
    }


def collect(
    repo: str,
    pr: int,
    head_sha: str,
    merged_at: str,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    semaphore: threading.Semaphore | None = None,
) -> dict:
    """Every GitHub read the historical score needs for one case."""
    disk = cache if cache is not None else gh_client.DiskCache()
    data = disk.get_or_fetch(
        ("prr_history", repo, str(pr), head_sha),
        lambda: _fetch_raw(repo, pr, head_sha, semaphore),
        no_cache=no_cache,
    )
    return {
        "findings": findings_from_comments(data["comments"], merged_at),
        "verdict": pick_verdict(data["runs"].get("check_runs", [])),
        "pushed_at": pushed_at(data["suites"].get("check_suites", []), _committer_date(data)),
    }
