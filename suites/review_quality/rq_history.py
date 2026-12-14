"""Historical review_quality cases: real merged pull requests from the pr_review corpus.

Each pr_review case (a pull request later reverted or hotfixed, or a clean
control) becomes a review_quality case whose diff is the pull request's real
diff and whose defect is located by the ranges pr_review recorded. The cases
come from the frozen `suites/pr_review/cases.json`; a corpus that no longer
matches its `corpus.sha256` sidecar is refused. Diffs are read from GitHub at
run time through `gh` (already authenticated), so tests pass a fake `fetch`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

import rq_corpus

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import gh_client  # noqa: E402

SIZE = "hist"
PR_REVIEW = Path(__file__).resolve().parent.parent / "pr_review"
CASES = PR_REVIEW / "cases.json"
SIDECAR = PR_REVIEW / "corpus.sha256"


class CorpusDrift(RuntimeError):
    """cases.json no longer matches the digest recorded beside it."""


def to_case(raw: dict, diff: str) -> rq_corpus.Case:
    """One pr_review case plus its diff as a review_quality case (pure)."""
    locations = tuple(
        (loc["path"], int(loc["start"]), int(loc["end"])) for d in raw["defects"] for loc in d["locations"]
    )
    whole_pr = any(d["scope"] == "pr" for d in raw["defects"])
    kind = "historical" if raw["kind"] == "bug" else "clean"
    return rq_corpus.Case(
        case_id=f"hist-{raw['id']}",
        kind=kind,
        size=SIZE,
        diff=diff,
        path="",
        line=0,
        keywords=(),
        locations=locations,
        whole_pr=whole_pr,
    )


def gh_diff(
    repo: str,
    pr: int,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
) -> str:
    """The pull request's unified diff, read with the GitHub CLI (retried and cached)."""
    disk = cache if cache is not None else gh_client.DiskCache()
    return disk.get_or_fetch(
        ("rq_history.gh_diff", repo, str(pr)),
        lambda: gh_client.gh(
            "api",
            f"repos/{repo}/pulls/{pr}",
            "-H",
            "Accept: application/vnd.github.diff",
        ),
        no_cache=no_cache,
    )


def load_cases(
    fetch: Callable[[str, int], str] | None = None,
    *,
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    no_cache: bool = False,
    cache: gh_client.DiskCache | None = None,
) -> list[rq_corpus.Case]:
    """Every case in the frozen pr_review corpus, with its diff from `fetch`."""
    recorded = SIDECAR.read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(CASES.read_bytes()).hexdigest() != recorded:
        raise CorpusDrift(f"{CASES} does not match {SIDECAR}")
    raws = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if fetch is None:
        disk = cache if cache is not None else gh_client.DiskCache()

        def _fetch(repo: str, pr: int) -> str:
            return gh_diff(repo, pr, cache=disk, no_cache=no_cache)

        fetch_fn = _fetch
    else:
        fetch_fn = fetch
    diffs = gh_client.map_bounded(
        raws,
        lambda raw: fetch_fn(raw["repo"], int(raw["pr"])),
        max_workers=gh_workers,
    )
    return [to_case(raw, diff) for raw, diff in zip(raws, diffs, strict=True)]
