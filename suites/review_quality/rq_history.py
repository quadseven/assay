"""Historical review_quality cases: real merged pull requests from the pr_review corpus.

Each pr_review case (a pull request later reverted or hotfixed, or a clean
control) becomes a review_quality case whose diff is the pull request's real
diff and whose defect is located by the ranges pr_review recorded. The cases
come from the frozen `suites/pr_review/cases.json`; a corpus that no longer
matches its `corpus.sha256` sidecar is refused. Diffs are read from GitHub at
run time via immutable `repos/{repo}/compare/{base_sha}...{head_sha}` through
`gh` (already authenticated) and verified against `suites/pr_review/replay_digests.json`
fail-closed unless `allow_unverified=True` (`--allow-unverified`) is passed.
"""

from __future__ import annotations

import argparse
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
import replay_digests  # noqa: E402
from replay_digests import ReplayDigestError  # noqa: E402

SIZE = "hist"
PR_REVIEW = Path(__file__).resolve().parent.parent / "pr_review"
CASES = PR_REVIEW / "cases.json"
SIDECAR = PR_REVIEW / "corpus.sha256"
DIGESTS_SIDECAR = replay_digests.DEFAULT_SIDECAR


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
    base_sha: str,
    head_sha: str,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
) -> str:
    """The pull request's unified diff via immutable compare, read with `gh` (retried and cached)."""
    return replay_digests.fetch_compare_diff(
        repo,
        base_sha,
        head_sha,
        cache=cache,
        no_cache=no_cache,
        gh_fn=gh_client.gh,
    )


def _check_expected_diff_digests(
    raws: list[dict],
    expected_digests: dict[str, dict[str, str]],
) -> None:
    for raw in raws:
        expected = replay_digests.resolve_expected_digests(raw, expected_digests)
        if not isinstance(expected, dict) or not replay_digests.is_sha256_hex(expected.get("diff_sha256")):
            raise ReplayDigestError(f"missing replay digest: {raw['id']} lacks valid diff_sha256")


def load_cases(
    fetch: Callable[[str, str, str], str] | None = None,
    *,
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    no_cache: bool = False,
    cache: gh_client.DiskCache | None = None,
    digests: dict[str, dict[str, str]] | None = None,
    allow_unverified: bool = False,
) -> list[rq_corpus.Case]:
    """Every case in the frozen pr_review corpus, with its verified diff from `fetch`."""
    recorded = SIDECAR.read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(CASES.read_bytes()).hexdigest() != recorded:
        raise CorpusDrift(f"{CASES} does not match {SIDECAR}")
    raws = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    expected_digests: dict[str, dict[str, str]] | None = None
    if not allow_unverified:
        expected_digests = replay_digests.load_sidecar(DIGESTS_SIDECAR) if digests is None else digests
        _check_expected_diff_digests(raws, expected_digests)
    if fetch is None:
        disk = cache if cache is not None else gh_client.DiskCache()

        def _fetch(repo: str, base_sha: str, head_sha: str) -> str:
            return gh_diff(repo, base_sha, head_sha, cache=disk, no_cache=no_cache)

        fetch_fn = _fetch
    else:
        fetch_fn = fetch
    diffs = gh_client.map_bounded(
        raws,
        lambda raw: fetch_fn(raw["repo"], raw["base_sha"], raw["head_sha"]),
        max_workers=gh_workers,
    )
    if not allow_unverified:
        for raw, diff in zip(raws, diffs, strict=True):
            err = replay_digests.verify_diff_digest(raw, diff, expected_digests, allow_unverified=False)
            if err is not None:
                raise ReplayDigestError(err)
    return [to_case(raw, diff) for raw, diff in zip(raws, diffs, strict=True)]


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Load and verify historical review_quality cases.")
    ap.add_argument(
        "--gh-workers",
        type=int,
        default=gh_client.DEFAULT_WORKERS,
        help="concurrent GitHub fetches (default %(default)s)",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass GitHub disk cache reads and refresh cached entries",
    )
    ap.add_argument(
        "--allow-unverified",
        action="store_true",
        help="skip SHA-256 diff digest verification (for unpinned local experiments only)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    if args.gh_workers < 1:
        ap.error("--gh-workers must be >= 1")
    cases = load_cases(
        gh_workers=args.gh_workers,
        no_cache=args.no_cache,
        allow_unverified=args.allow_unverified,
    )
    print(f"loaded {len(cases)} historical cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
