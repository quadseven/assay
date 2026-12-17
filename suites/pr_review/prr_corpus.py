#!/usr/bin/env python3
"""Find, build and load the pr_review corpus.

    python3 prr_corpus.py discover --repo quadseven/loom --out /tmp/candidates.json
    python3 prr_corpus.py build                    # seeds.json -> cases.json + corpus.sha256
    python3 prr_corpus.py build --private          # seeds.private.json -> cases.private.json
    python3 prr_corpus.py digests                  # cases.json -> replay_digests.json (without changing cases.json)
    python3 prr_corpus.py digests --check          # exit 1 when replay_digests.json is missing/incomplete
    python3 prr_corpus.py check                    # exit 1 when cases.json drifts from its sidecar

`discover` lists candidate bug cases in a repository: merged pull requests a
later merged pull request reverted, or named in fix language ("regression
from", "broke", "introduced in", "hotfix"). A person curates the candidates
into `seeds.json`, writing the one-line description. `build` turns every seed
into a case by reading GitHub: the pull request's base and head sha, its diff,
and the fix's diff, and localizes each defect with `prr_diff.locate`.

Reads go through the GitHub CLI (`gh`, already authenticated). Private
repositories: `build` refuses to write a private repository's case into
`cases.json`, which is published; their seeds and cases live in the
gitignored `seeds.private.json` and `cases.private.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
from pathlib import Path

import prr_diff

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import gh_client  # noqa: E402
import replay_digests  # noqa: E402
from gh_client import GitHubError  # noqa: E402

HERE = Path(__file__).resolve().parent
SEEDS = HERE / "seeds.json"
CASES = HERE / "cases.json"
SIDECAR = HERE / "corpus.sha256"
REPLAY_DIGESTS = HERE / "replay_digests.json"
PRIVATE_SEEDS = HERE / "seeds.private.json"
PRIVATE_CASES = HERE / "cases.private.json"

_FIX_WORDS = re.compile(
    r"(?i)\b(regress\w*|broke|broken by|breaks|introduced (?:in|by)|caused by|hotfix|reverts?|"
    r"bug (?:in|from)|fallout from)\b[^\n]{0,100}?(?:#|/pull/)(\d+)\b"
)
_FIX_TITLE = re.compile(r"(?i)^(?:fix|hotfix|revert|undo|restore)|regress|broke")
_TITLE_REF = re.compile(r"#(\d+)\b")
_REVERT_TITLE = re.compile(r'^Revert "(.+)"\s*$')
_REVERTS_BODY = re.compile(r"(?i)\bReverts\s+[\w.-]+/[\w.-]+#(\d+)")


class CorpusDrift(RuntimeError):
    """cases.json no longer matches the digest recorded beside it."""


def gh(
    *args: str,
    attempts: int = gh_client.DEFAULT_ATTEMPTS,
    semaphore: threading.Semaphore | None = None,
) -> str:
    """Run `gh`; retry transport faults, 5xx, truncated JSON, and rate limits."""
    return gh_client.gh(*args, attempts=attempts, semaphore=semaphore)


def gh_json(
    *args: str,
    attempts: int = gh_client.DEFAULT_ATTEMPTS,
    semaphore: threading.Semaphore | None = None,
):
    return gh_client.gh_json(*args, attempts=attempts, semaphore=semaphore)


def is_private(repo: str) -> bool:
    out = gh_json("repo", "view", repo, "--json", "isPrivate")
    if not isinstance(out, dict) or not isinstance(out.get("isPrivate"), bool):
        raise GitHubError(f"{repo}: visibility unreadable")
    return out["isPrivate"]


def _cache_kwargs(cache: gh_client.DiskCache | None, no_cache: bool) -> dict:
    kw: dict = {}
    if cache is not None:
        kw["cache"] = cache
    if no_cache:
        kw["no_cache"] = True
    return kw


def _sem_kwargs(semaphore: threading.Semaphore | None) -> dict:
    return {"semaphore": semaphore} if semaphore is not None else {}


def pr_diff(
    repo: str,
    number: int,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
) -> str:
    disk = cache if cache is not None else gh_client.DiskCache()
    return disk.get_or_fetch(
        ("pr_diff", repo, str(number)),
        lambda: gh("api", f"repos/{repo}/pulls/{number}", "-H", "Accept: application/vnd.github.diff"),
        no_cache=no_cache,
    )


def commit_diff(
    repo: str,
    sha: str,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
) -> str:
    disk = cache if cache is not None else gh_client.DiskCache()
    return disk.get_or_fetch(
        ("commit_diff", repo, sha),
        lambda: gh("api", f"repos/{repo}/commits/{sha}", "-H", "Accept: application/vnd.github.diff"),
        no_cache=no_cache,
    )


def compare_diff(
    repo: str,
    base: str,
    head: str,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
) -> str:
    return replay_digests.fetch_compare_diff(
        repo,
        base,
        head,
        cache=cache,
        no_cache=no_cache,
        gh_fn=gh,
    )


def normalize_pr_text(title: str | None, body: str | None) -> dict[str, str]:
    return replay_digests.normalize_pr_text(title, body)


def diff_digest(diff: str) -> str:
    return replay_digests.diff_digest(diff)


def pr_text_digest(title: str | None, body: str | None) -> str:
    return replay_digests.pr_text_digest(title, body)


def pr_meta(
    repo: str,
    number: int,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    semaphore: threading.Semaphore | None = None,
) -> dict:
    disk = cache if cache is not None else gh_client.DiskCache()

    def _fetch() -> dict:
        pr = gh_json("api", f"repos/{repo}/pulls/{number}", **_sem_kwargs(semaphore))
        if not pr.get("merged_at"):
            raise GitHubError(f"{repo} pull {number} was not merged")
        return {
            "base_sha": pr["base"]["sha"],
            "head_sha": pr["head"]["sha"],
            "merged_at": pr["merged_at"],
            "merge_sha": pr.get("merge_commit_sha"),
            "title": pr["title"],
            "body": pr.get("body") or "",
            "additions": pr["additions"],
            "deletions": pr["deletions"],
            "changed_files": pr["changed_files"],
        }

    return disk.get_or_fetch(("pr_meta", repo, str(number)), _fetch, no_cache=no_cache)


# --- discovery ---------------------------------------------------------------


def merged_prs(
    repo: str,
    *,
    since: str | None = None,
    semaphore: threading.Semaphore | None = None,
) -> list[dict]:
    skw = _sem_kwargs(semaphore)
    if since is None:
        lines = gh(
            "api",
            "--paginate",
            f"repos/{repo}/pulls?state=closed&per_page=100",
            "--jq",
            ".[] | select(.merged_at) | {number, title, body, mergedAt: .merged_at}",
            **skw,
        )
        return [json.loads(ln) for ln in lines.splitlines() if ln.strip()]

    out: list[dict] = []
    seen: set[int] = set()
    page = 1
    while True:
        items = gh_json(
            "api",
            f"repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=100&page={page}",
            **skw,
        )
        if not items:
            break
        reached_cutoff = False
        for item in items:
            updated_at = item.get("updated_at")
            if updated_at and updated_at < since:
                reached_cutoff = True
            merged_at = item.get("merged_at")
            number = item["number"]
            if merged_at and merged_at >= since and number not in seen:
                seen.add(number)
                out.append(
                    {
                        "number": number,
                        "title": item.get("title"),
                        "body": item.get("body"),
                        "mergedAt": merged_at,
                    }
                )
        if len(items) < 100 or reached_cutoff:
            break
        page += 1
    return out


def find_candidates(prs: list[dict]) -> list[dict]:
    """Pure: pair each fix or revert with the earlier merged pull request it names."""
    by_number = {p["number"]: p for p in prs}
    by_title = {p["title"]: p for p in prs}
    out = []
    for fix in prs:
        text = f"{fix['title']}\n{fix.get('body') or ''}"
        targets: dict[int, str] = {}
        m = _REVERT_TITLE.match(fix["title"])
        if m and m.group(1) in by_title:
            targets[by_title[m.group(1)]["number"]] = "revert"
        for m in _REVERTS_BODY.finditer(text):
            targets[int(m.group(1))] = "revert"
        for m in _FIX_WORDS.finditer(text):
            kind = "revert" if m.group(1).lower().startswith("revert") else "fix"
            targets.setdefault(int(m.group(2)), kind)
        if _FIX_TITLE.search(fix["title"]):
            for m in _TITLE_REF.finditer(fix["title"]):
                targets.setdefault(int(m.group(1)), "fix")
        for number, kind in targets.items():
            orig = by_number.get(number)
            if orig is None or number == fix["number"] or orig["mergedAt"] >= fix["mergedAt"]:
                continue
            snippet = next((ln.strip() for ln in text.splitlines() if f"#{number}" in ln), "")[:200]
            out.append(
                {
                    "pr": number,
                    "title": orig["title"],
                    "fix": {"kind": "pr", "number": fix["number"]},
                    "fix_title": fix["title"],
                    "evidence_kind": kind,
                    "snippet": snippet,
                }
            )
    return out


def discover(repo: str) -> list[dict]:
    return [dict(c, repo=repo) for c in find_candidates(merged_prs(repo))]


_NOT_CODE = re.compile(r"(?i)^(?:docs?|chore|ci|build|style)\b|\bREADME\b|^Revert\b|^sync[: ]")


def control_pool(prs: list[dict], after: str, before: str, exclude: set[int]) -> list[dict]:
    """Pure: merged pull requests in the window that no fix or revert names, oldest first."""
    pool = [
        p
        for p in prs
        if after <= p["mergedAt"] < before and p["number"] not in exclude and not _NOT_CODE.search(p["title"])
    ]
    return sorted(pool, key=lambda p: p["number"])


def has_verdict(
    repo: str,
    sha: str,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    semaphore: threading.Semaphore | None = None,
) -> bool:
    disk = cache if cache is not None else gh_client.DiskCache()

    def _fetch() -> bool:
        runs = gh_json(
            "api",
            f"repos/{repo}/commits/{sha}/check-runs?check_name=Grug%20-%20Elder",
            **_sem_kwargs(semaphore),
        )
        return bool(runs and runs.get("total_count"))

    return disk.get_or_fetch(("has_verdict", repo, sha), _fetch, no_cache=no_cache)


def _check_control_candidate(
    repo: str,
    pr: dict,
    *,
    cache: gh_client.DiskCache,
    no_cache: bool,
    semaphore: threading.Semaphore | None = None,
) -> dict | None:
    skw = _sem_kwargs(semaphore)
    meta = pr_meta(repo, pr["number"], cache=cache, no_cache=no_cache, **skw)
    size = meta["additions"] + meta["deletions"]
    if (
        30 <= size <= 800
        and meta["changed_files"] <= 20
        and has_verdict(repo, meta["head_sha"], cache=cache, no_cache=no_cache, **skw)
    ):
        return {"repo": repo, "pr": pr["number"], "note": pr["title"][:120]}
    return None


def suggest_controls(
    repo: str,
    after: str,
    before: str,
    n: int,
    *,
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    semaphore: threading.Semaphore | None = None,
) -> list[dict]:
    """Clean-control seeds: in-window, mid-sized, code-changing, reviewed by the bot.

    Walks the pool at an even stride so the pick does not cluster in one week,
    and keeps a pull request only when its size is 30 to 800 changed lines in
    at most 20 files and the bot's verdict check exists on its head.
    """
    if gh_workers < 1:
        raise ValueError("gh_workers must be >= 1")
    if n <= 0:
        return []
    prs = merged_prs(repo, since=after, **_sem_kwargs(semaphore))
    named = {c["pr"] for c in find_candidates(prs)}
    pool = control_pool(prs, after, before, named)
    stride = max(1, len(pool) // (n * 3))
    candidates = pool[::stride]
    disk_cache = cache if cache is not None else gh_client.DiskCache()
    out: list[dict] = []
    for start in range(0, len(candidates), gh_workers):
        batch = candidates[start : start + gh_workers]
        picked = gh_client.map_bounded(
            batch,
            lambda p: _check_control_candidate(
                repo,
                p,
                cache=disk_cache,
                no_cache=no_cache,
                semaphore=semaphore,
            ),
            max_workers=gh_workers,
        )
        out.extend(filter(None, picked))
        if len(out) >= n:
            return out[:n]
    return out


# --- build ---------------------------------------------------------------


def _evidence_url(repo: str, fix: dict) -> str:
    if fix["kind"] == "pr":
        return f"https://github.com/{repo}/pull/{fix['number']}"
    return f"https://github.com/{repo}/commit/{fix['sha']}"


def build_case(
    seed: dict,
    *,
    private: bool = False,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
) -> dict:
    repo, number = seed["repo"], int(seed["pr"])
    ckw = _cache_kwargs(cache, no_cache)
    meta = pr_meta(repo, number, **ckw)
    case = {
        "id": f"{repo.split('/')[1]}-{number}",
        "repo": repo,
        "pr": number,
        "kind": "bug" if seed.get("defects") else "clean",
        "base_sha": meta["base_sha"],
        "head_sha": meta["head_sha"],
        "merged_at": meta["merged_at"],
        "size": {
            "additions": meta["additions"],
            "deletions": meta["deletions"],
            "files": meta["changed_files"],
        },
        "defects": [],
    }
    if not private:
        case["replay_digests"] = {
            "diff_sha256": diff_digest(compare_diff(repo, meta["base_sha"], meta["head_sha"], **ckw)),
            "pr_text_sha256": pr_text_digest(meta.get("title", ""), meta.get("body", "")),
        }
    if not seed.get("defects"):
        case["note"] = seed.get("note", "")
        return case
    head = prr_diff.parse_diff(pr_diff(repo, number, **ckw))
    for i, d in enumerate(seed["defects"], 1):
        fix = d["fix"]
        scope = d.get("scope", "lines")
        if d.get("locations"):
            locations, method = [tuple(x) for x in d["locations"]], "curated"
        elif scope == "pr":
            locations, method = prr_diff.whole_pr_locations(head), "whole-pr"
        else:
            fix_text = (
                pr_diff(repo, fix["number"], **ckw)
                if fix["kind"] == "pr"
                else commit_diff(repo, fix["sha"], **ckw)
            )
            locations, method = prr_diff.locate(head, prr_diff.parse_diff(fix_text))
        if not locations:
            raise GitHubError(
                f"{case['id']}: the fix shares no line with the pull request; curate a location"
            )
        case["defects"].append(
            {
                "id": f"d{i}",
                "scope": scope,
                "description": d["description"],
                "evidence": _evidence_url(repo, fix),
                "localized_by": method,
                "locations": [{"path": p, "start": s, "end": e} for p, s, e in locations],
            }
        )
    return case


def fingerprint(path: Path = CASES) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recorded_fingerprint() -> str:
    return SIDECAR.read_text(encoding="utf-8").split()[0]


def verify(path: Path | None = None) -> None:
    """Raise CorpusDrift when the frozen public corpus drifts from corpus.sha256."""
    target = CASES if path is None else path
    if target == CASES and fingerprint(target) != recorded_fingerprint():
        raise CorpusDrift(f"{target} does not match {SIDECAR}")


def load(path: Path = CASES) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def _build_seed(
    seed: dict,
    *,
    private: bool,
    cache: gh_client.DiskCache,
    no_cache: bool,
) -> tuple[dict | None, str | None]:
    try:
        return build_case(seed, private=private, cache=cache, no_cache=no_cache), None
    except (GitHubError, KeyError, ValueError) as exc:
        return None, f"{seed['repo']} {seed.get('pr')}: {exc}"


def _collect_build_results(
    seed_list: list[dict],
    visibility: dict[str, bool],
    built_results: list[tuple[dict | None, str | None]],
    *,
    private: bool,
) -> tuple[list[dict], list[str]]:
    cases: list[dict] = []
    failures: list[str] = []
    built_iter = iter(built_results)
    for seed in seed_list:
        repo = seed["repo"]
        if visibility[repo] != private:
            where = "seeds.private.json" if visibility[repo] else "seeds.json"
            failures.append(f"{repo}: belongs in {where}")
            continue
        case, err = next(built_iter)
        if err is not None:
            failures.append(err)
        elif case is not None:
            cases.append(case)
    return cases, failures


def build(
    private: bool,
    keep_going: bool = False,
    *,
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
) -> int:
    if gh_workers < 1:
        raise ValueError("gh_workers must be >= 1")
    seeds_path, cases_path = (PRIVATE_SEEDS, PRIVATE_CASES) if private else (SEEDS, CASES)
    seed_list = json.loads(seeds_path.read_text(encoding="utf-8"))["cases"]
    repos = list(dict.fromkeys(seed["repo"] for seed in seed_list))
    vis_results = gh_client.map_bounded(repos, is_private, max_workers=gh_workers)
    visibility = dict(zip(repos, vis_results, strict=True))
    disk_cache = cache if cache is not None else gh_client.DiskCache()
    valid_seeds = [seed for seed in seed_list if visibility[seed["repo"]] == private]
    built_results = gh_client.map_bounded(
        valid_seeds,
        lambda s: _build_seed(s, private=private, cache=disk_cache, no_cache=no_cache),
        max_workers=gh_workers,
    )
    cases, failures = _collect_build_results(seed_list, visibility, built_results, private=private)
    for line in failures:
        print(f"{'SKIPPED' if keep_going else 'FAILED'} {line}", file=sys.stderr)
    if failures and not keep_going:
        return 1
    cases.sort(key=lambda c: (c["kind"], c["repo"], c["pr"]))
    body = {"version": 1, "cases": cases}
    cases_path.write_text(json.dumps(body, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    if not private:
        SIDECAR.write_text(f"{fingerprint(cases_path)}  cases.json\n", encoding="utf-8")
    bugs = sum(c["kind"] == "bug" for c in cases)
    print(f"wrote {cases_path.name}: {bugs} bug cases, {len(cases) - bugs} clean controls")
    return 0


def _compute_case_digests(
    case: dict,
    *,
    cache: gh_client.DiskCache,
    no_cache: bool,
) -> tuple[str, dict[str, str]]:
    repo = case["repo"]
    diff = compare_diff(repo, case["base_sha"], case["head_sha"], cache=cache, no_cache=no_cache)
    if not diff.strip():
        raise GitHubError(f"{case['id']}: empty compare diff")
    meta = pr_meta(repo, int(case["pr"]), cache=cache, no_cache=no_cache)
    return case["id"], {
        "diff_sha256": diff_digest(diff),
        "pr_text_sha256": pr_text_digest(meta.get("title", ""), meta.get("body", "")),
    }


def generate_replay_digests(
    *,
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    out_path: Path | None = None,
) -> int:
    """Generate replay_digests.json for all public cases without touching cases.json or corpus.sha256."""
    if gh_workers < 1:
        raise ValueError("gh_workers must be >= 1")
    verify()
    cases = load(CASES)
    repos = list(dict.fromkeys(c["repo"] for c in cases))
    vis_results = gh_client.map_bounded(repos, is_private, max_workers=gh_workers)
    private_repos = [repo for repo, priv in zip(repos, vis_results, strict=True) if priv]
    if private_repos:
        for repo in private_repos:
            print(f"FAILED {repo}: private repository cannot enter replay_digests.json", file=sys.stderr)
        return 1
    disk_cache = cache if cache is not None else gh_client.DiskCache()
    pairs = gh_client.map_bounded(
        cases,
        lambda c: _compute_case_digests(c, cache=disk_cache, no_cache=no_cache),
        max_workers=gh_workers,
    )
    target = REPLAY_DIGESTS if out_path is None else out_path
    replay_digests.write_sidecar(dict(pairs), target)
    print(f"wrote {target.name}: {len(pairs)} public case digests")
    return 0


def check_replay_digests(
    *,
    cases_path: Path | None = None,
    digests_path: Path | None = None,
) -> int:
    """Verify replay_digests.json covers every public case with valid SHA-256 digests."""
    cases = load(CASES if cases_path is None else cases_path)
    target = REPLAY_DIGESTS if digests_path is None else digests_path
    try:
        digests = replay_digests.load_sidecar(target)
    except replay_digests.ReplayDigestError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    errors = replay_digests.check_sidecar_coverage(cases, digests)
    if errors:
        for err in errors:
            print(f"FAILED {err}", file=sys.stderr)
        return 1
    print(f"replay digests sidecar covers all {len(cases)} public cases")
    return 0


def _add_gh_workers_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gh-workers",
        type=int,
        default=gh_client.DEFAULT_WORKERS,
        help="concurrent GitHub fetches (default %(default)s)",
    )


def _add_gh_args(parser: argparse.ArgumentParser) -> None:
    _add_gh_workers_arg(parser)
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass GitHub disk cache reads and refresh cached entries",
    )


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("discover")
    d.add_argument("--repo", action="append", required=True)
    d.add_argument("--out", type=Path, required=True)
    _add_gh_workers_arg(d)
    c = sub.add_parser("controls")
    c.add_argument("--repo", action="append", required=True)
    c.add_argument("--after", required=True, help="ISO date: earliest merge")
    c.add_argument("--before", required=True, help="ISO date: latest merge, months before today")
    c.add_argument("--n", type=int, default=3, help="controls per repository")
    c.add_argument("--out", type=Path, required=True)
    _add_gh_args(c)
    b = sub.add_parser("build")
    b.add_argument("--private", action="store_true")
    b.add_argument("--keep-going", action="store_true", help="write the cases that built and list the rest")
    _add_gh_args(b)
    dg = sub.add_parser("digests")
    dg.add_argument(
        "--check",
        action="store_true",
        help="verify replay_digests.json covers all public cases without fetching",
    )
    _add_gh_args(dg)
    sub.add_parser("check")
    return ap


def _run_discover(args: argparse.Namespace) -> int:
    workers = getattr(args, "gh_workers", gh_client.DEFAULT_WORKERS)
    per_repo = gh_client.map_bounded(args.repo, discover, max_workers=workers)
    found = [c for items in per_repo for c in items]
    args.out.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(f"{len(found)} candidates -> {args.out}")
    return 0


def _run_controls(args: argparse.Namespace) -> int:
    disk_cache = gh_client.DiskCache()
    sem = threading.Semaphore(args.gh_workers)
    per_repo = gh_client.map_bounded(
        args.repo,
        lambda repo: suggest_controls(
            repo,
            args.after,
            args.before,
            args.n,
            gh_workers=args.gh_workers,
            cache=disk_cache,
            no_cache=args.no_cache,
            semaphore=sem,
        ),
        max_workers=args.gh_workers,
    )
    found = [item for items in per_repo for item in items]
    args.out.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(f"{len(found)} controls -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    if getattr(args, "gh_workers", 1) < 1:
        ap.error("--gh-workers must be >= 1")
    if args.cmd == "discover":
        return _run_discover(args)
    if args.cmd == "controls":
        return _run_controls(args)
    if args.cmd == "build":
        return build(
            args.private,
            args.keep_going,
            gh_workers=args.gh_workers,
            cache=gh_client.DiskCache(),
            no_cache=args.no_cache,
        )
    if args.cmd == "digests":
        if args.check:
            return check_replay_digests()
        return generate_replay_digests(
            gh_workers=args.gh_workers,
            cache=gh_client.DiskCache(),
            no_cache=args.no_cache,
        )
    ok = fingerprint() == recorded_fingerprint()
    print("corpus matches its sidecar" if ok else "corpus drifted from corpus.sha256")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
