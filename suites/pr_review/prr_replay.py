#!/usr/bin/env python3
"""Replay today's reviewer on each pr_review case and write a findings file.

    LR_GATEWAY_URL=<gateway base url> uv run python prr_replay.py --grug ../../../grug --live --out replay.json [--only <id1,id2>] [--workers 2] [--seed 0] [--cache <dir>] [--gh-workers 6] [--no-cache]
    uv run python prr_runner.py --findings replay.json --grug-sha <grug sha> --out results/<date>-<sha7>.json [--allow-partial]

Historical mode (`prr_history.py`) scores what each deployed reviewer version
posted at the time. This command runs the reviewer checked out at `--grug` on
every case instead, so the score belongs to one revision. The review itself
is the checkout's own `dispatch_code_review`, driven by
`suites/lane_review/lr_pipeline.py`; nothing of the review is reimplemented
here. This module only builds the stand-in pull request for each case and
shapes the output.

Each case's diff is fetched at run time from its base and head sha
(`compare`), together with the pull request's title and body, so no diff is
committed. Before calling the reviewer, `_verify_replay_digests` checks the
fetched diff and pull request text against `suites/pr_review/replay_digests.json`
(or inline `replay_digests`) fail-closed and writes `status: error` on missing
digests or `input drift:` mismatch. Pass `--allow-unverified` only for unpinned
local experiments. A case whose diff cannot be read is also recorded as an error.

Flags: `--only` replays comma-separated case ids (score subsets with
`prr_runner.py --findings ... --allow-partial`), `--workers` sets concurrent
case reviews, `--seed` sets the deterministic replay seed, `--cache` sets the
model reply cache directory (default `<repo-root>/.cache/pr_review`),
`--gh-workers` sets concurrent GitHub fetches, and `--no-cache` bypasses and
refreshes GitHub disk cache entries.

Cost: the replay runs on the routes the reviewer can reach without a paid
key (`lr_pipeline.py` blanks every keyed tier and blocks every host but the
inference gateway), at batch priority. It is a live replay and a long one,
so it is off unless asked: without `--live` this command exits 2 and does
nothing. Model replies are cached under `--cache`, so a rerun calls no model.

Output, the shape `prr_runner.py --findings` reads:

    {"grug_sha": "...",
     "cases": {"<case id>": {"status": "scored", "findings": [...], "verdict_seconds": 41},
               "<case id>": {"status": "error", "error": "degraded: ...", "findings": []}}}

`verdict_seconds` is the wall time of that case's review call. A degraded or
partial review, a review that published nothing, a crashed dispatch, an
unreadable diff, and an `input drift:` mismatch are all `status: error`: the
runner leaves them out of every denominator and exits 1, so none of them can
read as a miss.

Private repositories are not replayed: the corpus's private overlay stays on
the historical path.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import inspect
import json
import os
import queue
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import prr_corpus as corpus

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_freeze  # noqa: E402
import gh_client  # noqa: E402
import provenance  # noqa: E402
import replay_digests  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = HERE.parents[1] / ".cache" / "pr_review"
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.M)


def compare_diff(
    repo: str,
    base: str,
    head: str,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    semaphore: threading.Semaphore | None = None,
) -> str:
    """The diff between two shas, as GitHub renders it."""
    return replay_digests.fetch_compare_diff(
        repo,
        base,
        head,
        cache=cache,
        no_cache=no_cache,
        gh_fn=corpus.gh,
        semaphore=semaphore,
    )


def pr_text(
    repo: str,
    number: int,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    semaphore: threading.Semaphore | None = None,
) -> dict:
    disk = cache if cache is not None else gh_client.DiskCache()

    def _fetch() -> dict:
        pr = gh_client.call_with_semaphore(
            corpus.gh_json,
            "api",
            f"repos/{repo}/pulls/{number}",
            semaphore=semaphore,
        )
        return {"title": pr.get("title") or "", "body": pr.get("body") or ""}

    return disk.get_or_fetch(("pr_text", repo, str(number)), _fetch, no_cache=no_cache)


def files_of(diff: str) -> list[dict]:
    """The file list a fixture carries, read from the diff. `base_lines` is
    the last base line the diff reaches (the reviewer only needs a base file
    long enough to hold the lines it was shown)."""
    out = []
    for block in re.split(r"(?m)^(?=diff --git )", diff):
        m = re.match(r"diff --git a/(.+?) b/(.+?)\n", block)
        if not m:
            continue
        old, new = m.groups()
        if "\nnew file mode" in block:
            status = "added"
        elif "\ndeleted file mode" in block:
            status = "removed"
        elif old != new:
            status = "renamed"
        else:
            status = "modified"
        reach = 0
        for h in _HUNK.finditer(block):
            reach = max(reach, int(h.group(1)) + max(int(h.group(2) or 1) - 1, 0))
        out.append(
            {
                "path": new,
                "status": status,
                "base_lines": None if status == "added" else reach,
                "previous_path": old if old != new else None,
            }
        )
    return out


def fixture_of(case: dict, diff: str, text: dict) -> dict:
    """The stand-in pull request `lr_pipeline` reviews for one case."""
    return {
        "id": case["id"],
        "label": "DAMAGING" if case["kind"] == "bug" else "GOOD",
        "classes": [],
        "repo": case["repo"],
        "pr_number": int(case["pr"]),
        "title": text["title"],
        "body": text["body"],
        "diff": diff,
        "files": files_of(diff),
        "linked": [],
    }


def finding_row(f) -> dict:
    """One published finding as a `--findings` row."""
    severity = getattr(f.severity, "value", f.severity)
    return {
        "path": f.file,
        "line": f.line,
        "severity": str(severity),
        "text": f.message,
        "rule": f.rule_name,
    }


def _verify_replay_digests(
    case: dict,
    diff: str,
    text: dict,
    digests: dict[str, dict[str, str]] | None,
    *,
    allow_unverified: bool = False,
) -> str | None:
    return replay_digests.verify_case_digests(
        case,
        diff,
        text,
        digests,
        require_pr_text=True,
        allow_unverified=allow_unverified,
    )


_FETCH_RESULT = object()
_FETCH_ERROR = object()
_FETCH_DONE = object()


def _fetch_pair(
    case: dict,
    fetch_diff: Callable[..., str],
    fetch_text: Callable[..., dict],
    semaphore: threading.Semaphore | None,
) -> tuple[str, dict]:
    if semaphore is None:
        diff = fetch_diff(case["repo"], case["base_sha"], case["head_sha"])
        if not diff.strip():
            raise corpus.GitHubError("empty diff")
        text = fetch_text(case["repo"], case["pr"])
        return diff, text
    with ThreadPoolExecutor(max_workers=2) as pair_pool:
        diff_fut = pair_pool.submit(
            gh_client.call_with_semaphore,
            fetch_diff,
            case["repo"],
            case["base_sha"],
            case["head_sha"],
            semaphore=semaphore,
        )
        text_fut = pair_pool.submit(
            gh_client.call_with_semaphore,
            fetch_text,
            case["repo"],
            case["pr"],
            semaphore=semaphore,
        )
        try:
            diff = diff_fut.result()
            if not diff.strip():
                text_fut.cancel()
                raise corpus.GitHubError("empty diff")
            text = text_fut.result()
            return diff, text
        except BaseException:
            diff_fut.cancel()
            text_fut.cancel()
            raise


def _fetch_case(
    case: dict,
    fetch_diff: Callable[[str, str, str], str],
    fetch_text: Callable[[str, int], dict],
    digests: dict[str, dict[str, str]] | None,
    semaphore: threading.Semaphore | None,
    *,
    allow_unverified: bool = False,
) -> tuple[str, dict | None, dict | None]:
    try:
        diff, text = _fetch_pair(case, fetch_diff, fetch_text, semaphore)
        drift = _verify_replay_digests(case, diff, text, digests, allow_unverified=allow_unverified)
        if drift is not None:
            return case["id"], None, {"status": "error", "error": drift, "findings": []}
        fixture = fixture_of(case, diff, text)
        return case["id"], fixture, None
    except corpus.GitHubError as exc:
        return case["id"], None, {"status": "error", "error": f"unreadable: {exc}", "findings": []}


def _review_row(got) -> dict:
    if got.error:
        return {"status": "error", "error": got.error, "findings": []}
    return {
        "status": "scored",
        "findings": [finding_row(f) for f in got.findings],
        "verdict_seconds": got.seconds,
    }


def _next_stream_fixture(
    inbox: queue.Queue,
    rows: dict[str, dict],
) -> tuple[str, dict] | None:
    while True:
        kind, payload = inbox.get()
        if kind is _FETCH_DONE:
            return None
        if kind is _FETCH_ERROR:
            raise payload
        cid, fixture, err = payload
        if err is not None:
            rows[cid] = err
        elif fixture is not None:
            return cid, fixture


class _Countdown:
    """Lock-guarded countdown that reports when the final item finishes."""

    def __init__(self, total: int) -> None:
        self._lock = threading.Lock()
        self._remaining = total

    def decrement_is_last(self) -> bool:
        with self._lock:
            self._remaining -= 1
            return self._remaining == 0


class _StreamingReview:
    """Typed callable wrapper marking a reviewer that consumes fixtures lazily."""

    def __init__(
        self, fn: Callable[[Iterable[dict]], list], *, meta: dict[str, object] | None = None
    ) -> None:
        self._fn = fn
        self.meta: dict[str, object] = meta if meta is not None else {}

    def __call__(self, fixtures: Iterable[dict]) -> list:
        return self._fn(fixtures)


def _start_fetch_stream(
    cases: list[dict],
    fetch_one: Callable[[dict], tuple[str, dict | None, dict | None]],
    gh_workers: int,
    inbox: queue.Queue,
    stop_event: threading.Event,
) -> ThreadPoolExecutor:
    pool = ThreadPoolExecutor(max_workers=max(1, min(gh_workers, len(cases))))
    if not cases:
        inbox.put((_FETCH_DONE, None))
        return pool
    countdown = _Countdown(len(cases))

    def _run_case(case: dict) -> None:
        try:
            if not stop_event.is_set():
                inbox.put((_FETCH_RESULT, fetch_one(case)))
        except BaseException as exc:
            stop_event.set()
            inbox.put((_FETCH_ERROR, exc))
        finally:
            if countdown.decrement_is_last():
                inbox.put((_FETCH_DONE, None))

    for case in cases:
        pool.submit(_run_case, case)
    return pool


def _replay_stream(
    cases: list[dict],
    review: Callable[[Iterable[dict]], list],
    fetch_one: Callable[[dict], tuple[str, dict | None, dict | None]],
    gh_workers: int,
) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    inbox: queue.Queue = queue.Queue()
    stop_event = threading.Event()
    pool = _start_fetch_stream(cases, fetch_one, gh_workers, inbox, stop_event)
    try:
        first = _next_stream_fixture(inbox, rows)
        if first is not None:
            submitted_ids: list[str] = []

            def _fixture_stream() -> Iterator[dict]:
                item: tuple[str, dict] | None = first
                while item is not None:
                    cid, fixture = item
                    submitted_ids.append(cid)
                    yield fixture
                    item = _next_stream_fixture(inbox, rows)

            reviews = review(_fixture_stream())
            for cid, got in zip(submitted_ids, reviews, strict=True):
                rows[cid] = _review_row(got)
    finally:
        stop_event.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return {case["id"]: rows[case["id"]] for case in cases}


def replay(
    cases: list[dict],
    review: Callable[[Iterable[dict]], list],
    fetch_diff: Callable[[str, str, str], str] = compare_diff,
    fetch_text: Callable[[str, int], dict] = pr_text,
    *,
    gh_workers: int = gh_client.DEFAULT_WORKERS,
    digests: dict[str, dict[str, str]] | None = None,
    allow_unverified: bool = False,
    stream: bool | None = None,
) -> dict[str, dict]:
    """Findings-file rows for every case.

    `review` takes the fetched fixtures and returns one `lr_pipeline.Review`
    per fixture, in order. A case that cannot be fetched or whose inputs lack
    pinned SHA-256 digests or drifted from them never reaches it unless
    `allow_unverified=True`.

    When `stream` is `True` (or `None` and `review` is a `_StreamingReview`,
    such as the callable returned by `_pipeline_review`), `review` receives a
    lazy `Iterable[dict]` that yields each fixture as soon as its fetch
    completes so reviews overlap with remaining fetches. Otherwise `replay`
    materializes a `list[dict]` before calling `review`."""
    if gh_workers < 1:
        raise ValueError("gh_workers must be >= 1")
    if not cases:
        return {}
    resolved_digests = digests
    if resolved_digests is None and not allow_unverified and corpus.REPLAY_DIGESTS.is_file():
        resolved_digests = replay_digests.load_sidecar(corpus.REPLAY_DIGESTS)
    semaphore = threading.Semaphore(gh_workers) if gh_workers > 1 else None

    def _fetch_one(case: dict) -> tuple[str, dict | None, dict | None]:
        return _fetch_case(
            case,
            fetch_diff,
            fetch_text,
            resolved_digests,
            semaphore,
            allow_unverified=allow_unverified,
        )

    use_stream = isinstance(review, _StreamingReview) if stream is None else stream
    if use_stream:
        return _replay_stream(cases, review, _fetch_one, gh_workers)

    rows: dict[str, dict] = {}
    fixtures: list[dict] = []
    for cid, fixture, err in gh_client.map_bounded(cases, _fetch_one, max_workers=gh_workers):
        if err is not None:
            rows[cid] = err
        elif fixture is not None:
            fixtures.append(fixture)
    reviews = review(fixtures) if fixtures else []
    for fixture, got in zip(fixtures, reviews, strict=True):
        rows[fixture["id"]] = _review_row(got)
    return {case["id"]: rows[case["id"]] for case in cases}


def grug_sha(grug: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(grug), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def _load_lr_pipeline() -> ModuleType:
    """Load `lr_pipeline` without adding `suites/lane_review` onto `sys.path`."""
    existing = sys.modules.get("lr_pipeline")
    if existing is not None:
        return existing
    module_path = HERE.parent / "lane_review" / "lr_pipeline.py"
    spec = importlib.util.spec_from_file_location("lr_pipeline", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load lr_pipeline from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["lr_pipeline"] = module
    spec.loader.exec_module(module)
    return module


def _call_replay_reviews(
    lr_pipeline: ModuleType,
    args: argparse.Namespace,
    fixtures: Iterable[dict],
    decoding: provenance.DecodingConfig,
):
    kwargs: dict[str, object] = {
        "gateway_url": os.environ["LR_GATEWAY_URL"],
        "cache_dir": args.cache,
        "workers": args.workers,
        "seed": args.seed,
    }
    params = inspect.signature(lr_pipeline.replay_reviews).parameters
    if "decoding" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs["decoding"] = decoding
    return lr_pipeline.replay_reviews(args.grug, fixtures, **kwargs)


def _pipeline_review(args: argparse.Namespace) -> _StreamingReview:
    lr_pipeline = _load_lr_pipeline()
    resolved_decoding = provenance.decoding_config_from_args(args)
    meta: dict[str, object] = {}

    def review(fixtures: Iterable[dict]) -> list:
        reviews, cache = _call_replay_reviews(lr_pipeline, args, fixtures, resolved_decoding)
        raw_models = getattr(cache, "models", None)
        meta["models"] = dict(sorted(raw_models.items())) if raw_models is not None else {}
        meta["decoding"] = getattr(cache, "decoding", resolved_decoding)
        print(f"model replies: {cache.hits} cached, {cache.misses} new", file=sys.stderr)
        return reviews

    return _StreamingReview(review, meta=meta)


def _primary_replay_model(models: dict[str, int]) -> str:
    if models:
        return max(models.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return "replay"


def _verify_pr_review_corpus(
    *,
    allow_unfrozen: bool = False,
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
) -> corpus_freeze.VerificationResult:
    """Verify the frozen pr_review corpus sidecar unless `--allow-unfrozen` is set."""
    return corpus_freeze.verify_corpus(
        "pr_review",
        manifest_path=manifest_path,
        repo_root=repo_root,
        allow_unfrozen=allow_unfrozen,
    )


def _build_replay_provenance(
    args: argparse.Namespace,
    *,
    resolved_grug_sha: str,
    decoding: provenance.DecodingConfig,
    models: dict[str, int],
    only: list[str] | None,
    corpus_verification: corpus_freeze.VerificationResult | None = None,
) -> dict[str, object]:
    prov = provenance.build_provenance(
        suite="pr_review",
        model=_primary_replay_model(models),
        decoding=decoding,
        endpoint_url=os.environ.get("LR_GATEWAY_URL"),
        corpus_sha256=(
            corpus_verification.actual_digest if corpus_verification is not None else corpus.fingerprint()
        ),
        runner_params={
            "mode": "replay",
            "grug_sha": resolved_grug_sha or None,
            "workers": args.workers,
            "gh_workers": args.gh_workers,
            "only": only,
            "allow_unverified": bool(args.allow_unverified),
            "allow_unfrozen": bool(getattr(args, "allow_unfrozen", False)),
            "models": models,
        },
    )
    if corpus_verification is not None:
        prov["frozen"] = corpus_verification.frozen
        prov["corpus_freeze"] = corpus_verification.to_dict()
    return prov


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grug", type=Path, required=True, help="the reviewer's checkout to replay")
    ap.add_argument("--live", action="store_true", help="run the replay (off unless given)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--workers", type=int, default=2, help="cases reviewed at once")
    provenance.add_decoding_args(ap)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="model reply cache dir")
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
        help="skip SHA-256 replay digest verification (for unpinned local experiments only)",
    )
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        default=False,
        help="allow running when suites/pr_review/corpus.sha256 is missing or drifted (records frozen=false)",
    )
    return ap


def _validate_live_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> provenance.DecodingConfig:
    try:
        decoding = provenance.decoding_config_from_args(args)
    except ValueError as exc:
        ap.error(str(exc))
    if args.gh_workers < 1:
        ap.error("--gh-workers must be >= 1")
    if not (args.grug / "services" / "_shared" / "personas" / "code_reviewer").is_dir():
        ap.error(f"{args.grug} is not a grug checkout (no services/_shared/personas/code_reviewer)")
    if not os.environ.get("LR_GATEWAY_URL"):
        ap.error("--live needs LR_GATEWAY_URL, the inference gateway's base URL")
    return decoding


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    if not args.live:
        print(
            "prr_replay runs the reviewer on every case and takes hours: pass --live to run it",
            file=sys.stderr,
        )
        return 2
    decoding = _validate_live_args(ap, args)
    try:
        corpus_verification = _verify_pr_review_corpus(allow_unfrozen=args.allow_unfrozen)
    except (corpus_freeze.CorpusFreezeError, corpus_freeze.ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    cases = corpus.load()
    only_ids: list[str] | None = None
    if args.only:
        wanted = set(args.only.split(","))
        only_ids = sorted(wanted)
        cases = [c for c in cases if c["id"] in wanted]
    digests = None if args.allow_unverified else replay_digests.load_sidecar(corpus.REPLAY_DIGESTS)
    disk_cache = gh_client.DiskCache()
    reviewer = _pipeline_review(args)
    rows = replay(
        cases,
        reviewer,
        fetch_diff=functools.partial(compare_diff, cache=disk_cache, no_cache=args.no_cache),
        fetch_text=functools.partial(pr_text, cache=disk_cache, no_cache=args.no_cache),
        gh_workers=args.gh_workers,
        digests=digests,
        allow_unverified=args.allow_unverified,
    )
    resolved_grug_sha = grug_sha(args.grug)
    meta = getattr(reviewer, "meta", {})
    answered_models = dict(meta.get("models") or {})
    effective_decoding = meta.get("decoding") or decoding
    assert isinstance(effective_decoding, provenance.DecodingConfig)
    out = {
        "grug_sha": resolved_grug_sha,
        "models": answered_models,
        "frozen": corpus_verification.frozen,
        "provenance": _build_replay_provenance(
            args,
            resolved_grug_sha=resolved_grug_sha,
            decoding=effective_decoding,
            models=answered_models,
            only=only_ids,
            corpus_verification=corpus_verification,
        ),
        "cases": rows,
    }
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    errors = [cid for cid, r in rows.items() if r["status"] == "error"]
    print(f"replayed {len(rows) - len(errors)} of {len(rows)} cases; {len(errors)} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
