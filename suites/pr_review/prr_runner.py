#!/usr/bin/env python3
"""Score the review bot on the pr_review corpus.

    uv run python prr_runner.py --historical --grug-sha <sha> --out results/<date>-<sha>.json [--gh-workers 6] [--no-cache]
    uv run python prr_runner.py --historical --private ...     # add the gitignored private overlay
    uv run python prr_runner.py --findings replay.json --grug-sha <sha> --out results/x.json [--allow-partial]
    uv run python prr_runner.py --rescore results/<date>-<sha>.json

`--historical` reads what the bot posted on each corpus pull request before
it merged (`prr_history.py`). Use `--gh-workers` to control concurrent GitHub
reads and `--no-cache` to bypass and refresh GitHub disk cache entries. A
historical degraded verdict is mapped to `status: error` with a `degraded:`
message and left out of every denominator.

`--findings` scores a findings file from any replay of the reviewer, in this
shape:

    {"cases": {"<case id>": {"findings": [{"path", "line", "severity", "text"}],
                              "verdict_seconds": 41}}}

A case may instead carry `"status": "error"` and an `"error"` line (a replay
that was degraded, partial, unreadable, or hit `input drift:`): it is listed,
left out of every denominator and makes the run exit 1. Any corpus case absent
from the findings file is marked `not-replayed` and exits 1 unless
`--allow-partial` is set. `prr_replay.py` writes this file.

`--rescore` re-grades a stored result from the findings it recorded and the
current corpus, and exits 1 when the summary differs from the stored one.

Exit status: 0 when every case was read, 1 when any case could not be read
or was `not-replayed` without `--allow-partial` (the case is listed and left
out of every denominator, never scored as a miss), 2 on bad arguments.

The written file holds per-case detail for public repositories only. Cases
from the private overlay are summarized in aggregate; their detail goes to a
gitignored `results/collected-private-*.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import prr_corpus as corpus
import prr_score as score

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_freeze  # noqa: E402
import elder_verdict  # noqa: E402
import gh_client  # noqa: E402
import provenance  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def to_case(raw: dict) -> score.Case:
    return score.Case(
        id=raw["id"],
        kind=raw["kind"],
        defects=tuple(
            score.Defect(
                id=d["id"],
                scope=d["scope"],
                locations=tuple(score.Location(x["path"], x["start"], x["end"]) for x in d["locations"]),
                description=d.get("description", ""),
                evidence=d.get("evidence", ""),
            )
            for d in raw["defects"]
        ),
    )


def to_findings(rows: list[dict]) -> list[score.Finding]:
    return [
        score.Finding(
            path=r["path"],
            line=r.get("line"),
            severity=r["severity"],
            text=r.get("text") or r.get("rule", ""),
            rule=r.get("rule", ""),
        )
        for r in rows
    ]


def grade(raw_case: dict, observed: dict, params: dict) -> score.CaseResult:
    """One case: observed is {status, findings, verdict_seconds, ...} from history or replay."""
    case = to_case(raw_case)
    status = observed.get("status", "scored")
    if status != "scored":
        return score.CaseResult(case=case, score=None, verdict_seconds=None, status=status)
    s = score.score_case(case, to_findings(observed["findings"]), **params)
    return score.CaseResult(case=case, score=s, verdict_seconds=observed.get("verdict_seconds"))


def observe_history(
    raw_case: dict,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    semaphore: threading.Semaphore | None = None,
) -> dict:
    import prr_history

    got = prr_history.collect(
        raw_case["repo"],
        raw_case["pr"],
        raw_case["head_sha"],
        raw_case["merged_at"],
        cache=cache,
        no_cache=no_cache,
        semaphore=semaphore,
    )
    verdict = got["verdict"]
    if verdict is None and not got["findings"]:
        return {"status": "unreviewed", "findings": [], "verdict": None, "pushed_at": got["pushed_at"]}
    if verdict and verdict.get("degraded"):
        title = verdict.get("title") or "degraded review"
        return {
            "status": "error",
            "error": f"degraded: {title}",
            "findings": [],
            "verdict": verdict,
            "pushed_at": got["pushed_at"],
        }
    seconds = score.time_to_verdict(got["pushed_at"], verdict["completed_at"]) if verdict else None
    return {
        "status": "scored",
        "findings": got["findings"],
        "verdict": verdict,
        "pushed_at": got["pushed_at"],
        "verdict_seconds": seconds,
    }


def breakdown(results: list[score.CaseResult], key) -> dict:
    groups: dict[str, list[score.CaseResult]] = {}
    for r in results:
        groups.setdefault(key(r), []).append(r)
    return {k: score.summarize(v) for k, v in sorted(groups.items())}


def scope_of(r: score.CaseResult) -> str:
    if r.case.kind == "clean":
        return "clean"
    return "pr" if all(d.scope == "pr" for d in r.case.defects) else "lines"


def case_record(raw: dict, observed: dict, result: score.CaseResult) -> dict:
    rec = {
        "id": raw["id"],
        "repo": raw["repo"],
        "pr": raw["pr"],
        "kind": raw["kind"],
        "status": result.status,
        "findings": observed.get("findings", []),
        "verdict": observed.get("verdict"),
        "pushed_at": observed.get("pushed_at"),
        "verdict_seconds": observed.get("verdict_seconds"),
    }
    if observed.get("error"):
        rec["error"] = observed["error"]
    if result.score is not None:
        rec.update(
            caught=list(result.score.caught),
            missed=list(result.score.missed),
            false_positives=result.score.false_positives,
            below_threshold=result.score.below_threshold,
        )
    return rec


def run(
    cases: list[dict],
    observe,
    params: dict,
    *,
    workers: int = 1,
    allow_partial: bool = False,
) -> tuple[list[dict], list[score.CaseResult], list[str]]:
    def _one(raw: dict) -> tuple[dict, score.CaseResult, str | None]:
        err: str | None = None
        try:
            observed = observe(raw)
        except (corpus.GitHubError, KeyError, ValueError) as exc:
            err = f"{raw['id']}: {exc}"
            observed = {"status": "error", "findings": []}
        else:
            status = observed.get("status")
            if status == "error":
                # A replay or historical run that could not review the case: reported, never a miss.
                err = f"{raw['id']}: {observed.get('error', 'review failed')}"
            elif status == "not-replayed" and not allow_partial:
                err = f"{raw['id']}: not replayed (pass --allow-partial to allow partial findings)"
        result = grade(raw, observed, params)
        return case_record(raw, observed, result), result, err

    outcomes = gh_client.map_bounded(cases, _one, max_workers=workers)
    records = [rec for rec, _, _ in outcomes]
    results = [res for _, res, _ in outcomes]
    errors = [err for _, _, err in outcomes if err is not None]
    return records, results, errors


def summary_block(results: list[score.CaseResult]) -> dict:
    return {
        "all": score.summarize(results),
        "by_scope": breakdown(results, scope_of),
    }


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


def rescore(path: Path, *, allow_unfrozen: bool = False) -> int:
    try:
        verification = _verify_pr_review_corpus(allow_unfrozen=allow_unfrozen)
    except (corpus_freeze.CorpusFreezeError, corpus_freeze.ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    stored = json.loads(path.read_text(encoding="utf-8"))
    if not allow_unfrozen:
        recorded_sha = stored.get("corpus_sha256")
        active_sha = verification.expected_digest
        if not isinstance(recorded_sha, str) or recorded_sha != active_sha:
            print(
                f"stored corpus_sha256 ({recorded_sha!r}) does not match active "
                f"suites/pr_review/corpus.sha256 ({active_sha!r}); pass --allow-unfrozen to override",
                file=sys.stderr,
            )
            return 1
    by_id = {c["id"]: c for c in corpus.load()}
    results = []
    stale_degraded: list[str] = []
    for rec in stored["cases"]:
        verdict = rec.get("verdict")
        is_degraded = isinstance(verdict, dict) and elder_verdict.is_degraded_title(verdict.get("title"))
        if is_degraded and rec["status"] != "error":
            stale_degraded.append(rec["id"])
        observed = {
            "status": "error" if is_degraded else rec["status"],
            "findings": [] if is_degraded else rec["findings"],
            "verdict_seconds": None if is_degraded else rec.get("verdict_seconds"),
        }
        results.append(grade(by_id[rec["id"]], observed, stored["params"]))
    again = summary_block(results)
    if stale_degraded:
        print(
            f"stored cases have degraded verdicts not marked as error: {', '.join(stale_degraded)}",
            file=sys.stderr,
        )
        return 1
    if again != stored["summary"]["public"]:
        print("stored summary does not match a re-grade of its own findings", file=sys.stderr)
        return 1
    print(json.dumps(again["all"], indent=1))
    return 0


def _make_historical_observer(*, no_cache: bool, gh_workers: int):
    disk_cache = gh_client.DiskCache()
    gh_semaphore = threading.Semaphore(gh_workers) if gh_workers > 1 else None

    def observe(raw: dict) -> dict:
        return observe_history(
            raw,
            cache=disk_cache,
            no_cache=no_cache,
            semaphore=gh_semaphore,
        )

    return observe


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--historical", action="store_true")
    mode.add_argument("--findings", type=Path)
    mode.add_argument("--rescore", type=Path)
    ap.add_argument("--private", action="store_true", help="also score the gitignored private overlay")
    ap.add_argument(
        "--grug-sha", default="", help="the reviewer revision measured (historical: today's main)"
    )
    ap.add_argument("--threshold", default="medium")
    ap.add_argument("--pr-threshold", default="high")
    ap.add_argument("--slack", type=int, default=3)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--gh-workers",
        type=int,
        default=gh_client.DEFAULT_WORKERS,
        help="concurrent GitHub reads in --historical mode (default %(default)s)",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass GitHub disk cache reads and refresh cached entries",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="allow missing cases in --findings mode without failing the run",
    )
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        default=False,
        help="allow running when suites/pr_review/corpus.sha256 is missing or drifted (records frozen=false)",
    )
    provenance.add_decoding_args(ap)
    return ap


def _load_findings_observer(findings_path: Path):
    findings_doc = json.loads(findings_path.read_text(encoding="utf-8"))
    replay_cases = findings_doc["cases"]

    def observe(raw: dict) -> dict:
        got = replay_cases.get(raw["id"])
        if got is None:
            return {"status": "not-replayed", "findings": []}
        return {"status": "scored", **got}

    return observe, findings_doc


def _build_run_provenance(
    args: argparse.Namespace,
    *,
    mode: str,
    corpus_digest: str,
    params: dict[str, object],
    decoding: provenance.DecodingConfig,
    findings_doc: dict | None,
    corpus_verification: corpus_freeze.VerificationResult | None = None,
) -> dict[str, object]:
    src_prov = findings_doc.get("provenance") if isinstance(findings_doc, dict) else None
    src_models = findings_doc.get("models") if isinstance(findings_doc, dict) else None
    effective_decoding: provenance.DecodingConfig | dict[str, object] = (
        src_prov["decoding"]
        if isinstance(src_prov, dict) and isinstance(src_prov.get("decoding"), dict)
        else decoding
    )
    endpoint_url = (
        src_prov.get("endpoint")
        if isinstance(src_prov, dict) and isinstance(src_prov.get("endpoint"), str)
        else None
    )
    if isinstance(src_prov, dict) and isinstance(src_prov.get("model"), str) and src_prov["model"]:
        model_name = src_prov["model"]
    else:
        model_name = "elder-historical" if mode == "historical" else "replay"
    runner_params: dict[str, object] = {
        "mode": mode,
        "grug_sha": args.grug_sha,
        "params": params,
        "private": bool(args.private),
        "allow_partial": bool(args.allow_partial),
        "allow_unfrozen": bool(getattr(args, "allow_unfrozen", False)),
        "gh_workers": args.gh_workers,
    }
    if isinstance(src_models, dict):
        runner_params["models"] = src_models
    prov = provenance.build_provenance(
        suite="pr_review",
        model=model_name,
        decoding=effective_decoding,
        endpoint_url=endpoint_url,
        corpus_sha256=corpus_digest,
        runner_params=runner_params,
    )
    if corpus_verification is not None:
        prov["frozen"] = corpus_verification.frozen
        prov["corpus_freeze"] = corpus_verification.to_dict()
    return prov


def _verify_corpus_for_run(*, allow_unfrozen: bool) -> corpus_freeze.VerificationResult | None:
    """Verify the pr_review corpus before a run; print error and return None on freeze failure."""
    if not allow_unfrozen and corpus.CASES != (HERE / "cases.json"):
        corpus.verify()
    try:
        return _verify_pr_review_corpus(allow_unfrozen=allow_unfrozen)
    except (corpus_freeze.CorpusFreezeError, corpus_freeze.ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return None


def _validate_run_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> provenance.DecodingConfig:
    """Validate CLI arguments for `--historical` / `--findings` runs."""
    try:
        decoding = provenance.decoding_config_from_args(args)
    except ValueError as exc:
        ap.error(str(exc))
    if args.gh_workers < 1:
        ap.error("--gh-workers must be >= 1")
    if not args.out or not args.grug_sha:
        ap.error("--out and --grug-sha are required to record a run")
    return decoding


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    if args.rescore:
        return rescore(args.rescore, allow_unfrozen=args.allow_unfrozen)
    decoding = _validate_run_args(ap, args)
    corpus_verification = _verify_corpus_for_run(allow_unfrozen=args.allow_unfrozen)
    if corpus_verification is None:
        return 2
    params = {"threshold": args.threshold, "pr_threshold": args.pr_threshold, "slack": args.slack}

    findings_doc: dict | None = None
    if args.historical:
        observe = _make_historical_observer(no_cache=args.no_cache, gh_workers=args.gh_workers)
        workers = args.gh_workers
    else:
        observe, findings_doc = _load_findings_observer(args.findings)
        workers = 1

    public_cases = corpus.load()
    records, results, errors = run(
        public_cases,
        observe,
        params,
        workers=workers,
        allow_partial=args.allow_partial,
    )
    mode_name = "historical" if args.historical else "replay"
    corpus_digest = corpus_verification.actual_digest
    out: dict[str, object] = {
        "suite": "pr_review",
        "mode": mode_name,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "grug_sha": args.grug_sha,
        "corpus_sha256": corpus_digest,
        "frozen": corpus_verification.frozen,
        "params": params,
        "provenance": _build_run_provenance(
            args,
            mode=mode_name,
            corpus_digest=corpus_digest,
            params=params,
            decoding=decoding,
            findings_doc=findings_doc,
            corpus_verification=corpus_verification,
        ),
        "summary": {"public": summary_block(results)},
        "cases": records,
    }
    if isinstance(findings_doc, dict) and isinstance(findings_doc.get("models"), dict):
        out["models"] = findings_doc["models"]
    if args.private and corpus.PRIVATE_CASES.exists():
        p_records, p_results, p_errors = run(
            corpus.load(corpus.PRIVATE_CASES),
            observe,
            params,
            workers=workers,
            allow_partial=args.allow_partial,
        )
        errors += [f"private case {i + 1}: read failed" for i, _ in enumerate(p_errors)]
        out["summary"]["private_overlay"] = summary_block(p_results)
        private_out = RESULTS / f"collected-private-{out['date']}.json"
        private_out.write_text(json.dumps({"cases": p_records}, indent=1) + "\n", encoding="utf-8")
        for line in p_errors:
            print(f"ERROR (private) {line}", file=sys.stderr)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"]["public"]["all"], indent=1))
    for line in errors:
        print(f"ERROR {line}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
