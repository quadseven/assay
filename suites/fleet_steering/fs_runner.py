#!/usr/bin/env python3
"""Run the fleet steering regression evals.

    python3 fs_runner.py --check \
        --root path/to/fleet-checkout \
        --root path/to/claude-stuff

    python3 fs_runner.py --root <fleet> --root <claude-stuff> \
        --baseline baseline.json --check --out results/latest.json

    python3 fs_runner.py --fingerprint

The deterministic arm reads the steering tree(s), grades every case, prints
failed cases and baseline regressions to stderr, and exits 1 when `--check` is
set and any case fails or any baseline regression is detected (without
`--check`, grading exits 0; setup or corpus errors exit 2). The optional live
arm (`--engine-url`) asks an OpenAI-compatible endpoint each case's prompt and
grades the reply with the case's `answer`.

Journaling is a seam, not a dependency: when `--journal-cmd` is configured (for
example the fleet pod's `wow-journal`), `--journal` runs `--journal-cmd
"Fleet Scorecard" <line>` and returns once it succeeds; it appends to
`results/fleet_scorecard.jsonl` only as a fallback when `--journal-cmd` is
unset or fails. A public CI runner has no journal command, so it publishes the
artifact and the fleet job journals it.
"""

from __future__ import annotations

import argparse
import difflib
import json
import shlex
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fs_corpus
import fs_grade
import fs_paths
from fs_defaults import DEFAULT_TIMEOUT

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_hash  # noqa: E402 -- must follow the sys.path insert above
from checkpoint import RunCheckpoint  # noqa: E402
from provenance import (  # noqa: E402
    DecodingConfig,
    add_decoding_args,
    build_provenance,
    decoding_config_from_args,
    degrade_decoding_config,
)

HERE = Path(__file__).resolve().parent
DEFAULT_BASELINE = HERE / "baseline.json"
RESULTS = HERE / "results"
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".ruff_cache", ".pytest_cache"}
MAX_FILE_BYTES = 2_000_000


class _DecodingTracker:
    """Thread-safe holder that monotonically merges provider decoding fallbacks."""

    def __init__(self, decoding: DecodingConfig) -> None:
        self._lock = threading.Lock()
        self._decoding = decoding

    @property
    def current(self) -> DecodingConfig:
        with self._lock:
            return self._decoding

    def update(self, effective: DecodingConfig) -> None:
        with self._lock:
            cur = self._decoding
            if effective == cur:
                return
            unsupported: list[str] = []
            if cur.seed_applied and not effective.seed_applied:
                unsupported.append("seed")
            if cur.temperature_applied and not effective.temperature_applied:
                unsupported.append("temperature")
            if unsupported:
                self._decoding = degrade_decoding_config(
                    cur,
                    unsupported_params=unsupported,
                    reason=effective.reason or "provider rejected decoding parameter",
                )


def collect_roots(roots: list[Path], globs: Iterable[str] | None = None) -> list[fs_grade.File]:
    """Every UTF-8 text file under each root, keyed by root name and path."""
    glob_tuple = None if globs is None else tuple(dict.fromkeys(globs))
    files: list[fs_grade.File] = []
    for root in roots:
        if not root.is_dir():
            raise SystemExit(f"root is not a directory: {root}")
        if any(part in SKIP_DIRS for part in root.parts):
            continue
        if glob_tuple is not None and not glob_tuple:
            continue
        include = (
            None
            if glob_tuple is None
            else (
                lambda rel_posix, root_name=root.name: fs_grade.matches_globs(
                    root_name, rel_posix, glob_tuple
                )
            )
        )
        entries = sorted(
            fs_paths.walk_contained_texts(
                root,
                skip_dirs=SKIP_DIRS,
                max_bytes=MAX_FILE_BYTES,
                include=include,
            ),
            key=lambda item: item[0],
        )
        for parts, text in entries:
            files.append(fs_grade.File(root=root.name, path="/".join(parts), text=text))
    return files


def context_for(case: dict, index: list[fs_grade.File] | fs_grade.FileIndex) -> str:
    seen: set[tuple[str, str]] = set()
    chunks: list[str] = []
    for glob in fs_grade.case_globs(case):
        for file in fs_grade.files_for(index, glob):
            key = (file.root, file.path)
            if key in seen:
                continue
            seen.add(key)
            chunks.append(f"## {file.root}/{file.path}\n{file.text}")
    return "\n\n".join(chunks)


def _run_live_case_evidence(
    case: dict,
    index: list[fs_grade.File] | fs_grade.FileIndex,
    args: argparse.Namespace,
    key: str | None,
    transport: Callable[..., dict],
    checkpoint: RunCheckpoint | None = None,
    decoding_tracker: _DecodingTracker | None = None,
) -> tuple[str, list[fs_grade.CheckResult], dict[str, str]]:
    import fs_engine

    case_id = case["id"]
    if checkpoint is not None:
        cached = checkpoint.get(case_id)
        if isinstance(cached, dict) and isinstance(cached.get("reply"), str):
            reply = cached["reply"]
            return case_id, fs_grade.grade_answer(case, reply), {"live_reply": reply}
    messages = fs_engine.build_messages(case, context_for(case, index))
    decoding_token = (
        fs_engine._ACTIVE_DECODING.set(decoding_tracker.current) if decoding_tracker is not None else None
    )
    sink_token = (
        fs_engine._EFFECTIVE_DECODING_SINK.set(decoding_tracker.update)
        if decoding_tracker is not None
        else None
    )
    try:
        reply = fs_engine.complete(
            args.engine_url,
            args.engine_model,
            messages,
            key=key,
            timeout=args.engine_timeout,
            transport=transport,
        )
    except Exception as exc:  # noqa: BLE001 - one bad reply must not hide the rest
        detail = f"engine call failed: {type(exc).__name__}: {exc}"
        return (
            case_id,
            [fs_grade.CheckResult("engine", False, detail)],
            {"live_error": detail},
        )
    finally:
        if sink_token is not None:
            fs_engine._EFFECTIVE_DECODING_SINK.reset(sink_token)
        if decoding_token is not None:
            fs_engine._ACTIVE_DECODING.reset(decoding_token)
    if checkpoint is not None:
        checkpoint.record(case_id, {"reply": reply})
    return case_id, fs_grade.grade_answer(case, reply), {"live_reply": reply}


def _run_live_case(
    case: dict,
    index: list[fs_grade.File] | fs_grade.FileIndex,
    args: argparse.Namespace,
    key: str | None,
    transport: Callable[..., dict],
    checkpoint: RunCheckpoint | None = None,
) -> tuple[str, list]:
    case_id, checks, _evidence = _run_live_case_evidence(case, index, args, key, transport, checkpoint)
    return case_id, checks


def run_live_with_evidence(
    cases: list[dict],
    index: list[fs_grade.File] | fs_grade.FileIndex,
    args: argparse.Namespace,
    *,
    decoding_out: list[DecodingConfig] | None = None,
) -> tuple[dict[str, list[fs_grade.CheckResult]], dict[str, dict[str, str]]]:
    """Run the live arm and return `(live_checks_by_id, live_evidence_by_id)`."""
    import fs_engine

    decoding = decoding_config_from_args(args)
    tracker = _DecodingTracker(decoding)
    key = fs_engine.key_from_env(args.engine_key_env)
    live_cases = [case for case in cases if case.get("answer")]
    if not live_cases:
        if decoding_out is not None:
            decoding_out.append(tracker.current)
        return {}, {}
    file_index = index if isinstance(index, fs_grade.FileIndex) else fs_grade.FileIndex(index)
    jobs = max(1, int(getattr(args, "jobs", 4)))
    checkpoint_path = getattr(args, "checkpoint", None)
    with ExitStack() as stack:
        pool = stack.enter_context(fs_engine.HttpConnectionPool())
        checkpoint: RunCheckpoint | None = None
        if checkpoint_path is not None:
            metadata = {
                "suite": "fleet_steering",
                "engine_url": args.engine_url,
                "engine_model": args.engine_model,
                "cases": [case["id"] for case in live_cases],
            }
            checkpoint = stack.enter_context(RunCheckpoint(checkpoint_path, metadata=metadata))
        if jobs == 1 or len(live_cases) == 1:
            triples = [
                _run_live_case_evidence(
                    case,
                    file_index,
                    args,
                    key,
                    pool.post,
                    checkpoint=checkpoint,
                    decoding_tracker=tracker,
                )
                for case in live_cases
            ]
        else:
            workers = min(jobs, len(live_cases))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        _run_live_case_evidence,
                        case,
                        file_index,
                        args,
                        key,
                        pool.post,
                        checkpoint,
                        tracker,
                    )
                    for case in live_cases
                ]
                triples = [future.result() for future in futures]
    if decoding_out is not None:
        decoding_out.append(tracker.current)
    checks_by_id = {case_id: checks for case_id, checks, _ in triples}
    evidence_by_id = {case_id: evidence for case_id, _, evidence in triples}
    return checks_by_id, evidence_by_id


def run_live(
    cases: list[dict], index: list[fs_grade.File] | fs_grade.FileIndex, args: argparse.Namespace
) -> dict[str, list]:
    checks_by_id, _ = run_live_with_evidence(cases, index, args)
    return checks_by_id


def load_baseline(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_gate(baseline: dict, results: list[fs_grade.CaseResult], subset: bool = False) -> list[str]:
    """Regressions: a case the baseline recorded as passing now fails. A lower
    overall pass rate is a regression too, because a new case that fails is a
    drop even when no old case moved. A filtered run (`subset`) only judges the
    cases it selected, so a hook-only run is not failed by the fleet cases it
    did not read."""
    now = {r.id: r.ok for r in results}
    selected = set(now)
    problems = [
        f"{case_id}: passed in the baseline, fails now"
        for case_id, ok in baseline["cases"].items()
        if case_id in selected and ok and not now[case_id]
    ]
    if not subset:
        rate = fs_grade.pass_rate(results)
        if rate + 1e-9 < float(baseline.get("pass_rate", 0.0)):
            problems.append(f"pass rate dropped: {rate:.3f} < baseline {float(baseline['pass_rate']):.3f}")
    return problems


def write_baseline(path: Path, cases: list[dict], results: list[fs_grade.CaseResult], min_cases: int) -> None:
    data = {
        "version": 1,
        "min_cases": min_cases,
        "pass_rate": round(fs_grade.pass_rate(results), 6),
        "cases": {r.id: r.ok for r in results},
    }
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def render_markdown(results: list[fs_grade.CaseResult], regressions: list[str]) -> str:
    passed = sum(1 for r in results if r.ok)
    lines = [
        "# fleet_steering run",
        "",
        f"{passed}/{len(results)} cases pass ({fs_grade.pass_rate(results):.1%}).",
        "",
        "| Case | Result | Failing check |",
        "|---|---|---|",
    ]
    for result in results:
        failing = next((c for c in result.checks + result.live if not c.ok), None)
        detail = f"{failing.kind}: {failing.detail}" if failing else ""
        lines.append(f"| {result.id} | {'pass' if result.ok else 'FAIL'} | {detail} |")
    if regressions:
        lines += ["", "## Baseline regressions", ""] + [f"- {item}" for item in regressions]
    return "\n".join(lines) + "\n"


def journal(args: argparse.Namespace, results: list[fs_grade.CaseResult]) -> None:
    passed = sum(1 for r in results if r.ok)
    line = (
        f"fleet_steering {datetime.now(UTC).strftime('%Y-%m-%d')}: "
        f"{passed}/{len(results)} cases pass ({fs_grade.pass_rate(results):.1%})"
    )
    command = args.journal_cmd
    if command:
        argv = shlex.split(command) + ["Fleet Scorecard", line]
        try:
            subprocess.run(argv, check=True)
            print(f"journaled to Fleet Scorecard: {line}")
            return
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"journal command failed, keeping the artifact: {exc}", file=sys.stderr)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "fleet_scorecard.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"date": datetime.now(UTC).isoformat(), "line": line}) + "\n")
    print(line)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--root", action="append", type=Path, default=[], help="a steering tree to read; repeatable"
    )
    ap.add_argument("--cases", type=Path, default=fs_corpus.CASES_DIR, help="case directory")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="baseline file for the drop gate")
    ap.add_argument("--no-baseline", action="store_true", help="grade without the baseline drop gate")
    ap.add_argument("--update-baseline", action="store_true", help="rewrite the baseline from this run")
    ap.add_argument(
        "--allow-unfrozen", action="store_true", help="grade a corpus that does not match corpus.sha256"
    )
    ap.add_argument("--update-corpus", action="store_true", help="record the current corpus fingerprint")
    ap.add_argument("--check", action="store_true", help="exit 1 on any failed case or baseline regression")
    ap.add_argument("--min-cases", type=int, default=20, help="fail when the corpus is smaller than this")
    ap.add_argument("--fingerprint", action="store_true", help="print the corpus fingerprint and exit")
    ap.add_argument("--list", action="store_true", help="list case ids and titles and exit")
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ID",
        help="run only these case ids; repeatable. A caller that changes only hooks passes the hook cases.",
    )
    ap.add_argument("--out", type=Path, help="write the full result as JSON")
    ap.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="re-grade a stored result JSON file offline and exit non-zero on mismatch",
    )
    ap.add_argument("--md", type=Path, help="write the summary as markdown")
    ap.add_argument("--journal", action="store_true", help="record the pass rate for Fleet Scorecard")
    ap.add_argument("--journal-cmd", default=None, help="journal command, e.g. wow-journal")
    ap.add_argument(
        "--engine-url", default=None, help="OpenAI-compatible chat-completions URL; enables the live arm"
    )
    ap.add_argument("--engine-model", default="", help="model name for the live arm")
    ap.add_argument("--engine-key-env", default=None, help="environment variable holding the engine key")
    ap.add_argument("--engine-timeout", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="concurrent live-arm requests (default: 4; values below 1 clamp to 1)",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="JSONL checkpoint file for resuming interrupted live-arm runs",
    )
    add_decoding_args(ap)
    args = ap.parse_args(argv)
    try:
        decoding_config_from_args(args)
    except ValueError as exc:
        ap.error(str(exc))
    return args


def _check_corpus_fingerprint(args: argparse.Namespace) -> tuple[str, bool, int | None]:
    """Verify or update the corpus fingerprint sidecar; return (fingerprint, frozen, error_code)."""
    sidecar = args.cases.parent / "corpus.sha256"
    current = fs_corpus.fingerprint(args.cases)
    if args.update_corpus:
        sidecar.write_text(current + "\n", encoding="utf-8")
        return current, True, None
    if args.allow_unfrozen:
        return current, False, None
    try:
        corpus_hash.verify_sidecar(current, sidecar, target=args.cases)
    except fs_corpus.CorpusDrift as exc:
        detail = str(exc)
        if "does not match" in detail:
            print(
                f"corpus.sha256 does not match the cases ({detail}); update it in the same change as the "
                "case (`--update-corpus`) or pass --allow-unfrozen",
                file=sys.stderr,
            )
        else:
            print(
                f"{detail}; update it in the same change as the case (`--update-corpus`) or pass "
                "--allow-unfrozen",
                file=sys.stderr,
            )
        return current, False, 2
    return current, True, None


def _select_cases(args: argparse.Namespace) -> tuple[list[dict] | None, int | None]:
    """Load and filter cases for the run; return (cases, early_exit_code)."""
    cases = fs_corpus.load(args.cases)
    if args.only:
        known = {case["id"] for case in cases}
        unknown = sorted(set(args.only) - known)
        if unknown:
            print(f"unknown case ids: {unknown}", file=sys.stderr)
            return None, 2
        selected = set(args.only)
        cases = [case for case in cases if case["id"] in selected]
    if args.list:
        for case in cases:
            print(f"{case['id']}: {case['title']}")
        return None, 0
    if len(cases) < args.min_cases:
        print(f"corpus has {len(cases)} cases, fewer than --min-cases {args.min_cases}", file=sys.stderr)
        return None, 2
    return cases, None


def _evaluate_baseline(
    args: argparse.Namespace, cases: list[dict], results: list[fs_grade.CaseResult]
) -> list[str]:
    """Compare results against the baseline or update it when requested."""
    regressions: list[str] = []
    if not args.no_baseline and args.baseline.exists() and not args.update_baseline:
        prev = load_baseline(args.baseline)
        if prev.get("min_cases", 0) > len(cases):
            regressions.append(f"corpus shrank: {len(cases)} < baseline {prev['min_cases']}")
        regressions += baseline_gate(prev, results, subset=bool(args.only))
    if args.update_baseline:
        write_baseline(args.baseline, cases, results, args.min_cases)
    return regressions


def _report_results(results: list[fs_grade.CaseResult], regressions: list[str]) -> None:
    """Print pass summary to stdout and failing checks / regressions to stderr."""
    passed = sum(1 for r in results if r.ok)
    print(f"{passed}/{len(results)} cases pass")
    for result in results:
        if result.ok:
            continue
        for check in result.checks + result.live:
            if not check.ok:
                print(f"FAIL {result.id}: {check.kind}: {check.detail} [{check.where}]", file=sys.stderr)
    for item in regressions:
        print(f"REGRESSION {item}", file=sys.stderr)


def _case_output_record(
    result: fs_grade.CaseResult, evidence: Mapping[str, str] | None = None
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": result.id,
        "title": result.title,
        "ok": result.ok,
        "checks": [c.__dict__ for c in result.checks],
        "live": [c.__dict__ for c in result.live],
    }
    if evidence:
        if "live_reply" in evidence:
            record["live_reply"] = evidence["live_reply"]
        if "live_error" in evidence:
            record["live_error"] = evidence["live_error"]
    return record


def _write_outputs(
    args: argparse.Namespace,
    results: list[fs_grade.CaseResult],
    regressions: list[str],
    live_evidence: Mapping[str, Mapping[str, str]] | None = None,
    *,
    corpus_sha256: str | None = None,
    frozen: bool = True,
    decoding: DecodingConfig | None = None,
) -> None:
    """Write optional JSON, markdown, and journal outputs."""
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        evidence_map = live_evidence or {}
        effective_decoding = decoding if decoding is not None else decoding_config_from_args(args)
        provenance = build_provenance(
            suite="fleet_steering",
            model=args.engine_model if args.engine_url else "static",
            decoding=effective_decoding,
            endpoint_url=args.engine_url,
            corpus_sha256=corpus_sha256,
            runner_params={
                "live_arm": bool(args.engine_url),
                "engine_timeout": args.engine_timeout,
                "jobs": getattr(args, "jobs", 4),
                "min_cases": args.min_cases,
                "only": list(args.only),
                "case_count": len(results),
                "frozen": frozen,
            },
        )
        args.out.write_text(
            json.dumps(
                {
                    "cases": [_case_output_record(r, evidence_map.get(r.id)) for r in results],
                    "pass_rate": fs_grade.pass_rate(results),
                    "regressions": regressions,
                    "frozen": frozen,
                    "provenance": provenance,
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(render_markdown(results, regressions), encoding="utf-8")
    if args.journal:
        journal(args, results)


def _parse_check_results(raw: object, label: str) -> list[fs_grade.CheckResult]:
    """Validate and reconstruct stored CheckResult rows."""
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a list")
    out: list[fs_grade.CheckResult] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}[{idx}] must be an object")
        kind = item.get("kind")
        ok = item.get("ok")
        detail = item.get("detail")
        where = item.get("where", "")
        if not isinstance(kind, str) or not isinstance(ok, bool) or not isinstance(detail, str):
            raise ValueError(f"{label}[{idx}] has invalid check fields")
        if not isinstance(where, str):
            raise ValueError(f"{label}[{idx}] has non-string 'where'")
        out.append(fs_grade.CheckResult(kind=kind, ok=ok, detail=detail, where=where))
    return out


def _rescore_live_checks(
    case_id: str, row: Mapping[str, Any], cases_by_id: Mapping[str, dict[str, Any]]
) -> list[fs_grade.CheckResult]:
    """Re-grade persisted live evidence for one case using fs_grade.grade_answer."""
    has_reply = "live_reply" in row and row["live_reply"] is not None
    has_error = "live_error" in row and row["live_error"] is not None
    if has_reply and has_error:
        raise ValueError(f"case {case_id!r} has both 'live_reply' and 'live_error'")
    if has_reply:
        reply = row["live_reply"]
        if not isinstance(reply, str):
            raise ValueError(f"case {case_id!r} has non-string 'live_reply'")
        case = cases_by_id.get(case_id)
        if case is None:
            raise ValueError(f"unknown case id {case_id!r} in stored result")
        return fs_grade.grade_answer(case, reply)
    if has_error:
        detail = row["live_error"]
        if not isinstance(detail, str):
            raise ValueError(f"case {case_id!r} has non-string 'live_error'")
        return [fs_grade.CheckResult("engine", False, detail)]
    if row.get("live"):
        raise ValueError(f"case {case_id!r} has live checks without persisted 'live_reply' or 'live_error'")
    return []


def _rescore_case_row(
    idx: int, row: object, cases_by_id: Mapping[str, dict[str, Any]]
) -> tuple[fs_grade.CaseResult, dict[str, Any], dict[str, Any]]:
    """Validate one stored case row and re-grade its live reply offline."""
    if not isinstance(row, Mapping):
        raise ValueError(f"cases[{idx}] must be an object")
    case_id = row.get("id")
    title = row.get("title", "")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError(f"cases[{idx}] is missing string 'id'")
    if not isinstance(title, str):
        raise ValueError(f"cases[{idx}] ({case_id}) has non-string 'title'")
    static_checks = _parse_check_results(row.get("checks"), f"cases[{idx}].checks")
    stored_live = _parse_check_results(row.get("live", []), f"cases[{idx}].live")
    recomputed_live = _rescore_live_checks(case_id, row, cases_by_id)
    result = fs_grade.CaseResult(id=case_id, title=title, checks=static_checks, live=recomputed_live)
    recomputed_item = {
        "id": result.id,
        "ok": result.ok,
        "live": [c.__dict__ for c in result.live],
    }
    stored_item = {
        "id": case_id,
        "ok": row.get("ok"),
        "live": [c.__dict__ for c in stored_live],
    }
    return result, recomputed_item, stored_item


def rescore_data(
    stored: Mapping[str, Any], cases_by_id: Mapping[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any], list[fs_grade.CaseResult]]:
    """Re-grade a stored fs_runner JSON document offline using fs_grade.grade_answer."""
    if not isinstance(stored, Mapping):
        raise ValueError("stored result must be a JSON object")
    raw_cases = stored.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("stored result is missing list 'cases'")
    stored_pass_rate = stored.get("pass_rate")
    if isinstance(stored_pass_rate, bool) or not isinstance(stored_pass_rate, (int, float)):
        raise ValueError("stored result is missing numeric 'pass_rate'")

    results: list[fs_grade.CaseResult] = []
    recomputed_cases: list[dict[str, Any]] = []
    stored_cases: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_cases):
        result, recomputed_item, stored_item = _rescore_case_row(idx, row, cases_by_id)
        results.append(result)
        recomputed_cases.append(recomputed_item)
        stored_cases.append(stored_item)

    recomputed = {"cases": recomputed_cases, "pass_rate": fs_grade.pass_rate(results)}
    stored_comparable = {"cases": stored_cases, "pass_rate": float(stored_pass_rate)}
    return recomputed, stored_comparable, results


def rescore(path: Path | str, *, cases_dir: Path = fs_corpus.CASES_DIR) -> int:
    """Load a stored fs_runner result JSON, re-grade offline, and verify exact match."""
    evidence_path = Path(path)
    try:
        stored = json.loads(evidence_path.read_text(encoding="utf-8"))
        cases_by_id = {case["id"]: case for case in fs_corpus.load(cases_dir)}
        recomputed, stored_comparable, results = rescore_data(stored, cases_by_id)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError, fs_corpus.CorpusError) as exc:
        print(f"failed to rescore {evidence_path}: {exc}", file=sys.stderr)
        return 1

    if recomputed != stored_comparable:
        diff = "".join(
            difflib.unified_diff(
                json.dumps(stored_comparable, indent=2, sort_keys=True).splitlines(keepends=True),
                json.dumps(recomputed, indent=2, sort_keys=True).splitlines(keepends=True),
                fromfile="stored",
                tofile="recomputed",
            )
        )
        print(f"stored summary does not match offline re-grade:\n{diff}", file=sys.stderr)
        return 1

    regressions = stored.get("regressions") if isinstance(stored.get("regressions"), list) else []
    _report_results(results, [str(item) for item in regressions])
    return 0


def _run_grade(args: argparse.Namespace) -> int:
    current, frozen, fp_exit = _check_corpus_fingerprint(args)
    if fp_exit is not None:
        return fp_exit
    cases, select_exit = _select_cases(args)
    if select_exit is not None or cases is None:
        return 0 if select_exit is None else select_exit
    if not args.root:
        if args.update_corpus:
            print(f"recorded corpus fingerprint {current}")
            return 0
        print("at least one --root is required to grade the steering tree", file=sys.stderr)
        return 2
    globs = fs_grade.cases_globs(cases)
    index = fs_grade.FileIndex(collect_roots(args.root, globs=globs))
    results = fs_grade.grade_cases(cases, index)

    live_evidence: dict[str, dict[str, str]] = {}
    decoding_out: list[DecodingConfig] = []
    if args.engine_url:
        live, live_evidence = run_live_with_evidence(cases, index, args, decoding_out=decoding_out)
        for result in results:
            result.live = live.get(result.id, [])
    effective_decoding = decoding_out[-1] if decoding_out else decoding_config_from_args(args)

    regressions = _evaluate_baseline(args, cases, results)
    _report_results(results, regressions)
    _write_outputs(
        args,
        results,
        regressions,
        live_evidence=live_evidence,
        corpus_sha256=current,
        frozen=frozen,
        decoding=effective_decoding,
    )

    failed = any(not r.ok for r in results)
    return 1 if args.check and (failed or regressions) else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.fingerprint:
        print(fs_corpus.fingerprint(args.cases))
        return 0
    if args.rescore is not None:
        if args.engine_url:
            print("--rescore cannot be combined with --engine-url", file=sys.stderr)
            return 2
        return rescore(args.rescore, cases_dir=args.cases)
    return _run_grade(args)


if __name__ == "__main__":
    raise SystemExit(main())
