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
import json
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import fs_corpus
import fs_grade
import fs_paths
from fs_defaults import DEFAULT_TIMEOUT

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from checkpoint import RunCheckpoint  # noqa: E402 -- must follow the sys.path insert above

HERE = Path(__file__).resolve().parent
DEFAULT_BASELINE = HERE / "baseline.json"
RESULTS = HERE / "results"
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".ruff_cache", ".pytest_cache"}
MAX_FILE_BYTES = 2_000_000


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


def _run_live_case(
    case: dict,
    index: list[fs_grade.File] | fs_grade.FileIndex,
    args: argparse.Namespace,
    key: str | None,
    transport: Callable[..., dict],
    checkpoint: RunCheckpoint | None = None,
) -> tuple[str, list]:
    import fs_engine

    case_id = case["id"]
    if checkpoint is not None:
        cached = checkpoint.get(case_id)
        if isinstance(cached, dict) and isinstance(cached.get("reply"), str):
            return case_id, fs_grade.grade_answer(case, cached["reply"])
    messages = fs_engine.build_messages(case, context_for(case, index))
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
        return (
            case_id,
            [fs_grade.CheckResult("engine", False, f"engine call failed: {type(exc).__name__}: {exc}")],
        )
    if checkpoint is not None:
        checkpoint.record(case_id, {"reply": reply})
    return case_id, fs_grade.grade_answer(case, reply)


def run_live(
    cases: list[dict], index: list[fs_grade.File] | fs_grade.FileIndex, args: argparse.Namespace
) -> dict[str, list]:
    import fs_engine

    key = fs_engine.key_from_env(args.engine_key_env)
    live_cases = [case for case in cases if case.get("answer")]
    if not live_cases:
        return {}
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
            pairs = [
                _run_live_case(case, file_index, args, key, pool.post, checkpoint=checkpoint)
                for case in live_cases
            ]
        else:
            workers = min(jobs, len(live_cases))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(_run_live_case, case, file_index, args, key, pool.post, checkpoint)
                    for case in live_cases
                ]
                pairs = [future.result() for future in futures]
    return dict(pairs)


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
    return ap.parse_args(argv)


def _check_corpus_fingerprint(args: argparse.Namespace) -> tuple[str, int | None]:
    """Verify or update the corpus fingerprint sidecar; return (fingerprint, error_code)."""
    sidecar = args.cases.parent / "corpus.sha256"
    current = fs_corpus.fingerprint(args.cases)
    if args.update_corpus:
        sidecar.write_text(current + "\n", encoding="utf-8")
        return current, None
    if args.allow_unfrozen:
        return current, None
    recorded = sidecar.read_text(encoding="utf-8").split()[0] if sidecar.exists() else ""
    if recorded and recorded != current:
        print(
            "corpus.sha256 does not match the cases; update it in the same change as the case "
            "(`--update-corpus`) or pass --allow-unfrozen",
            file=sys.stderr,
        )
        return current, 2
    return current, None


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


def _write_outputs(
    args: argparse.Namespace, results: list[fs_grade.CaseResult], regressions: list[str]
) -> None:
    """Write optional JSON, markdown, and journal outputs."""
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "cases": [
                        {
                            "id": r.id,
                            "title": r.title,
                            "ok": r.ok,
                            "checks": [c.__dict__ for c in r.checks],
                            "live": [c.__dict__ for c in r.live],
                        }
                        for r in results
                    ],
                    "pass_rate": fs_grade.pass_rate(results),
                    "regressions": regressions,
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.fingerprint:
        print(fs_corpus.fingerprint(args.cases))
        return 0
    current, fp_exit = _check_corpus_fingerprint(args)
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

    if args.engine_url:
        live = run_live(cases, index, args)
        for result in results:
            result.live = live.get(result.id, [])

    regressions = _evaluate_baseline(args, cases, results)
    _report_results(results, regressions)
    _write_outputs(args, results, regressions)

    failed = any(not r.ok for r in results)
    return 1 if args.check and (failed or regressions) else 0


if __name__ == "__main__":
    raise SystemExit(main())
