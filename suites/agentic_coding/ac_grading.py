"""Isolated pytest execution, baseline measurement, preflight, and attempt orchestration."""

from __future__ import annotations

import ast
import concurrent.futures
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import ac_corpus
import ac_reaper
import ac_sandbox
from grade import Outcome, PytestRun, grade, read_pytest_run

if TYPE_CHECKING:
    from ac_proxy import ModelProxy

_JUNIT_MAX_BYTES = 1024 * 1024
_RAW_TLS = threading.local()
_BASELINE_RAW_LOCK = threading.Lock()
_BASELINE_RAW: dict[tuple[str, PytestRun], dict[str, object]] = {}


def _is_test_filename(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _class_is_testcase_subclass(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id.endswith("TestCase"):
            return True
        if isinstance(base, ast.Attribute) and base.attr.endswith("TestCase"):
            return True
    return False


def _ast_test_nodes(path: Path, rel: str) -> list[str] | None:
    """Parse a Python test file via AST (without importing or executing it)
    and return pytest node IDs for every discoverable test function/method."""
    try:
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode):
            return None
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    nodes: list[str] = []
    for item in tree.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
            nodes.append(f"{rel}::{item.name}")
        elif isinstance(item, ast.ClassDef):
            is_tc = _class_is_testcase_subclass(item)
            if not (item.name.startswith("Test") or is_tc):
                continue
            has_init = any(
                isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == "__init__"
                for m in item.body
            )
            if has_init and not is_tc:
                continue
            for member in item.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith(
                    "test_"
                ):
                    nodes.append(f"{rel}::{item.name}::{member.name}")
    return nodes


def enumerate_test_nodes(cwd: Path, target: str = "") -> list[str] | None:
    """Enumerate expected pytest node IDs under `cwd` using static AST parsing.

    Runs strictly in the trusted parent process before any untrusted code is
    imported. Returns `None` on invalid targets, symlinks, or syntax errors.
    """
    if target:
        if "::" in target:
            return [target]
        target_path = cwd / target
        try:
            st = target_path.lstat()
        except OSError:
            return None
        if stat.S_ISREG(st.st_mode):
            return _ast_test_nodes(target_path, Path(target).as_posix())
        if not stat.S_ISDIR(st.st_mode):
            return None
        scan_root = target_path
    else:
        scan_root = cwd

    nodes: list[str] = []
    for _name, path, mode in ac_corpus._entries(scan_root):
        if not stat.S_ISREG(mode) or not _is_test_filename(path.name):
            continue
        rel = path.relative_to(cwd).as_posix()
        file_nodes = _ast_test_nodes(path, rel)
        if file_nodes is None:
            return None
        nodes.extend(file_nodes)
    return nodes


def _read_junit_bytes(report_path: Path) -> bytes | None:
    """Open `report_path` with `O_NOFOLLOW` and return its bounded raw bytes,
    or `None` if missing, non-regular, empty, oversize, or carrying XML DTD/ENTITY."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(report_path, flags)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as stream:
            st = os.fstat(stream.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > _JUNIT_MAX_BYTES:
                return None
            raw = stream.read(_JUNIT_MAX_BYTES + 1)
    except OSError:
        return None
    if not raw or len(raw) > _JUNIT_MAX_BYTES or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        return None
    return raw


def _tally_junit_testcases(
    testcases: list[ET.Element], expected_name: str, returncode: int
) -> tuple[int, int, int, int] | None:
    """Tally `(collected, passed, failed, skipped)` from parsed JUnit `<testcase>` elements."""
    passed = failed = skipped = 0
    for tc in testcases:
        if tc.find("failure") is not None or tc.find("error") is not None:
            failed += 1
        elif tc.find("skipped") is not None:
            skipped += 1
        else:
            tc_name = tc.attrib.get("name", "")
            if tc_name != expected_name and not tc_name.startswith(f"{expected_name}["):
                return None
            if returncode != 0:
                return None
            passed += 1
    collected = passed + failed + skipped
    if collected <= 0:
        return None
    return collected, passed, failed, skipped


def _read_junit_node_result(
    report_path: Path, node_id: str, returncode: int
) -> tuple[int, int, int, int] | None:
    """Read and validate one isolated node's JUnit XML report in the trusted parent.

    Returns `(collected, passed, failed, skipped)` or `None` if the report is
    missing, non-regular/symlinked, malformed, empty, or contradicts `returncode`.
    """
    raw = _read_junit_bytes(report_path)
    if raw is None:
        return None
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return None
    testcases = root.findall(".//testcase")
    if not testcases:
        return None
    expected_name = node_id.rsplit("::", 1)[-1]
    return _tally_junit_testcases(testcases, expected_name, returncode)


def _decode_stream(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _synthesize_pytest_raw(run: PytestRun) -> dict[str, object]:
    """Build a structured raw pytest record when a caller supplies a synthetic
    `PytestRun` without running pytest (for example in unit tests)."""
    if not run.parsed:
        return {"stdout": "", "exit_code": 1, "verdict": None}
    exit_code = 0 if (run.green and run.skipped == 0) else 1
    collected = run.passed + run.failed + run.skipped
    return {
        "stdout": "",
        "exit_code": exit_code,
        "verdict": {
            "collected": collected,
            "passed": run.passed,
            "failed": run.failed,
            "skipped": run.skipped,
            "exit_code": exit_code,
        },
    }


def _run_single_node(
    cwd: Path,
    node_id: str,
    *,
    box: Path,
    prefix: list[str],
    deadline: float,
) -> tuple[tuple[int, int, int, int] | None, str, int]:
    """Execute one pytest node ID in an isolated child process with `close_fds=True`
    (no inherited verdict pipe FD or in-process verdict plugin).

    Returns `(junit_counts_or_none, raw_stdout, exit_code)`.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None, "", 124
    tmp_dir = box.resolve() / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    report_path = tmp_dir / f".assay-junit-{uuid.uuid4().hex}.xml"
    proc = subprocess.Popen(
        [*prefix, sys.executable, "-m", "pytest", "-q", f"--junitxml={report_path}", node_id],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=pytest_child_env(box),
        start_new_session=True,
        close_fds=True,
    )
    try:
        try:
            stdout, _stderr = proc.communicate(timeout=remaining)
        except subprocess.TimeoutExpired as exc:
            return None, _decode_stream(exc.stdout), 124
        finally:
            ac_sandbox._kill_group(proc)
        raw_stdout = _decode_stream(stdout)
        returncode = proc.returncode if proc.returncode is not None else 1
        return _read_junit_node_result(report_path, node_id, returncode), raw_stdout, returncode
    finally:
        report_path.unlink(missing_ok=True)


def pytest_child_env(box: Path) -> dict[str, str]:
    """The graded child's environment: the box env plus plugin autoload off.

    One node runs per child and the verdict is read from JUnit XML in the
    trusted parent, so autoloaded entry-point plugins can never contribute to
    a graded verdict; their import scan was about 40% of every child's
    startup (measured on a one-test workspace: 0.42s plain, 0.25s with the
    flag). conftest.py files in the graded tree still load; only distribution
    entry points are skipped."""
    return {
        **ac_sandbox.child_env(box, {}, port=None),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }


def run_pytest(cwd: Path, target: str = "", *, box: Path, prefix: list[str], timeout: int = 300) -> PytestRun:
    """Run pytest on the graded tree and aggregate its structured verdict in the
    trusted parent process.

    Expected test node IDs are enumerated statically via AST before any
    untrusted code is imported. Each node runs in its own contained child
    process with `close_fds=True` (no inherited verdict FD and no in-process
    verdict plugin). Every expected node must complete and report a valid
    outcome before a green `PytestRun` can be emitted. A run that outlives
    `timeout` or exits early without reporting is an unparsed run, which the
    grader reads as unsolved (hidden) or regressed (existing). Each child owns
    a session and its whole group is killed on every exit, as in run_agent, so
    nothing the tests started outlives the run."""
    for d in ("home", "tmp"):
        (box / d).mkdir(exist_ok=True)
    nodes = enumerate_test_nodes(cwd, target)
    if not nodes:
        _RAW_TLS.last_raw = {"stdout": "", "exit_code": 5, "verdict": None}
        return PytestRun(passed=0, failed=0, parsed=False)

    deadline = time.monotonic() + timeout
    total_collected = total_passed = total_failed = total_skipped = 0
    stdout_parts: list[str] = []
    for node_id in nodes:
        node_result, node_stdout, node_exit = _run_single_node(
            cwd, node_id, box=box, prefix=prefix, deadline=deadline
        )
        if node_stdout:
            stdout_parts.append(node_stdout)
        if node_result is None:
            _RAW_TLS.last_raw = {
                "stdout": "".join(stdout_parts),
                "exit_code": node_exit if node_exit != 0 else 1,
                "verdict": None,
            }
            return PytestRun(passed=0, failed=0, parsed=False)
        node_collected, node_passed, node_failed, node_skipped = node_result
        total_collected += node_collected
        total_passed += node_passed
        total_failed += node_failed
        total_skipped += node_skipped

    raw_stdout = "".join(stdout_parts)
    verdict_exit_code = 0 if (total_failed == 0 and total_skipped == 0) else 1
    verdict: dict[str, object] = {
        "expected": len(nodes),
        "collected": total_collected,
        "passed": total_passed,
        "failed": total_failed,
        "skipped": total_skipped,
        "exit_code": verdict_exit_code,
    }
    _RAW_TLS.last_raw = {
        "stdout": raw_stdout,
        "exit_code": verdict_exit_code,
        "verdict": verdict,
    }
    return read_pytest_run(raw_stdout, verdict_exit_code, verdict=verdict)


def _call_run_pytest(
    cwd: Path, target: str = "", *, box: Path, prefix: list[str], timeout: int = 300
) -> tuple[PytestRun, dict[str, object]]:
    """Invoke `run_pytest` and return both the `PytestRun` and its raw evidence."""
    _RAW_TLS.last_raw = None
    run = run_pytest(cwd, target, box=box, prefix=prefix, timeout=timeout)
    raw = getattr(_RAW_TLS, "last_raw", None)
    _RAW_TLS.last_raw = None
    if not isinstance(raw, dict):
        raw = _synthesize_pytest_raw(run)
    return run, raw


def _measure_task_baseline(
    idx: int, task: dict, *, box: Path, prefix: list[str], timeout: int = 300
) -> tuple[str, PytestRun, dict[str, object]]:
    base = box / f"baseline-{idx}"
    ac_corpus._copy_tree(task["dir"] / "before", base)
    run, raw = _call_run_pytest(base, box=box, prefix=prefix, timeout=timeout)
    return task["name"], run, raw


def measure_baselines(
    tasks: list[dict],
    *,
    box: Path | None = None,
    prefix: list[str] | None = None,
    timeout: int = 300,
) -> dict[str, PytestRun]:
    """Measure each task's immutable `before/` baseline concurrently inside a
    single proven grading box. Raises `SystemExit` if any baseline fails to
    parse or is not green, so a broken corpus tree never reads as a model
    regression."""
    if not tasks:
        return {}
    if box is None or prefix is None:
        with tempfile.TemporaryDirectory() as tmp:
            owned_box = Path(tmp)
            owned_prefix = ac_sandbox.grading_prefix(owned_box)
            return measure_baselines(tasks, box=owned_box, prefix=owned_prefix, timeout=timeout)
    for d in ("home", "tmp"):
        (box / d).mkdir(exist_ok=True)
    max_workers = min(len(tasks), os.cpu_count() or 4)
    future_timeout = timeout + 30
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_measure_task_baseline, idx, task, box=box, prefix=prefix, timeout=timeout)
            for idx, task in enumerate(tasks)
        ]
        results = [f.result(timeout=future_timeout) for f in futures]
    baselines: dict[str, PytestRun] = {}
    for name, run, raw in results:
        if not run.green:
            raise SystemExit(
                f"preflight baseline for task {name!r} is not green ({run}); "
                "refusing to run agents against a broken corpus tree"
            )
        baselines[name] = run
        with _BASELINE_RAW_LOCK:
            _BASELINE_RAW[(name, run)] = raw
    return baselines


def grader_preflight(tasks: list[dict] | None = None) -> dict[str, PytestRun]:
    """pytest and its isolated verdict collection must run inside a box before
    any attempt is graded in one. A venv under $HOME, say, is unreadable from
    the box by design, and a sandbox that cannot write the box's tmp directory
    would drop every verdict; either symptom would read like a model that
    cannot code. Refuse up front instead. When `tasks` is given, also measure
    each task's immutable `before/` baseline inside the same proven grading
    box."""
    with tempfile.TemporaryDirectory() as tmp:
        box = Path(tmp)
        prefix = ac_sandbox.grading_prefix(box)
        proc = subprocess.run(
            [*prefix, sys.executable, "-m", "pytest", "--version"],
            cwd=box,
            capture_output=True,
            text=True,
            timeout=120,
            env=pytest_child_env(box),
        )
        if proc.returncode != 0:
            raise SystemExit(
                f"the grader's pytest ({sys.executable} -m pytest) does not run inside the box, so no "
                f"attempt could be graded: {(proc.stderr or proc.stdout).strip()[-500:]}"
            )
        work = box / "preflight"
        work.mkdir()
        (work / "test_preflight.py").write_text("def test_preflight_ok():\n    assert True\n")
        probe = run_pytest(work, "test_preflight.py", box=box, prefix=prefix, timeout=120)
        if not (probe.green and probe.passed == 1 and probe.failed == 0 and probe.skipped == 0):
            raise SystemExit(
                "the grader's isolated pytest runner did not round-trip a passing verdict inside the box, "
                f"so no attempt could be graded: {probe}"
            )
        if tasks:
            return measure_baselines(tasks, box=box, prefix=prefix)
        return {}


def _run_grading_pair_with_raw(
    existing_dir: Path,
    hidden_dir: Path,
    *,
    existing_box: Path,
    existing_prefix: list[str],
    hidden_box: Path,
    hidden_prefix: list[str],
    timeout: int = 300,
) -> tuple[tuple[PytestRun, dict[str, object]], tuple[PytestRun, dict[str, object]]]:
    """Run shipped (`existing`) and `hidden_test.py` pytest suites concurrently,
    each in its own isolated grading box (`HOME`, `TMPDIR`, and sandbox root),
    returning both parsed `PytestRun` verdicts and raw pytest evidence."""
    for box in (existing_box, hidden_box):
        for d in ("home", "tmp"):
            (box / d).mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        existing_fut = pool.submit(
            _call_run_pytest, existing_dir, box=existing_box, prefix=existing_prefix, timeout=timeout
        )
        hidden_fut = pool.submit(
            _call_run_pytest,
            hidden_dir,
            "hidden_test.py",
            box=hidden_box,
            prefix=hidden_prefix,
            timeout=timeout,
        )
        return existing_fut.result(), hidden_fut.result()


def _run_grading_pair(
    existing_dir: Path,
    hidden_dir: Path,
    *,
    existing_box: Path,
    existing_prefix: list[str],
    hidden_box: Path,
    hidden_prefix: list[str],
    timeout: int = 300,
) -> tuple[PytestRun, PytestRun]:
    """Run shipped (`existing`) and `hidden_test.py` pytest suites concurrently,
    each in its own isolated grading box (`HOME`, `TMPDIR`, and sandbox root)."""
    (existing, _), (hidden, _) = _run_grading_pair_with_raw(
        existing_dir,
        hidden_dir,
        existing_box=existing_box,
        existing_prefix=existing_prefix,
        hidden_box=hidden_box,
        hidden_prefix=hidden_prefix,
        timeout=timeout,
    )
    return existing, hidden


def attempt(
    task: dict,
    *,
    agent: str,
    label: str,
    timeout: int,
    env: dict,
    proxy: ModelProxy,
    baseline: PytestRun | None = None,
    prove_grading: bool = True,
    prove_agent: bool = True,
) -> tuple[Outcome, dict]:
    with tempfile.TemporaryDirectory() as tmp:
        # Everything the agent may write lives under this box: the task copy
        # it is graded on, plus the CLI's own config dir and TMPDIR.
        box = Path(tmp)
        work = box / "work"
        ac_corpus._copy_tree(task["dir"] / "before", work)

        before = ac_corpus.snapshot(work)
        refused_before = len(proxy.refused)
        upstream_errors_before = len(proxy.upstream_errors)
        lingering_before = len(proxy.lingering)
        proxy.begin_attempt()
        started = time.monotonic()
        try:
            agent_exit, tail = ac_sandbox.run_agent(
                agent,
                work,
                task["instruction"],
                timeout=timeout,
                env=env,
                box=box,
                proxy=proxy,
                prove_agent=prove_agent,
            )
            elapsed = time.monotonic() - started
        finally:
            try:
                abandoned = proxy.end_attempt()
            finally:
                orphans = ac_reaper.reap_orphans(box)

        # The agent's group is dead (every exit path), its port answers
        # nobody, and what was still working in its box is dead too. What it
        # left is copied out of its box into two disjoint grading boxes so
        # concurrent `existing` and `hidden` runs never share HOME, TMPDIR,
        # or writable sandbox roots, and the tests run under the agent's
        # containment minus the network.
        with (
            tempfile.TemporaryDirectory() as existing_tmp,
            tempfile.TemporaryDirectory() as hidden_tmp,
        ):
            existing_box = Path(existing_tmp)
            hidden_box = Path(hidden_tmp)
            existing_dir = existing_box / "existing"
            hidden_dir = hidden_box / "hidden"
            tampered = ac_corpus.harvest(work, existing_dir)
            ac_corpus.harvest(work, hidden_dir)
            after = ac_corpus.snapshot(existing_dir)
            shutil.copy2(task["dir"] / "hidden_test.py", hidden_dir / "hidden_test.py")
            existing_prefix = ac_sandbox.grading_prefix(existing_box, prove=prove_grading)
            hidden_prefix = ac_sandbox.grading_prefix(hidden_box, prove=False)
            # the shipped tests on the starting tree, run serially in the
            # existing grading box before the concurrent pair starts: the
            # count of passes the attempt has to keep (reused from preflight
            # during sweeps, where corpus_fingerprint guards immutability)
            if baseline is None:
                base = existing_box / "base"
                ac_corpus._copy_tree(task["dir"] / "before", base)
                baseline, baseline_raw = _call_run_pytest(base, box=existing_box, prefix=existing_prefix)
            else:
                with _BASELINE_RAW_LOCK:
                    cached = _BASELINE_RAW.get((task["name"], baseline))
                baseline_raw = dict(cached) if cached is not None else _synthesize_pytest_raw(baseline)
            (existing, existing_raw), (hidden, hidden_raw) = _run_grading_pair_with_raw(
                existing_dir,
                hidden_dir,
                existing_box=existing_box,
                existing_prefix=existing_prefix,
                hidden_box=hidden_box,
                hidden_prefix=hidden_prefix,
            )

        # every request the proxy refused this attempt, the test runs
        # included: an agent poking the model server's management API is
        # a finding that voids the attempt, not noise
        refused = proxy.refused[refused_before:]
        upstream_errors = proxy.upstream_errors[upstream_errors_before:]
        # a handler of this attempt still alive after the join: its record
        # is not complete, so there is no number to take from it
        lingering = proxy.lingering[lingering_before:]
        outcome = grade(
            task=task["name"],
            model=label,
            before=before,
            after=after,
            allowed=set(task["allowed"]),
            hidden=hidden,
            existing=existing,
            baseline=baseline,
            refused=refused,
            tampered=tampered,
            harness=lingering,
            upstream=upstream_errors,
        )
        evidence = {
            "elapsed_s": round(elapsed, 1),
            "agent_completed": agent_exit == 0,
            "agent_exit": agent_exit,
            "allowed": sorted(task["allowed"]),
            "before": before,
            "after": after,
            "existing": asdict(existing),
            "baseline": asdict(baseline),
            "hidden": asdict(hidden),
            "pytest_raw": {
                "existing": existing_raw,
                "baseline": baseline_raw,
                "hidden": hidden_raw,
            },
            "agent_tail": tail,
            "proxy_refused": refused,
            "upstream_errors": upstream_errors,
            "tampered": tampered,
            "generations_abandoned": abandoned,
            "orphans_killed": orphans,
            "handlers_lingering": lingering,
        }
        return outcome, evidence
