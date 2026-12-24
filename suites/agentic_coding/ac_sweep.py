"""Checkpoint persistence, proxy pooling, result reporting, and worker coordination."""

from __future__ import annotations

import concurrent.futures
import contextlib
import difflib
import json
import os
import queue
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import ac_corpus  # noqa: E402
import ac_grading  # noqa: E402
import grade as ac_grade  # noqa: E402
from ac_proxy import ModelProxy, ProxyBusy  # noqa: E402
from checkpoint import CheckpointError, RunCheckpoint  # noqa: E402
from grade import Outcome, PytestRun  # noqa: E402
from provenance import DecodingConfig, degrade_decoding_config  # noqa: E402

_REQUIRED_RESULT_BOOL_KEYS = ("qualifies", "solved", "in_scope", "regressed", "contained")


def _checkpoint_path(out: str) -> Path:
    return Path(f"{out}.checkpoint.jsonl")


def _checkpoint_metadata(
    *,
    model: str,
    endpoint_model: str,
    agent: str,
    timeout: int,
    env: dict,
    fingerprint: str,
    task_filter: list[str] | None,
) -> dict:
    return {
        "model": model,
        "endpoint_model": endpoint_model,
        "agent": agent,
        "timeout": timeout,
        "env": dict(env),
        "corpus": fingerprint,
        "task_filter": task_filter,
    }


def _validate_checkpoint_result(task_name: str, result: object, *, path: Path) -> dict:
    if not isinstance(result, dict):
        raise CheckpointError(
            f"checkpoint {path} item {task_name!r} has invalid result: expected JSON object"
        )
    for key in _REQUIRED_RESULT_BOOL_KEYS:
        if not isinstance(result.get(key), bool):
            raise CheckpointError(
                f"checkpoint {path} item {task_name!r} result is missing or has invalid boolean for {key!r}: "
                f"got {result.get(key)!r}; remove or repair the checkpoint file before resuming"
            )
    return result


def _create_worker_proxy(
    worker_id: int,
    *,
    host: str,
    port: int,
    model: str,
    proxy_dir: Path | None,
    decoding: DecodingConfig | None = None,
) -> ModelProxy:
    worker_proxy = ModelProxy(host, port, model=model, decoding=decoding)
    if sys.platform != "darwin" and proxy_dir is not None:
        worker_proxy.listen_unix(proxy_dir / f"worker-{worker_id}.sock")
    return worker_proxy


def _merge_effective_decoding(base: DecodingConfig, proxies: list[ModelProxy]) -> DecodingConfig:
    """Combine any provider-fallback degradations observed across worker proxies."""
    effective = base
    for proxy in proxies:
        observed = getattr(proxy, "decoding", None)
        if observed is None:
            continue
        dropped = {
            name
            for name, applied in (
                ("seed", observed.seed_applied),
                ("temperature", observed.temperature_applied),
            )
            if not applied and getattr(effective, f"{name}_applied")
        }
        if dropped:
            effective = degrade_decoding_config(
                effective,
                unsupported_params=dropped,
                reason=observed.reason or "provider rejected decoding parameter",
            )
    return effective


def _close_proxy_quietly(proxy: ModelProxy) -> None:
    with contextlib.suppress(OSError):
        proxy.end_attempt()
    with contextlib.suppress(OSError):
        proxy.close()


def _format_task_line(outcome: Outcome, evidence: dict) -> str:
    if outcome.qualifies:
        mark = "QUALIFY"
    elif not outcome.contained:
        mark = "VOID"
    elif not outcome.measured:
        mark = "VOID-UP"
    else:
        mark = "no"
    ended = "" if evidence["agent_exit"] == 0 else f"  agent exit={evidence['agent_exit']}"
    return (
        f"{mark:8} {outcome.task:24} solved={outcome.solved!s:5} "
        f"scope={outcome.in_scope!s:5} regressed={outcome.regressed!s:5} "
        f"{evidence['elapsed_s']}s  {outcome.detail}{ended}"
    )


def _build_sweep_summary(results: list[dict]) -> dict[str, int]:
    return {
        "total": len(results),
        "qualify": sum(bool(r["qualifies"]) for r in results),
        "solved": sum(bool(r["solved"]) for r in results),
        "out_of_scope": sum(not r["in_scope"] for r in results),
        "regressed": sum(bool(r["regressed"]) for r in results),
        "void": sum(not r["contained"] for r in results),
        "upstream_void": sum(bool(r["contained"]) and not r.get("measured", True) for r in results),
    }


def _print_sweep_summary(label: str, results: list[dict]) -> None:
    summary = _build_sweep_summary(results)
    print(
        f"\n{label}: {summary['qualify']}/{summary['total']} qualify "
        f"({summary['solved']} solved, "
        f"{summary['out_of_scope']} out of scope, "
        f"{summary['regressed']} regressed, "
        f"{summary['void']} void, "
        f"{summary['upstream_void']} upstream void)"
    )


class _SweepCoordinator:
    """Coordinates per-task execution, checkpoint writes, and cross-worker
    fatal abort across serial or parallel sweep workers."""

    def __init__(
        self,
        args,
        *,
        env: dict,
        fingerprint: str,
        resumed: dict[str, dict],
        checkpoint: RunCheckpoint | None,
    ) -> None:
        self.args = args
        self.env = env
        self.fingerprint = fingerprint
        self.checkpoint = checkpoint
        self.checkpoint_path = checkpoint.path if checkpoint is not None else None
        self.stop_event = threading.Event()
        self._abort_lock = threading.Lock()
        self._proxies_lock = threading.Lock()
        self._checkpoint_lock = threading.Lock()
        self._print_lock = threading.Lock()
        self._active_proxies: list[ModelProxy] = []
        self.results_by_task: dict[str, dict] = dict(resumed)

    def register_proxies(self, proxies: list[ModelProxy]) -> None:
        with self._proxies_lock:
            self._active_proxies = list(proxies)

    def trigger_abort(self, reason: str) -> None:
        first = False
        with self._abort_lock:
            if not self.stop_event.is_set():
                self.stop_event.set()
                first = True
        if not first:
            return
        with self._checkpoint_lock:
            if self.checkpoint is not None:
                self.checkpoint.close()
            if self.checkpoint_path is not None:
                self.checkpoint_path.unlink(missing_ok=True)
        print(reason, file=sys.stderr, flush=True)
        with self._proxies_lock:
            proxies = list(self._active_proxies)
        for p in proxies:
            _close_proxy_quietly(p)

    def run_task(self, task: dict, *, baseline: PytestRun | None, proxy: ModelProxy) -> None:
        if self.stop_event.is_set():
            return
        try:
            outcome, evidence = ac_grading.attempt(
                task,
                agent=self.args.agent,
                label=self.args.label,
                timeout=self.args.timeout,
                env=self.env,
                proxy=proxy,
                baseline=baseline,
                prove_grading=False,
                prove_agent=False,
            )
        except ProxyBusy as exc:
            self.trigger_abort(
                f"FATAL: {exc}; '{task['name']}' was not attempted and every later number "
                "would be timed against a server that is not quiet"
            )
            return
        except OSError:
            if self.stop_event.is_set():
                return
            raise
        if self.stop_event.is_set():
            return
        if proxy.mismatched:
            self.trigger_abort(f"FATAL: {proxy.mismatched[0]}; every number in this run would be mislabeled")
            return
        moved = ac_corpus.corpus_fingerprint()
        if moved != self.fingerprint:
            self.trigger_abort(
                f"FATAL: the task corpus changed during '{task['name']}' "
                f"({self.fingerprint} -> {moved}). An agent edited the source tree instead "
                "of its copy; every number in this run is void."
            )
            return
        self._record_result(task["name"], outcome, evidence)

    def _record_result(self, task_name: str, outcome: Outcome, evidence: dict) -> None:
        row = {**asdict(outcome), "qualifies": outcome.qualifies, **evidence}
        with self._checkpoint_lock:
            if self.stop_event.is_set():
                return
            self.results_by_task[task_name] = row
            if self.checkpoint is not None:
                self.checkpoint.record(task_name, row)
        with self._print_lock:
            print(_format_task_line(outcome, evidence), flush=True)


def _execute_parallel_tasks(
    coordinator: _SweepCoordinator,
    remaining_tasks: list[dict],
    *,
    baselines: dict[str, PytestRun],
    worker_proxies: list[ModelProxy],
) -> None:
    proxy_pool: queue.Queue[ModelProxy] = queue.Queue()
    for p in worker_proxies:
        proxy_pool.put(p)

    def _worker_step(task: dict) -> None:
        if coordinator.stop_event.is_set():
            return
        worker_proxy = proxy_pool.get()
        try:
            task_baseline = baselines.get(task["name"]) if isinstance(baselines, dict) else None
            coordinator.run_task(task, baseline=task_baseline, proxy=worker_proxy)
        finally:
            proxy_pool.put(worker_proxy)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_proxies)) as pool:
        futures = [pool.submit(_worker_step, task) for task in remaining_tasks]
        try:
            for fut in concurrent.futures.as_completed(futures):
                if fut.cancelled():
                    continue
                fut.result()
                if coordinator.stop_event.is_set():
                    for pending in futures:
                        pending.cancel()
        except BaseException:
            for pending in futures:
                pending.cancel()
            raise


def _execute_serial_tasks(
    coordinator: _SweepCoordinator,
    remaining_tasks: list[dict],
    *,
    baselines: dict[str, PytestRun],
    proxy: ModelProxy,
) -> None:
    for task in remaining_tasks:
        if coordinator.stop_event.is_set():
            break
        task_baseline = baselines.get(task["name"]) if isinstance(baselines, dict) else None
        coordinator.run_task(task, baseline=task_baseline, proxy=proxy)


def _write_sweep_results(
    out: str,
    *,
    label: str,
    fingerprint: str,
    task_filter: list[str] | None,
    tasks: list[dict],
    results: list[dict],
    provenance_data: dict | None = None,
) -> None:
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "model": label,
        "corpus": fingerprint,
        "task_filter": list(task_filter) if task_filter else None,
        "tasks_run": [t["name"] for t in tasks],
        "summary": _build_sweep_summary(results),
        "results": results,
    }
    if provenance_data is not None:
        record["provenance"] = provenance_data
    payload = json.dumps(record, indent=2)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    print(f"wrote {out}")


def _prepare_sweep_proxies(
    worker_count: int,
    *,
    proxy: ModelProxy | None,
    proxy_factory: Callable[[int], ModelProxy] | None,
    proxy_dir: Path | None,
    decoding: DecodingConfig | None = None,
) -> tuple[list[ModelProxy], list[ModelProxy]]:
    """Return `(worker_proxies, owned_proxies)` for the sweep."""
    if proxy_factory is not None:
        created = [proxy_factory(worker_id) for worker_id in range(worker_count)]
        return created, created
    if proxy is None:
        raise ValueError("sweep() requires either proxy or proxy_factory")
    if worker_count <= 1:
        return [proxy], []
    host, port = proxy.upstream
    effective_decoding = decoding if decoding is not None else proxy.decoding
    created = [
        _create_worker_proxy(
            worker_id,
            host=host,
            port=port,
            model=proxy.model,
            proxy_dir=proxy_dir,
            decoding=effective_decoding,
        )
        for worker_id in range(worker_count)
    ]
    return created, created


def _init_checkpoint(
    args,
    *,
    env: dict,
    endpoint_model: str,
    fingerprint: str,
    task_filter: list[str] | None,
) -> tuple[RunCheckpoint | None, dict[str, dict]] | None:
    """Open a RunCheckpoint for `--out`, validating resumed records when `--resume`
    is set or clearing stale checkpoint state on a fresh run. Returns None on
    validation failure."""
    resume = bool(getattr(args, "resume", False))
    if resume and not args.out:
        print("--resume requires --out", file=sys.stderr)
        return None
    if not args.out:
        return None, {}

    path = _checkpoint_path(args.out)
    if not resume:
        path.unlink(missing_ok=True)

    metadata = _checkpoint_metadata(
        model=args.label,
        endpoint_model=endpoint_model,
        agent=args.agent,
        timeout=args.timeout,
        env=env,
        fingerprint=fingerprint,
        task_filter=task_filter,
    )
    ckpt: RunCheckpoint | None = None
    try:
        ckpt = RunCheckpoint(path, metadata=metadata)
        resumed: dict[str, dict] = {}
        if resume:
            for task_name, result in ckpt.items().items():
                resumed[task_name] = _validate_checkpoint_result(task_name, result, path=path)
        return ckpt, resumed
    except CheckpointError as exc:
        if ckpt is not None:
            ckpt.close()
        print(f"ERROR: {exc}", file=sys.stderr)
        return None


def _require_str_map(value: object, *, field: str, task_name: str) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ValueError(f"row {task_name!r} is missing or has invalid string map {field!r}")
    return value


def _require_str_list(value: object, *, field: str, task_name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"row {task_name!r} has invalid string list {field!r}")
    return value


def _regrade_pytest_entry(entry: object, *, name: str, task_name: str) -> PytestRun:
    if not isinstance(entry, dict):
        raise ValueError(f"row {task_name!r} is missing raw pytest evidence for {name!r}")
    stdout = entry.get("stdout")
    exit_code = entry.get("exit_code")
    if not isinstance(stdout, str):
        raise ValueError(f"row {task_name!r} pytest_raw.{name}.stdout must be a string")
    if not isinstance(exit_code, int) or isinstance(exit_code, bool):
        raise ValueError(f"row {task_name!r} pytest_raw.{name}.exit_code must be an integer")
    if "verdict" in entry:
        return ac_grade.read_pytest_run(stdout, exit_code, verdict=entry["verdict"])
    return ac_grade.read_pytest_run(stdout, exit_code)


def _stored_verdict_view(row: dict[str, object]) -> dict[str, object]:
    return {
        "task": row.get("task"),
        "model": row.get("model"),
        "solved": row.get("solved"),
        "regressed": row.get("regressed"),
        "in_scope": row.get("in_scope"),
        "contained": row.get("contained"),
        "detail": row.get("detail"),
        "measured": row.get("measured", True),
        "qualifies": row.get("qualifies"),
        "existing": row.get("existing"),
        "baseline": row.get("baseline"),
        "hidden": row.get("hidden"),
    }


def _regrade_row(row: object, *, default_model: str | None) -> tuple[dict[str, object], dict[str, object]]:
    if not isinstance(row, dict):
        raise ValueError("each entry in 'results' must be a JSON object")
    task_name = row.get("task")
    if not isinstance(task_name, str) or not task_name:
        raise ValueError("each result row must include a non-empty string 'task'")
    model = row.get("model") if isinstance(row.get("model"), str) else default_model
    if not isinstance(model, str) or not model:
        raise ValueError(f"row {task_name!r} is missing string 'model'")

    before = _require_str_map(row.get("before"), field="before", task_name=task_name)
    after = _require_str_map(row.get("after"), field="after", task_name=task_name)
    allowed = _require_str_list(row.get("allowed"), field="allowed", task_name=task_name)

    pytest_raw = row.get("pytest_raw")
    if not isinstance(pytest_raw, dict):
        raise ValueError(f"row {task_name!r} is missing 'pytest_raw' object")
    hidden_run = _regrade_pytest_entry(pytest_raw.get("hidden"), name="hidden", task_name=task_name)
    existing_run = _regrade_pytest_entry(pytest_raw.get("existing"), name="existing", task_name=task_name)
    baseline_run: PytestRun | None
    if row.get("baseline") is None and "baseline" not in pytest_raw:
        baseline_run = None
    else:
        baseline_run = _regrade_pytest_entry(pytest_raw.get("baseline"), name="baseline", task_name=task_name)

    refused = _require_str_list(row.get("proxy_refused", []), field="proxy_refused", task_name=task_name)
    tampered = _require_str_list(row.get("tampered", []), field="tampered", task_name=task_name)
    harness = _require_str_list(
        row.get("handlers_lingering", []), field="handlers_lingering", task_name=task_name
    )
    upstream = _require_str_list(row.get("upstream_errors", []), field="upstream_errors", task_name=task_name)

    outcome = ac_grade.grade(
        task=task_name,
        model=model,
        before=before,
        after=after,
        allowed=set(allowed),
        hidden=hidden_run,
        existing=existing_run,
        baseline=baseline_run,
        refused=refused,
        tampered=tampered,
        harness=harness,
        upstream=upstream,
    )
    recomputed = {
        **asdict(outcome),
        "qualifies": outcome.qualifies,
        "existing": asdict(existing_run),
        "baseline": asdict(baseline_run) if baseline_run is not None else None,
        "hidden": asdict(hidden_run),
    }
    return _stored_verdict_view(row), recomputed


def rescore_data(data: object) -> tuple[bool, dict[str, object], str]:
    """Re-grade a stored sweep result payload offline using `grade.py`.

    Returns `(matched, recomputed_report, diff_text)`. Raises `ValueError`
    when required raw grading evidence is missing or malformed.
    """
    if not isinstance(data, dict):
        raise ValueError("stored result must be a JSON object")
    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("stored result is missing 'results' list")

    default_model = data.get("model") if isinstance(data.get("model"), str) else None
    stored_rows: list[dict[str, object]] = []
    recomputed_rows: list[dict[str, object]] = []
    for row in raw_results:
        stored_view, recomputed_view = _regrade_row(row, default_model=default_model)
        stored_rows.append(stored_view)
        recomputed_rows.append(recomputed_view)

    recomputed_summary = _build_sweep_summary(recomputed_rows)
    stored_compare: dict[str, object] = {"results": stored_rows}
    recomputed_compare: dict[str, object] = {"results": recomputed_rows}
    if "summary" in data:
        stored_compare["summary"] = data["summary"]
        recomputed_compare["summary"] = recomputed_summary

    matched = stored_compare == recomputed_compare
    diff_text = ""
    if not matched:
        stored_lines = json.dumps(stored_compare, indent=2, sort_keys=True).splitlines(keepends=True)
        recomputed_lines = json.dumps(recomputed_compare, indent=2, sort_keys=True).splitlines(keepends=True)
        diff_text = "".join(
            difflib.unified_diff(stored_lines, recomputed_lines, fromfile="stored", tofile="recomputed")
        )

    report: dict[str, object] = {
        "model": default_model or (recomputed_rows[0]["model"] if recomputed_rows else ""),
        "summary": recomputed_summary,
        "results": recomputed_rows,
    }
    return matched, report, diff_text


def rescore_file(path: Path) -> int:
    """Re-grade a stored result JSON file completely offline.

    Returns 0 when recomputed verdicts and summary match the stored file,
    1 on mismatch (printing a unified diff to stderr), and 2 on unreadable
    or malformed input files.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        matched, report, diff_text = rescore_data(data)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: failed to rescore {path}: {exc}", file=sys.stderr)
        return 2

    label = str(report["model"])
    rows = report["results"]
    assert isinstance(rows, list)
    _print_sweep_summary(label, rows)
    if not matched:
        print(
            f"ERROR: stored result in {path} does not match offline re-grade:\n{diff_text}",
            file=sys.stderr,
        )
        return 1
    return 0
