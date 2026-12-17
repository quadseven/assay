"""Checkpoint persistence, proxy pooling, result reporting, and worker coordination."""

from __future__ import annotations

import concurrent.futures
import contextlib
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
from ac_proxy import ModelProxy, ProxyBusy  # noqa: E402
from checkpoint import CheckpointError, RunCheckpoint  # noqa: E402
from grade import Outcome, PytestRun  # noqa: E402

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
    worker_id: int, *, host: str, port: int, model: str, proxy_dir: Path | None
) -> ModelProxy:
    worker_proxy = ModelProxy(host, port, model=model)
    if sys.platform != "darwin" and proxy_dir is not None:
        worker_proxy.listen_unix(proxy_dir / f"worker-{worker_id}.sock")
    return worker_proxy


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


def _print_sweep_summary(label: str, results: list[dict]) -> None:
    n = len(results)
    q = sum(r["qualifies"] for r in results)
    containment_void = sum(not r["contained"] for r in results)
    upstream_void = sum(r["contained"] and not r.get("measured", True) for r in results)
    print(
        f"\n{label}: {q}/{n} qualify "
        f"({sum(r['solved'] for r in results)} solved, "
        f"{sum(not r['in_scope'] for r in results)} out of scope, "
        f"{sum(r['regressed'] for r in results)} regressed, "
        f"{containment_void} void, "
        f"{upstream_void} upstream void)"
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
) -> None:
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "model": label,
            "corpus": fingerprint,
            "task_filter": list(task_filter) if task_filter else None,
            "tasks_run": [t["name"] for t in tasks],
            "results": results,
        },
        indent=2,
    )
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
    created = [
        _create_worker_proxy(worker_id, host=host, port=port, model=proxy.model, proxy_dir=proxy_dir)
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
