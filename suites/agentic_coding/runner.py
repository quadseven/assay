"""Drive one model through the task corpus and grade what it produced.

Named `runner.py`, not `probe.py` like the sibling suite: pyproject puts every
suite directory on one pythonpath, so a second `probe.py` would be SHADOWED by
whichever directory is listed first and could never be imported by name. The
collision surfaced as `module 'probe' has no attribute 'run_agent'` in a test
that had imported the wrong suite entirely.

The IO seam. Everything that decides what a result MEANS lives in grade.py and
is pure; this file is the CLI and sweep orchestrator delegating proxy,
sandbox, corpus, reaper, grading, and checkpoint subsystems to `ac_*.py`.

The hidden test is copied in AFTER the agent has finished, never before. A
model that can read the test it is being graded on is being graded on reading
comprehension, not on fixing the bug -- and every task here is small enough
that the test gives the answer away completely.

Usage:
  python3 runner.py --agent 'claude-or <target> qwen3-coder-next:q8_0' --label qwen3-coder-next \\
      --endpoint <model-host>:11434 \\
      --env 'CLAUDE_OR_TARGET_HOST={endpoint_host}' --env 'CLAUDE_OR_TARGET_PORT={endpoint_port}'
  python3 runner.py --agent 'claude-or <target> spark:warm-any' --label qwen3.6-35b-a3b \\
      --endpoint 127.0.0.1:8899 \\
      --env 'CLAUDE_OR_TARGET_HOST={endpoint_host}' --env 'CLAUDE_OR_TARGET_PORT={endpoint_port}'

The agent runs contained: it can write only under its box, read only the
system toolchain and the box, reach only the runner's inference proxy to
--endpoint (which forwards inference requests for the labeled model and
refuses everything else), and sees an environment built from an allowlist.
See `containment` and `ModelProxy` for what that means on each platform.
"""

from __future__ import annotations

import argparse
import contextlib
import json as json
import shutil as shutil
import socket as socket
import subprocess as subprocess
import sys
import tempfile
import types
from collections.abc import Callable
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ac_corpus  # noqa: E402
import ac_grading  # noqa: E402
import ac_proxy  # noqa: E402
import ac_reaper  # noqa: E402
import ac_sandbox  # noqa: E402
import corpus_hash  # noqa: E402
import provenance  # noqa: E402
from ac_corpus import (  # noqa: E402, F401
    BYPRODUCT_DIRS,
    BYPRODUCT_FILES,
    HERE,
    HOME,
    SIDECAR,
    TASKS,
    CorpusDrift,
    _copy_tree,
    _entries,
    corpus_fingerprint,
    harvest,
    load_tasks,
    recorded_fingerprint,
    snapshot,
    verify,
)
from ac_grading import (  # noqa: E402, F401
    _ast_test_nodes,
    _read_junit_node_result,
    _run_grading_pair,
    attempt,
    enumerate_test_nodes,
    grader_preflight,
    measure_baselines,
    run_pytest,
)
from ac_proxy import (  # noqa: E402, F401
    ALLOWED_REQUESTS,
    MAX_BODY,
    MAX_HEAD,
    RELAY,
    RELAY_PORT,
    ModelProxy,
    ProxyBusy,
    _relay,
    _replace_content_length,
    check_model,
    check_request,
)
from ac_reaper import _darwin_pids, _sandbox_allows, reap_orphans  # noqa: E402, F401
from ac_sandbox import (  # noqa: E402, F401
    DARWIN_DENIES,
    DARWIN_LINKS,
    ENV_ALLOWLIST,
    ETC_FILES,
    LINUX_READS,
    PROBE,
    PROBE_FAILURES,
    SYSTEM_READS,
    SYSTEM_READS_EXCEPT,
    SYSTEM_READS_FILES,
    TOOLCHAIN,
    _kill_group,
    agent_preflight,
    ancestors,
    bwrap_argv,
    child_env,
    contain,
    containment,
    darwin_profile,
    grading_prefix,
    interpreter_trees,
    proxy_unreachable_by,
    run_agent,
    toolchain_files,
)
from ac_sweep import (  # noqa: E402, F401
    _build_sweep_summary,
    _checkpoint_metadata,
    _checkpoint_path,
    _close_proxy_quietly,
    _create_worker_proxy,
    _execute_parallel_tasks,
    _execute_serial_tasks,
    _format_task_line,
    _init_checkpoint,
    _merge_effective_decoding,
    _prepare_sweep_proxies,
    _print_sweep_summary,
    _SweepCoordinator,
    _validate_checkpoint_result,
    _write_sweep_results,
    rescore_data,
    rescore_file,
)
from checkpoint import CheckpointError, RunCheckpoint  # noqa: E402, F401
from grade import Outcome, PytestRun, grade, read_pytest_run  # noqa: E402, F401

# Mirror monkey-patches on `runner.<name>` onto the owning submodule so tests
# patching `runner` continue to intercept calls inside extracted modules.
_SYNC_TARGETS: dict[str, types.ModuleType] = {
    "HOME": ac_corpus,
    "SIDECAR": ac_corpus,
    "TASKS": ac_corpus,
    "corpus_fingerprint": ac_corpus,
    "check_model": ac_proxy,
    "check_request": ac_proxy,
    "contain": ac_sandbox,
    "containment": ac_sandbox,
    "agent_preflight": ac_sandbox,
    "run_agent": ac_sandbox,
    "grading_prefix": ac_sandbox,
    "reap_orphans": ac_reaper,
    "run_pytest": ac_grading,
    "grader_preflight": ac_grading,
    "measure_baselines": ac_grading,
    "attempt": ac_grading,
}


class _CompatModule(types.ModuleType):
    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        target = _SYNC_TARGETS.get(name)
        if target is not None:
            setattr(target, name, value)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default=None, help="shell prefix, e.g. 'claude-or <target> <model>'")
    ap.add_argument("--label", default=None, help="model name recorded in the result")
    ap.add_argument("--task", action="append", help="run only these tasks (repeatable)")
    ap.add_argument("--timeout", type=int, default=None, help="per-task timeout in seconds (default: 900)")
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="number of parallel worker threads with isolated model proxies (default: 1)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="resume from <out>.checkpoint.jsonl (requires --out)",
    )
    ap.add_argument(
        "--endpoint",
        default=None,
        metavar="HOST:PORT",
        help="the model server; the ONE address the agent may open, through an inference-only proxy this runner holds",
    )
    ap.add_argument(
        "--endpoint-model",
        default=None,
        help="the model name the agent sends on the wire, when it differs from --label; any other name stops the sweep",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        help="KEY=VALUE passed to the agent; {endpoint_host} and {endpoint_port} expand to the proxy",
    )
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--rescore",
        default=None,
        metavar="RESULT_JSON",
        help="re-grade a stored result JSON offline using grade.py with zero network, model, or sandbox calls",
    )
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="run on tasks that do not match corpus.sha256",
    )
    provenance.add_decoding_args(ap)
    return ap.parse_args(argv)


def _check_rescore_conflicts(args: argparse.Namespace) -> str | None:
    # Match the parser defaults. Explicit zeroes are still live options.
    live_flags = (
        ("--agent", args.agent is not None),
        ("--label", args.label is not None),
        ("--endpoint", args.endpoint is not None),
        ("--endpoint-model", args.endpoint_model is not None),
        ("--env", bool(args.env)),
        ("--task", bool(args.task)),
        ("--out", bool(args.out)),
        ("--resume", args.resume),
        ("--workers", args.workers is not None),
        ("--timeout", args.timeout is not None),
        ("--allow-unfrozen", args.allow_unfrozen),
        (
            "--temperature",
            getattr(args, "temperature", provenance.DEFAULT_TEMPERATURE) != provenance.DEFAULT_TEMPERATURE,
        ),
        ("--seed", getattr(args, "seed", provenance.DEFAULT_SEED) != provenance.DEFAULT_SEED),
        ("--allow-nondeterministic", bool(getattr(args, "allow_nondeterministic", False))),
    )
    conflicts = [flag for flag, supplied in live_flags if supplied]
    if conflicts:
        return f"--rescore cannot be combined with {', '.join(conflicts)}"
    return None


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.rescore is not None:
        if conflict := _check_rescore_conflicts(args):
            print(conflict, file=sys.stderr)
            return 2
        return rescore_file(Path(args.rescore))
    return _run_live(args)


def _verify_frozen_corpus(fingerprint: str, *, allow_unfrozen: bool) -> str | None:
    """Return an error string if the task corpus drifted from corpus.sha256."""
    if allow_unfrozen:
        return None
    try:
        corpus_hash.verify_sidecar(
            fingerprint,
            ac_corpus.SIDECAR,
            target=ac_corpus.TASKS,
            hex_length=ac_corpus.FINGERPRINT_LEN,
        )
    except CorpusDrift as exc:
        return f"{exc} (pass --allow-unfrozen to run anyway)"
    return None


def _normalize_endpoint_url(endpoint: str | None, proxy: ModelProxy | None) -> str | None:
    """Format `--endpoint` (or proxy upstream) as a URL so sanitize_url strips creds/query/private hosts."""
    raw = endpoint.strip() if isinstance(endpoint, str) and endpoint.strip() else None
    if raw is None and proxy is not None:
        raw = f"{proxy.upstream[0]}:{proxy.upstream[1]}"
    if raw is None:
        return None
    return raw if "://" in raw else f"http://{raw}"


def _build_sweep_provenance(
    args,
    *,
    endpoint_model: str,
    fingerprint: str,
    tasks: list[dict],
    workers: int,
    decoding: provenance.DecodingConfig,
    proxy: ModelProxy | None,
) -> dict[str, object]:
    allow_unfrozen = bool(getattr(args, "allow_unfrozen", False))
    prov = provenance.build_provenance(
        suite="agentic_coding",
        model=args.label,
        decoding=decoding,
        endpoint_url=_normalize_endpoint_url(getattr(args, "endpoint", None), proxy),
        corpus_sha256=fingerprint,
        runner_params={
            "agent": getattr(args, "agent", None),
            "endpoint_model": endpoint_model,
            "task_filter": list(args.task) if getattr(args, "task", None) else None,
            "tasks_run": [t["name"] for t in tasks],
            "timeout": getattr(args, "timeout", None),
            "workers": workers,
            "allow_unfrozen": allow_unfrozen,
        },
    )
    prov["frozen"] = not allow_unfrozen
    return prov


def _run_live(args: argparse.Namespace) -> int:
    missing = [
        flag
        for flag, val in (("--agent", args.agent), ("--label", args.label), ("--endpoint", args.endpoint))
        if not val
    ]
    if missing:
        print(f"the following arguments are required: {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        decoding = provenance.decoding_config_from_args(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args.timeout = 900 if args.timeout is None else args.timeout
    args.workers = 1 if args.workers is None else args.workers
    if args.workers < 1:
        print(f"--workers must be >= 1, got {args.workers}", file=sys.stderr)
        return 2
    if args.resume and not args.out:
        print("--resume requires --out", file=sys.stderr)
        return 2
    env = dict(kv.split("=", 1) for kv in args.env)
    host, _, port = args.endpoint.rpartition(":")
    if not host or not port.isdigit():
        print(f"--endpoint must be HOST:PORT, got {args.endpoint!r}", file=sys.stderr)
        return 2
    if unreachable := proxy_unreachable_by(env):
        print(unreachable, file=sys.stderr)
        return 2
    tasks = load_tasks(args.task)
    if not tasks:
        print("no tasks matched", file=sys.stderr)
        return 2

    fingerprint = corpus_fingerprint()
    if drift := _verify_frozen_corpus(fingerprint, allow_unfrozen=getattr(args, "allow_unfrozen", False)):
        print(drift, file=sys.stderr)
        return 2
    wire_model = args.endpoint_model or args.label
    with tempfile.TemporaryDirectory() as proxy_dir:
        proxy_root = Path(proxy_dir)

        def make_proxy(worker_id: int) -> ModelProxy:
            return _create_worker_proxy(
                worker_id,
                host=host,
                port=int(port),
                model=wire_model,
                proxy_dir=proxy_root,
                decoding=decoding,
            )

        print(f"corpus {fingerprint}\nproxying inference for {wire_model} -> {args.endpoint}\n")
        return sweep(
            args,
            tasks,
            env=env,
            proxy=None,
            fingerprint=fingerprint,
            proxy_factory=make_proxy,
            decoding=decoding,
        )


def sweep(
    args,
    tasks: list[dict],
    *,
    env: dict,
    proxy: ModelProxy | None,
    fingerprint: str,
    proxy_factory: Callable[[int], ModelProxy] | None = None,
    decoding: provenance.DecodingConfig | None = None,
) -> int:
    workers = getattr(args, "workers", 1)
    if workers < 1:
        print(f"--workers must be >= 1, got {workers}", file=sys.stderr)
        return 2
    try:
        effective_decoding = decoding if decoding is not None else provenance.decoding_config_from_args(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    task_filter = list(args.task) if args.task else None
    endpoint_model = getattr(args, "endpoint_model", None) or (
        proxy.model if proxy is not None else args.label
    )

    init = _init_checkpoint(
        args,
        env=env,
        endpoint_model=endpoint_model,
        fingerprint=fingerprint,
        task_filter=task_filter,
    )
    if init is None:
        return 2
    checkpoint, resumed = init

    with checkpoint if checkpoint is not None else contextlib.nullcontext():
        remaining_tasks = [t for t in tasks if t["name"] not in resumed]
        coordinator = _SweepCoordinator(
            args,
            env=env,
            fingerprint=fingerprint,
            resumed=resumed,
            checkpoint=checkpoint,
        )

        if remaining_tasks:
            worker_count = min(workers, len(remaining_tasks))
            owned_proxies: list[ModelProxy] = []
            with tempfile.TemporaryDirectory() as fallback_dir:
                try:
                    worker_proxies, owned_proxies = _prepare_sweep_proxies(
                        worker_count,
                        proxy=proxy,
                        proxy_factory=proxy_factory,
                        proxy_dir=Path(fallback_dir),
                        decoding=effective_decoding,
                    )
                    coordinator.register_proxies(worker_proxies)
                    baselines = grader_preflight(remaining_tasks)
                    agent_preflight(args.agent, proxy=worker_proxies[0])
                    baseline_map = baselines if isinstance(baselines, dict) else {}
                    if worker_count == 1:
                        _execute_serial_tasks(
                            coordinator, remaining_tasks, baselines=baseline_map, proxy=worker_proxies[0]
                        )
                    else:
                        _execute_parallel_tasks(
                            coordinator,
                            remaining_tasks,
                            baselines=baseline_map,
                            worker_proxies=worker_proxies,
                        )
                    effective_decoding = _merge_effective_decoding(effective_decoding, worker_proxies)
                finally:
                    for p in owned_proxies:
                        _close_proxy_quietly(p)

        if coordinator.stop_event.is_set():
            if checkpoint is not None:
                checkpoint.close()
                checkpoint.path.unlink(missing_ok=True)
            return 3

        results = [coordinator.results_by_task[t["name"]] for t in tasks]
        _print_sweep_summary(args.label, results)
        if args.out:
            provenance_data = _build_sweep_provenance(
                args,
                endpoint_model=endpoint_model,
                fingerprint=fingerprint,
                tasks=tasks,
                workers=workers,
                decoding=effective_decoding,
                proxy=proxy,
            )
            _write_sweep_results(
                args.out,
                label=args.label,
                fingerprint=fingerprint,
                task_filter=args.task,
                tasks=tasks,
                results=results,
                provenance_data=provenance_data,
            )
        return 0


sys.modules[__name__].__class__ = _CompatModule

if __name__ == "__main__":
    raise SystemExit(main())
