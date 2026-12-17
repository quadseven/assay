"""Stdlib-only opt-in bounded worker execution helper.

Provides deterministic input-order execution over a sequence of items with
bounded concurrency, fail-fast cancellation on exceptions or stop predicates,
and cooperative stop-event checks.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, TypeVar

DEFAULT_WORKERS = 4

T = TypeVar("T")
R = TypeVar("R")

_SKIPPED = object()


def _is_stopped(cancel_event: threading.Event, stop_event: threading.Event | None) -> bool:
    """Return True when either the internal cancel event or caller stop_event is set."""
    return cancel_event.is_set() or (stop_event is not None and stop_event.is_set())


def _run_sequential(
    items: Sequence[T],
    fn: Callable[[T], R],
    *,
    cancel_event: threading.Event,
    stop_event: threading.Event | None,
    should_stop: Callable[[R], bool] | None,
) -> list[R]:
    """Execute ``fn`` sequentially in input order with stop checks."""
    results: list[R] = []
    for item in items:
        if _is_stopped(cancel_event, stop_event):
            break
        result = fn(item)
        results.append(result)
        if should_stop is not None and should_stop(result):
            cancel_event.set()
            break
    return results


def _collect_futures(
    futures: Sequence[Future[Any]],
    *,
    cancel_event: threading.Event,
) -> list[Any]:
    """Collect completed future results in input order, cancelling pending work on error."""
    results: list[Any] = []
    try:
        for future in futures:
            if future.cancelled():
                continue
            value = future.result()
            if value is not _SKIPPED:
                results.append(value)
    except BaseException:
        cancel_event.set()
        for pending in futures:
            pending.cancel()
        raise
    return results


def _make_bounded_worker(
    fn: Callable[[T], R],
    *,
    semaphore: threading.Semaphore,
    cancel_event: threading.Event,
    stop_event: threading.Event | None,
    fail_fast: bool,
    should_stop: Callable[[R], bool] | None,
) -> Callable[[T], Any]:
    """Return a semaphore-bounded worker callable honoring cancellation and `should_stop`."""

    def _run_item(item: T) -> Any:
        if _is_stopped(cancel_event, stop_event):
            return _SKIPPED
        with semaphore:
            if _is_stopped(cancel_event, stop_event):
                return _SKIPPED
            try:
                result = fn(item)
            except BaseException:
                if fail_fast:
                    cancel_event.set()
                raise
            if should_stop is not None and should_stop(result):
                cancel_event.set()
            return result

    return _run_item


def map_bounded(
    items: Sequence[T],
    fn: Callable[[T], R],
    *,
    max_workers: int = DEFAULT_WORKERS,
    fail_fast: bool = False,
    stop_event: threading.Event | None = None,
    should_stop: Callable[[R], bool] | None = None,
) -> list[R]:
    """Apply ``fn`` across ``items`` with bounded workers, preserving input order.

    Parameters
    ----------
    items:
        Ordered input items to process.
    fn:
        Worker callable invoked once per non-skipped item.
    max_workers:
        Upper bound on concurrent worker executions (must be >= 1).
    fail_fast:
        When True, an exception raised by any worker immediately signals
        cancellation so queued items are skipped and pending futures cancelled.
    stop_event:
        Optional external ``threading.Event`` checked before starting each item.
    should_stop:
        Optional predicate evaluated on each result; when it returns True,
        subsequent queued items are skipped while preserving completed results
        in input order.
    """
    if isinstance(max_workers, bool) or max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if not items:
        return []

    cancel_event = threading.Event()
    if _is_stopped(cancel_event, stop_event):
        return []

    if max_workers == 1 or len(items) == 1:
        return _run_sequential(
            items,
            fn,
            cancel_event=cancel_event,
            stop_event=stop_event,
            should_stop=should_stop,
        )

    workers = min(max_workers, len(items))
    worker = _make_bounded_worker(
        fn,
        semaphore=threading.Semaphore(workers),
        cancel_event=cancel_event,
        stop_event=stop_event,
        fail_fast=fail_fast,
        should_stop=should_stop,
    )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, item) for item in items]
        return _collect_futures(futures, cancel_event=cancel_event)
