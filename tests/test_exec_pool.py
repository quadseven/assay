"""Offline unit tests for tools/exec_pool.py."""

from __future__ import annotations

import threading
import time

import exec_pool
import pytest


def test_map_bounded_preserves_input_order_and_bounds_concurrency():
    """Verify deterministic input order and peak concurrency <= max_workers."""
    items = list(range(8))
    active = 0
    peak = 0
    lock = threading.Lock()
    barrier = threading.Barrier(3)

    def work(x: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        if x < 3:
            barrier.wait(timeout=2.0)
        # Earlier items sleep longer so later items complete first.
        time.sleep(0.015 * (len(items) - x))
        with lock:
            active -= 1
        return x * 10

    results = exec_pool.map_bounded(items, work, max_workers=3)
    assert results == [x * 10 for x in items]
    assert 2 <= peak <= 3


def test_map_bounded_empty_single_and_workers_one():
    """Verify empty inputs, single-item inputs, and sequential max_workers=1."""
    assert exec_pool.map_bounded([], lambda x: x, max_workers=4) == []
    assert exec_pool.map_bounded([7], lambda x: x + 1, max_workers=4) == [8]

    threads: list[int] = []
    caller_tid = threading.get_ident()

    def record(x: int) -> int:
        threads.append(threading.get_ident())
        return x * 2

    assert exec_pool.map_bounded([1, 2, 3], record, max_workers=1) == [2, 4, 6]
    assert threads == [caller_tid, caller_tid, caller_tid]


@pytest.mark.parametrize("bad_workers", [0, -1, -10, False, True])
def test_map_bounded_rejects_invalid_max_workers(bad_workers):
    """Verify max_workers < 1 or booleans raise ValueError."""
    with pytest.raises(ValueError, match="max_workers"):
        exec_pool.map_bounded([1, 2], lambda x: x, max_workers=bad_workers)


def test_map_bounded_fail_fast_cancels_queued_items_on_exception():
    """Verify fail_fast=True stops queued items after a worker raises."""
    started: list[int] = []
    lock = threading.Lock()
    item0_started = threading.Event()
    release_item0 = threading.Event()

    def work(x: int) -> int:
        with lock:
            started.append(x)
        if x == 0:
            item0_started.set()
            release_item0.wait(timeout=2.0)
            return 0
        if x == 1:
            item0_started.wait(timeout=2.0)
            try:
                raise RuntimeError("boom on item 1")
            finally:
                # Give worker 1 a moment to mark cancel_event before releasing item 0.
                threading.Timer(0.05, release_item0.set).start()
        return x

    with pytest.raises(RuntimeError, match="boom on item 1"):
        exec_pool.map_bounded(list(range(10)), work, max_workers=2, fail_fast=True)

    assert 0 in started
    assert 1 in started
    assert len(started) < 10


def test_map_bounded_raises_first_exception_in_input_order():
    """Verify deterministic exception reporting when multiple items fail."""

    def work(x: int) -> int:
        if x == 0:
            time.sleep(0.03)
            raise ValueError("first error")
        if x == 1:
            raise KeyError("second error")
        return x

    with pytest.raises(ValueError, match="first error"):
        exec_pool.map_bounded([0, 1, 2], work, max_workers=3, fail_fast=False)


def test_map_bounded_should_stop_aborts_remaining_items_sequential_and_concurrent():
    """Verify should_stop halts queued items while keeping completed results in order."""
    seq_seen: list[int] = []

    def seq_work(x: int) -> int:
        seq_seen.append(x)
        return x

    seq_results = exec_pool.map_bounded(
        [1, 2, 3, 4, 5],
        seq_work,
        max_workers=1,
        should_stop=lambda r: r == 2,
    )
    assert seq_results == [1, 2]
    assert seq_seen == [1, 2]

    conc_seen: list[int] = []
    lock = threading.Lock()
    item0_started = threading.Event()
    item1_done = threading.Event()

    def conc_work(x: int) -> int:
        with lock:
            conc_seen.append(x)
        if x == 0:
            item0_started.set()
            item1_done.wait(timeout=2.0)
            return 0
        if x == 1:
            item0_started.wait(timeout=2.0)
            threading.Timer(0.05, item1_done.set).start()
            return -1
        return x

    conc_results = exec_pool.map_bounded(
        list(range(10)),
        conc_work,
        max_workers=2,
        should_stop=lambda r: r < 0,
    )
    assert conc_results[:2] == [0, -1]
    assert len(conc_seen) < 10


def test_map_bounded_respects_preset_and_midrun_stop_event():
    """Verify external stop_event skips unstarted work cleanly."""
    preset = threading.Event()
    preset.set()
    called = False

    def never_called(x: int) -> int:
        nonlocal called
        called = True
        return x

    assert exec_pool.map_bounded([1, 2, 3], never_called, max_workers=2, stop_event=preset) == []
    assert not called

    midrun = threading.Event()
    seen: list[int] = []

    def stop_after_two(x: int) -> int:
        seen.append(x)
        if x == 2:
            midrun.set()
        return x

    results = exec_pool.map_bounded([1, 2, 3, 4], stop_after_two, max_workers=1, stop_event=midrun)
    assert results == [1, 2]
    assert seen == [1, 2]
