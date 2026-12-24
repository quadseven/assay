"""Offline unit tests for tools/gh_client.py and GitHub-backed suite concurrency/caching."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import gh_client
import lanes_collect
import prr_corpus
import prr_history
import prr_replay
import prr_runner
import pytest
import rq_history
import rq_runner

# --- gh_client: concurrency & ordering ---------------------------------------


def test_map_bounded_preserves_input_order_under_out_of_order_completion():
    items = [0, 1, 2, 3, 4, 5]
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
        # Earlier items sleep longer so later items finish first.
        time.sleep(0.02 * (len(items) - x))
        with lock:
            active -= 1
        return x * 10

    result = gh_client.map_bounded(items, work, max_workers=3)
    assert result == [0, 10, 20, 30, 40, 50]
    assert 2 <= peak <= 3


def test_map_bounded_handles_empty_and_invalid_workers():
    assert gh_client.map_bounded([], lambda x: x, max_workers=4) == []
    with pytest.raises(ValueError, match="max_workers"):
        gh_client.map_bounded([1], lambda x: x, max_workers=0)


# --- gh_client: semaphore inspection & forwarding ----------------------------


def test_accepts_semaphore_detects_explicit_params_and_partials():
    def kw_only(x, *, semaphore=None):
        return (x, semaphore)

    def pos_or_kw(x, semaphore=None):
        return (x, semaphore)

    def explicit_with_kwargs(x, *, semaphore=None, **kwargs):
        return (x, semaphore, kwargs)

    def pos_only(semaphore, /):
        return semaphore

    def legacy(x):
        return x

    def bare_kwargs(*args, **kwargs):
        return (args, kwargs)

    assert gh_client.accepts_semaphore(kw_only)
    assert gh_client.accepts_semaphore(pos_or_kw)
    assert gh_client.accepts_semaphore(explicit_with_kwargs)
    assert gh_client.accepts_semaphore(functools.partial(kw_only, 1))
    assert gh_client.accepts_semaphore(functools.partial(pos_or_kw, 1))
    assert gh_client.accepts_semaphore(functools.partial(explicit_with_kwargs, 1, flag=True))

    assert not gh_client.accepts_semaphore(pos_only)
    assert not gh_client.accepts_semaphore(legacy)
    assert not gh_client.accepts_semaphore(functools.partial(legacy, 1))
    assert not gh_client.accepts_semaphore(bare_kwargs)
    assert not gh_client.accepts_semaphore(object())


def test_call_with_semaphore_forwards_or_guards_and_handles_none():
    sem = threading.Semaphore(1)
    seen: list[tuple[object, ...]] = []

    def aware(a, *, flag=False, semaphore=None, **extra):
        # Permit must NOT be pre-acquired when forwarded; the callable owns it.
        permit_free = semaphore.acquire(blocking=False) if semaphore is not None else None
        if permit_free:
            semaphore.release()
        seen.append((a, flag, semaphore, extra, permit_free))
        return "aware"

    # semaphore=None calls directly without forwarding semaphore.
    assert gh_client.call_with_semaphore(aware, "x", flag=True, note="n") == "aware"
    assert seen[-1] == ("x", True, None, {"note": "n"}, None)

    # semaphore provided to aware function: forwarded without pre-acquiring.
    assert gh_client.call_with_semaphore(aware, "y", semaphore=sem, flag=True, note="m") == "aware"
    assert seen[-1] == ("y", True, sem, {"note": "m"}, True)

    # functools.partial wrapping an aware function also receives semaphore.
    partial_aware = functools.partial(aware, flag=True)
    assert gh_client.call_with_semaphore(partial_aware, "z", semaphore=sem) == "aware"
    assert seen[-1] == ("z", True, sem, {}, True)

    # Legacy stub without semaphore is guarded with `with semaphore:`.
    held_during_legacy: list[bool] = []

    def legacy_stub(a, *, flag=False):
        held_during_legacy.append(not sem.acquire(blocking=False))
        return (a, flag)

    assert gh_client.call_with_semaphore(legacy_stub, "u", semaphore=None, flag=True) == ("u", True)
    assert held_during_legacy == [False]
    sem.release()  # release the probe acquire from the semaphore=None call

    assert gh_client.call_with_semaphore(legacy_stub, "v", semaphore=sem, flag=True) == ("v", True)
    assert held_during_legacy[-1] is True
    # Permit is released after the call returns.
    assert sem.acquire(blocking=False)
    sem.release()

    # Bare **kwargs stub without explicit semaphore is also guarded (not bypassed).
    held_during_kwargs: list[bool] = []

    def kwargs_stub(*args, **kwargs):
        assert "semaphore" not in kwargs
        held_during_kwargs.append(not sem.acquire(blocking=False))
        return (args, kwargs)

    assert gh_client.call_with_semaphore(kwargs_stub, "k", semaphore=sem, extra=1) == (("k",), {"extra": 1})
    assert held_during_kwargs == [True]
    assert sem.acquire(blocking=False)
    sem.release()

    # Permit is released even when the guarded legacy stub raises.
    def failing_legacy():
        assert not sem.acquire(blocking=False)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        gh_client.call_with_semaphore(failing_legacy, semaphore=sem)
    assert sem.acquire(blocking=False)
    sem.release()


# --- gh_client: atomic disk cache --------------------------------------------


def test_disk_cache_read_write_warm_hit_and_no_cache_refresh(tmp_path):
    cache = gh_client.DiskCache(tmp_path)
    calls = 0

    def fetch() -> dict:
        nonlocal calls
        calls += 1
        return {"v": calls}

    key = ("endpoint", "example/private-secret-repo", "abc123")
    first = cache.get_or_fetch(key, fetch)
    assert first == {"v": 1}
    assert calls == 1

    # Cache path uses SHA-256 digest only: no repo name in filename and no leftover .tmp files.
    path = cache.path_for(key)
    assert path.exists()
    assert "private-secret-repo" not in str(path)
    assert not list(tmp_path.rglob("*.tmp"))

    # Warm hit: zero fetch calls.
    second = cache.get_or_fetch(key, fetch)
    assert second == {"v": 1}
    assert calls == 1

    # --no-cache bypasses cache read and refreshes disk entry.
    third = cache.get_or_fetch(key, fetch, no_cache=True)
    assert third == {"v": 2}
    assert calls == 2

    # Subsequent cached read sees the refreshed value.
    fourth = cache.get_or_fetch(key, fetch)
    assert fourth == {"v": 2}
    assert calls == 2


def test_disk_cache_recovers_from_corrupt_entry_and_handles_concurrent_writers(tmp_path):
    cache = gh_client.DiskCache(tmp_path)
    key = ("diff", "example/widgets", "sha1")
    path = cache.path_for(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{truncated json", encoding="utf-8")

    # Corrupt file is treated as a miss and atomically replaced.
    assert cache.read(key) == (False, None)
    assert cache.get_or_fetch(key, lambda: "fresh-diff") == "fresh-diff"
    assert cache.read(key) == (True, "fresh-diff")

    # Concurrent writers to the same key leave valid JSON and zero temp files.
    def write_value(i: int) -> str:
        cache.write(key, {"writer": i})
        return "ok"

    gh_client.map_bounded(list(range(12)), write_value, max_workers=6)
    hit, value = cache.read(key)
    assert hit and isinstance(value, dict) and "writer" in value
    assert not list(tmp_path.rglob("*.tmp"))


def test_disk_cache_does_not_persist_on_fetch_error(tmp_path):
    cache = gh_client.DiskCache(tmp_path)
    key = ("diff", "example/widgets", "bad")

    def boom():
        raise gh_client.GitHubError("network down")

    with pytest.raises(gh_client.GitHubError, match="network down"):
        cache.get_or_fetch(key, boom)
    assert cache.read(key) == (False, None)


def test_disk_cache_skips_fsync_by_default(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path)
    fsync_calls: list[int] = []
    monkeypatch.setattr(gh_client.os, "fsync", fsync_calls.append)

    cache.write(("write", "example/widgets", "1"), {"ok": True})
    fetched = cache.get_or_fetch(("fetch", "example/widgets", "2"), lambda: {"ok": 2})

    assert fetched == {"ok": 2}
    assert cache.read(("write", "example/widgets", "1")) == (True, {"ok": True})
    assert cache.read(("fetch", "example/widgets", "2")) == (True, {"ok": 2})
    assert fsync_calls == []
    assert not list(tmp_path.rglob("*.tmp"))


def test_disk_cache_write_fsync_opt_in_syncs_before_replace(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path)
    key = ("durable", "example/widgets", "1")
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def tracked_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def tracked_replace(src, dst) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(gh_client.os, "fsync", tracked_fsync)
    monkeypatch.setattr(gh_client.os, "replace", tracked_replace)

    cache.write(key, {"durable": True}, fsync=True)

    assert events == ["fsync", "replace"]
    assert cache.read(key) == (True, {"durable": True})
    assert not list(tmp_path.rglob("*.tmp"))


def test_disk_cache_write_cleans_up_temp_file_on_failure(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path)
    key = ("fail", "example/widgets", "1")
    cache.write(key, {"v": "original"})

    real_fdopen = os.fdopen

    class _FailingHandle:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, _data: str) -> int:
            raise OSError("disk full")

        def __enter__(self) -> _FailingHandle:
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            self._inner.__exit__(exc_type, exc, tb)

    def failing_fdopen(fd: int, *args, **kwargs) -> _FailingHandle:
        return _FailingHandle(real_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(gh_client.os, "fdopen", failing_fdopen)

    with pytest.raises(OSError, match="disk full"):
        cache.write(key, {"v": "corrupted"})

    assert not list(tmp_path.rglob("*.tmp"))
    assert cache.read(key) == (True, {"v": "original"})


def test_disk_cache_recovers_from_invalid_utf8_entry(tmp_path):
    cache = gh_client.DiskCache(tmp_path)
    key = ("diff", "example/widgets", "invalid-utf8")
    path = cache.path_for(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xfe")

    # Invalid UTF-8 bytes are treated as a miss and atomically replaced.
    assert cache.read(key) == (False, None)
    assert cache.get_or_fetch(key, lambda: {"recovered": True}) == {"recovered": True}
    assert cache.read(key) == (True, {"recovered": True})


# --- gh_client: transient retry & rate-limit backoff -------------------------


@pytest.mark.parametrize(
    "stderr",
    [
        "HTTP 500: Internal Server Error",
        "HTTP 502: Bad Gateway",
        "HTTP 503: Service Unavailable",
        "HTTP 504: Gateway Timeout",
        "request timed out",
        "read tcp: connection reset by peer",
        "unexpected EOF",
        "unexpected end of JSON input",
    ],
)
def test_gh_retries_transient_errors_with_exponential_backoff(stderr):
    responses = [
        SimpleNamespace(returncode=1, stdout="", stderr=stderr),
        SimpleNamespace(returncode=1, stdout="", stderr=stderr),
        SimpleNamespace(returncode=0, stdout="ok", stderr=""),
    ]
    sleeps: list[float] = []
    out = gh_client.gh(
        "api",
        "repos/example/widgets",
        attempts=4,
        base_backoff=0.5,
        run_fn=lambda *a, **kw: responses.pop(0),
        sleep_fn=sleeps.append,
    )
    assert out == "ok"
    assert sleeps == [0.5, 1.0]


def test_gh_retries_subprocess_timeout_expired():
    calls = 0
    sleeps: list[float] = []

    def fake_run(cmd, **kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        return SimpleNamespace(returncode=0, stdout="recovered", stderr="")

    out = gh_client.gh("api", "repos/example/widgets", run_fn=fake_run, sleep_fn=sleeps.append)
    assert out == "recovered"
    assert calls == 2
    assert sleeps == [0.5]


def test_gh_json_and_jsonl_retry_truncated_json_stdout():
    responses = [
        SimpleNamespace(returncode=0, stdout='{"incomplete": ', stderr=""),
        SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr=""),
    ]
    sleeps: list[float] = []
    data = gh_client.gh_json(
        "api",
        "repos/example/widgets",
        run_fn=lambda *a, **kw: responses.pop(0),
        sleep_fn=sleeps.append,
    )
    assert data == {"ok": True}
    assert sleeps == [0.5]

    lines_responses = [
        SimpleNamespace(returncode=0, stdout='{"a": 1}\n{"b": ', stderr=""),
        SimpleNamespace(returncode=0, stdout='{"a": 1}\n{"b": 2}\n', stderr=""),
    ]
    sleeps.clear()
    rows = gh_client.gh_jsonl(
        "api",
        "--paginate",
        "repos/example/widgets/pulls",
        run_fn=lambda *a, **kw: lines_responses.pop(0),
        sleep_fn=sleeps.append,
    )
    assert rows == [{"a": 1}, {"b": 2}]
    assert sleeps == [0.5]


@pytest.mark.parametrize(
    ("stderr", "expected_sleep"),
    [
        ("HTTP 429: Too Many Requests", 5.0),
        ("HTTP 403: API rate limit exceeded", 5.0),
        ("HTTP 403: You have exceeded a secondary rate limit", 5.0),
        ("HTTP 429: rate limit exceeded; Retry-After: 12", 12.0),
        ("HTTP 429: rate limit exceeded; Retry-After: 999", 60.0),
    ],
)
def test_gh_rate_limit_pauses_and_respects_retry_after(stderr, expected_sleep):
    responses = [
        SimpleNamespace(returncode=1, stdout="", stderr=stderr),
        SimpleNamespace(returncode=0, stdout="ok", stderr=""),
    ]
    sleeps: list[float] = []
    out = gh_client.gh(
        "api",
        "repos/example/widgets",
        rate_limit_backoff=5.0,
        max_rate_limit_sleep=60.0,
        run_fn=lambda *a, **kw: responses.pop(0),
        sleep_fn=sleeps.append,
    )
    assert out == "ok"
    assert sleeps == [expected_sleep]


@pytest.mark.parametrize(
    "stderr",
    [
        "HTTP 401: Bad credentials",
        "HTTP 403: Resource not accessible by integration",
        "HTTP 404: Not Found",
    ],
)
def test_gh_does_not_retry_non_transient_client_errors(stderr):
    calls = 0
    sleeps: list[float] = []

    def fake_run(*a, **kw):
        nonlocal calls
        calls += 1
        return SimpleNamespace(returncode=1, stdout="", stderr=stderr)

    with pytest.raises(gh_client.GitHubError, match="failed"):
        gh_client.gh("api", "repos/example/widgets", run_fn=fake_run, sleep_fn=sleeps.append)
    assert calls == 1
    assert sleeps == []


# --- pr_review: caching, concurrency, ordering, error isolation --------------


def test_prr_history_collect_caches_and_supports_no_cache(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path)
    calls = 0

    def fake_gh(*args, **kw):
        nonlocal calls
        calls += 1
        return ""

    def fake_gh_json(*args, **kw):
        nonlocal calls
        calls += 1
        url = args[1]
        if "check-runs" in url:
            return {
                "check_runs": [
                    {
                        "name": prr_history.VERDICT_CHECK,
                        "status": "completed",
                        "conclusion": "success",
                        "completed_at": "2026-11-01T00:05:00Z",
                        "output": {"title": "Elder clear"},
                    }
                ]
            }
        if "check-suites" in url:
            return {"check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]}
        return {"commit": {"committer": {"date": "2026-11-01T00:00:00Z"}}}

    monkeypatch.setattr(prr_history, "gh", fake_gh)
    monkeypatch.setattr(prr_history, "gh_json", fake_gh_json)

    first = prr_history.collect("example/widgets", 7, "a" * 40, "2026-11-02T00:00:00Z", cache=cache)
    assert calls == 3
    assert first["verdict"]["conclusion"] == "success"
    assert first["pushed_at"] == "2026-11-01T00:01:00Z"

    # Warm rerun: zero GitHub calls.
    second = prr_history.collect("example/widgets", 7, "a" * 40, "2026-11-02T00:00:00Z", cache=cache)
    assert second == first
    assert calls == 3

    # --no-cache bypasses read and refreshes cache.
    third = prr_history.collect(
        "example/widgets", 7, "a" * 40, "2026-11-02T00:00:00Z", cache=cache, no_cache=True
    )
    assert third == first
    assert calls == 6


def test_prr_runner_concurrent_ordering_and_error_isolation():
    cases = [
        {"id": f"c{i}", "repo": "example/widgets", "pr": i, "kind": "clean", "defects": []} for i in range(6)
    ]
    params = {"threshold": "medium", "pr_threshold": "high", "slack": 3}

    def observe(raw: dict) -> dict:
        idx = raw["pr"]
        time.sleep(0.01 * (6 - idx))
        if idx == 2:
            raise prr_corpus.GitHubError("transient exhausted")
        if idx == 4:
            return {"status": "error", "error": "degraded", "findings": []}
        return {"status": "scored", "findings": [], "verdict_seconds": idx}

    records, results, errors = prr_runner.run(cases, observe, params, workers=4)
    assert [r["id"] for r in records] == [f"c{i}" for i in range(6)]
    assert [r.case.id for r in results] == [f"c{i}" for i in range(6)]
    assert [r["status"] for r in records] == ["scored", "scored", "error", "scored", "error", "scored"]
    assert errors == ["c2: transient exhausted", "c4: degraded"]


def test_prr_runner_historical_verifies_corpus_before_fetching(tmp_path, monkeypatch):
    bad_cases = tmp_path / "cases.json"
    bad_cases.write_text('{"version": 1, "cases": []}', encoding="utf-8")
    monkeypatch.setattr(prr_corpus, "CASES", bad_cases)
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(prr_runner, "observe_history", fail_if_called)
    with pytest.raises(prr_corpus.CorpusDrift):
        prr_runner.main(
            [
                "--historical",
                "--grug-sha",
                "abc1234",
                "--out",
                str(tmp_path / "out.json"),
                "--gh-workers",
                "4",
            ]
        )
    assert not called


def test_prr_replay_caching_and_no_cache_refresh(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path)
    diff_calls = 0
    text_calls = 0

    def fake_gh(*args, **kw):
        nonlocal diff_calls
        diff_calls += 1
        return "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"

    def fake_gh_json(*args, **kw):
        nonlocal text_calls
        text_calls += 1
        return {"title": "Fix", "body": "Details"}

    monkeypatch.setattr(prr_corpus, "gh", fake_gh)
    monkeypatch.setattr(prr_corpus, "gh_json", fake_gh_json)

    d1 = prr_replay.compare_diff("example/widgets", "b" * 40, "h" * 40, cache=cache)
    d2 = prr_replay.compare_diff("example/widgets", "b" * 40, "h" * 40, cache=cache)
    assert d1 == d2
    assert diff_calls == 1
    prr_replay.compare_diff("example/widgets", "b" * 40, "h" * 40, cache=cache, no_cache=True)
    assert diff_calls == 2

    t1 = prr_replay.pr_text("example/widgets", 3, cache=cache)
    t2 = prr_replay.pr_text("example/widgets", 3, cache=cache)
    assert t1 == t2 == {"title": "Fix", "body": "Details"}
    assert text_calls == 1
    prr_replay.pr_text("example/widgets", 3, cache=cache, no_cache=True)
    assert text_calls == 2


def test_prr_replay_concurrent_ordering_and_error_isolation():
    cases = [
        {
            "id": f"r{i}",
            "repo": "example/widgets",
            "pr": i,
            "kind": "clean",
            "base_sha": f"{i}" * 40,
            "head_sha": f"{i}" * 40,
            "merged_at": "2026-10-01T00:00:00Z",
            "defects": [],
        }
        for i in range(5)
    ]

    def fetch_diff(repo, base, head):
        idx = int(head[0])
        time.sleep(0.01 * (5 - idx))
        if idx == 1:
            raise prr_corpus.GitHubError("missing")
        return "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"

    def review(fixtures):
        assert [f["id"] for f in fixtures] == ["r0", "r2", "r3", "r4"]
        return [SimpleNamespace(error="", findings=(), seconds=1) for _ in fixtures]

    rows = prr_replay.replay(
        cases,
        review,
        fetch_diff=fetch_diff,
        fetch_text=lambda r, n: {"title": f"T{n}", "body": ""},
        gh_workers=4,
        allow_unverified=True,
    )
    assert list(rows) == ["r0", "r1", "r2", "r3", "r4"]
    assert rows["r1"]["status"] == "error"
    assert [rows[f"r{i}"]["status"] for i in (0, 2, 3, 4)] == ["scored", "scored", "scored", "scored"]


# --- loom_lanes: concurrent collection without cache -------------------------


def _lanes_pr_list_response(repo: str) -> list[dict]:
    now = datetime.now(UTC).replace(microsecond=0)
    created_at = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    merged_at = (now - timedelta(hours=23)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return [
        {
            "number": 1,
            "title": "PR 1",
            "headRefName": "loom/1-a",
            "body": f"Loom ticket {repo.replace('/', '.')}-5, lane codex, model m.",
            "state": "MERGED",
            "createdAt": created_at,
            "mergedAt": merged_at,
            "url": f"https://github.com/{repo}/pull/1",
        },
        {
            "number": 2,
            "title": "PR 2",
            "headRefName": "loom/2-b",
            "body": f"Loom ticket {repo.replace('/', '.')}-6, lane codex, model m.",
            "state": "MERGED",
            "createdAt": created_at,
            "mergedAt": merged_at,
            "url": f"https://github.com/{repo}/pull/2",
        },
    ]


def _lanes_issue_view_response(args: tuple[str, ...]) -> dict:
    num = int(args[2])
    return {
        "number": num,
        "title": f"Ticket {num}",
        "body": "",
        "comments": [],
        "createdAt": "2026-10-05T00:00:00Z",
        "url": f"https://github.com/{args[4]}/issues/{num}",
    }


_LANES_JSON_HANDLERS = {
    ("repo", "view"): lambda args: {"isPrivate": args[-1].endswith("b")},
    ("pr", "list"): lambda args: _lanes_pr_list_response(args[3]),
    ("issue", "list"): lambda args: [],
    ("issue", "view"): _lanes_issue_view_response,
}


class _LanesCollectStub:
    """Thread-safe stub tracking peak concurrency and call history for lanes_collect."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()
        self.gh_calls: list[tuple[str, ...]] = []

    def _run_tracked(self, args: tuple[str, ...], fn):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.gh_calls.append(args)
        try:
            time.sleep(0.01)
            return fn()
        finally:
            with self.lock:
                self.active -= 1

    def gh_json(self, *args: str):
        handler = _LANES_JSON_HANDLERS.get(args[:2])
        if handler is None:
            raise AssertionError(f"unexpected gh_json call: {args}")
        return self._run_tracked(args, lambda: handler(args))

    def gh(self, *args: str) -> str:
        comment = json.dumps({"login": "review-bot", "body": "high | _bug_ | `r`", "reply": None}) + "\n"
        return self._run_tracked(args, lambda: comment)


def test_lanes_collect_parallel_repos_tickets_comments_and_uncached(tmp_path, monkeypatch):
    stub = _LanesCollectStub()
    monkeypatch.setattr(lanes_collect, "gh_json", stub.gh_json)
    monkeypatch.setattr(lanes_collect, "gh", stub.gh)
    monkeypatch.setattr(lanes_collect, "HERE", tmp_path)
    monkeypatch.setattr(lanes_collect, "RESULTS", tmp_path / "results")

    out_path = tmp_path / "scoreboard.json"
    code = lanes_collect.main(
        [
            "--repo",
            "example/repo-a",
            "--repo",
            "example/repo-b",
            "--bot",
            "review-bot",
            "--gh-workers",
            "3",
            "--out",
            str(out_path),
        ]
    )
    assert code == 0
    assert stub.peak <= 3

    saved_files = list((tmp_path / "results").glob("collected-*.json"))
    assert len(saved_files) == 1
    saved = json.loads(saved_files[0].read_text(encoding="utf-8"))
    assert [r["repo"] for r in saved["repos"]] == ["example/repo-a", "example/repo-b"]
    assert [r["private"] for r in saved["repos"]] == [False, True]
    assert [t["number"] for t in saved["repos"][0]["tickets"]] == [5, 6]
    assert list(saved["repos"][0]["reviews"]) == ["1", "2"]

    # Live queries are uncached by default: a second collect_repo call hits gh again.
    before = len(stub.gh_calls)
    lanes_collect.collect_repo("example/repo-a", "2026-10-01", "review-bot", gh_workers=2)
    assert len(stub.gh_calls) > before


# --- review_quality: retried diff, caching, concurrent load, CLI flags -------


def test_rq_history_gh_diff_retries_and_caches(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path)
    calls: list[tuple[str, ...]] = []

    def fake_gh(*args, **kw):
        calls.append(args)
        return "diff --git a/x.py b/x.py\n"

    monkeypatch.setattr(gh_client, "gh", fake_gh)
    base, head = "b" * 40, "h" * 40

    d1 = rq_history.gh_diff("example/widgets", base, head, cache=cache)
    d2 = rq_history.gh_diff("example/widgets", base, head, cache=cache)
    assert d1 == d2 == "diff --git a/x.py b/x.py\n"
    assert len(calls) == 1
    assert calls[0] == (
        "api",
        f"repos/example/widgets/compare/{base}...{head}",
        "-H",
        "Accept: application/vnd.github.diff",
    )

    rq_history.gh_diff("example/widgets", base, head, cache=cache, no_cache=True)
    assert len(calls) == 2


def test_rq_history_load_cases_concurrent_order_and_drift_guard(tmp_path, monkeypatch):
    # Concurrent load preserves exact corpus order.
    expected_ids = [f"hist-{c['id']}" for c in json.loads(rq_history.CASES.read_text())["cases"]]

    def fake_fetch(repo: str, base_sha: str, head_sha: str) -> str:
        time.sleep(0.0005 * (int(head_sha[:2], 16) % 5))
        return f"diff:{repo}:{base_sha}:{head_sha}"

    cases = rq_history.load_cases(fetch=fake_fetch, gh_workers=6, allow_unverified=True)
    assert [c.case_id for c in cases] == expected_ids

    # CorpusDrift is raised before any concurrent fetch starts.
    drifted = tmp_path / "cases.json"
    drifted.write_text('{"version": 1, "cases": []}', encoding="utf-8")
    monkeypatch.setattr(rq_history, "CASES", drifted)
    fetch_called = False

    def fail_fetch(repo: str, base_sha: str, head_sha: str) -> str:
        nonlocal fetch_called
        fetch_called = True
        return ""

    with pytest.raises(rq_history.CorpusDrift):
        rq_history.load_cases(fetch=fail_fetch, gh_workers=6, allow_unverified=True)
    assert not fetch_called


def test_rq_runner_cli_flags_gh_workers_and_no_cache(monkeypatch):
    monkeypatch.setattr("sys.argv", ["rq_runner.py", "--historical", "--gh-workers", "4", "--no-cache"])
    args = rq_runner._args()
    assert args.historical is True
    assert args.gh_workers == 4
    assert args.no_cache is True

    monkeypatch.setattr("sys.argv", ["rq_runner.py", "--historical", "--gh-workers", "0"])
    with pytest.raises(SystemExit):
        rq_runner._args()
