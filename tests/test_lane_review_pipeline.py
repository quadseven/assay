"""Pins lane_review's full-pipeline replay: routing from the checkout's
manifest, isolation from every host but the gateway, and the reply cache.

A stub grug checkout stands in for the real one. Its `dispatch_code_review`
touches every seam the replay patches, so a seam that stops being patched
shows up here as a leaked call or a lost verdict, with no network."""

import gc
import json
import os
import sys
import textwrap
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import lr_pipeline
import pytest

_MANIFEST = """
          env:
            - {name: GRUG_REVIEW_BACKEND_PRIORITY, value: cloud}
            - {name: GRUG_CLOUD_FREE_POOL, value: "true"}
            - {name: GRUG_DISABLED_BACKENDS, value: "opencode-go,openrouter:paid"}
            - {name: GRUG_OPENROUTER_API_KEY_SSM, value: /llm/key}
            - {name: GRUG_CAVE_GATEWAY_URL, value: http://gateway.cluster.svc:8080}
            - {name: GRUG_CAVE_REVIEW_MODEL, value: "spark:warm-any"}
            - {name: GRUG_DEEP_SAMPLE_RATE, value: "0.20"}
            - {name: GRUG_PG_POOL_MAX, value: "10"}
"""

_STUBS = {
    "llm_client.py": """
        import dataclasses
        import httpx
        CALLS = []
        HEADERS = []
        @dataclasses.dataclass(frozen=True)
        class Backend:
            value: str
        @dataclasses.dataclass(frozen=True)
        class BackendConfig:
            backend: Backend
            url: str
            model: str
            extra_headers: dict = dataclasses.field(default_factory=dict)
        def _call_backend(config, messages, cancel_event=None):
            CALLS.append((config.backend.value, messages))
            HEADERS.append(config.extra_headers)
            if config.backend.value == "free-pool":
                return httpx.Response(429, text="busy", request=httpx.Request("POST", config.url))
            return httpx.Response(200, json={"model": "stub-model", "n": len(CALLS)},
                                  request=httpx.Request("POST", config.url))
        def _load_poolside_key(): return "real-key"
        def _load_openrouter_key(): return "real-key"
        def _load_opencode_go_key(): return "real-key"
    """,
    "github_app_auth/__init__.py": """
        def get_install_token(installation_id): raise AssertionError("minted a real token")
    """,
    "adapters/__init__.py": "",
    "adapters/install_store.py": """
        def get_elder_last_reviewed(**_k): raise AssertionError("read the store")
        def put_elder_last_reviewed(**_k): raise AssertionError("wrote the store")
    """,
    "personas/__init__.py": "",
    "personas/review_publish.py": """
        from concurrent.futures import ThreadPoolExecutor
        def fetch_file_contents(_token, _owner, _repo, paths, ref):
            import lr_pipeline
            def fetch(path):
                run = lr_pipeline._CURRENT.run
                source = run.added if ref == "f" * 40 else run.base
                return path, source.get(path)
            with ThreadPoolExecutor(max_workers=2) as pool:
                return {path: text for path, text in pool.map(fetch, paths) if text is not None}
        def is_real_degradation(reason): return bool(reason)
        def with_install_token_retry(installation_id, fn): raise AssertionError("real token")
    """,
    "personas/code_reviewer/__init__.py": "",
    "personas/code_reviewer/dispatch.py": """
        from concurrent.futures import ThreadPoolExecutor
        import os
        import types
        import httpx
        import llm_client
        from adapters import install_store
        from personas import review_publish
        from personas.review_publish import fetch_file_contents

        LEAKS = []
        def with_install_token_retry(installation_id, fn): raise AssertionError("real token")
        def fetch_pr_diff(*a, **k): raise AssertionError("fetched a real diff")
        def build_issue_details_fetcher(**k): raise AssertionError("fetched a real issue")
        def post_check_run(*a, **k): raise AssertionError("posted a check")
        def post_review(*a, **k): raise AssertionError("posted a review")
        def plan_publish(evaluation, **k): return evaluation

        def dispatch_code_review(payload, *, blocking):
            pr = payload["pull_request"]
            assert install_store.get_elder_last_reviewed(pr=pr["number"]) is None
            diff = with_install_token_retry(1, lambda t: fetch_pr_diff(t, "o", "r", pr["number"]))
            with ThreadPoolExecutor(max_workers=2) as pool:
                heads_future = pool.submit(
                    fetch_file_contents, "t", "o", "r", ("new.py", "old.py"), pr["head"]["sha"]
                )
                bases_future = pool.submit(
                    fetch_file_contents, "t", "o", "r", ("new.py", "old.py"), pr["base"]["sha"]
                )
                heads = heads_future.result()
                bases = bases_future.result()
            issue = build_issue_details_fetcher(installation_id=1)(7)
            for url in ("https://api.github.com/repos/o/r", "https://example.invalid/x"):
                try:
                    httpx.get(url)
                    LEAKS.append(url)
                except httpx.ConnectError:
                    pass
            assert llm_client._load_openrouter_key() == ""
            assert os.environ["AWS_ACCESS_KEY_ID"] == "replay"
            messages = [{"role": "user", "content": diff}]
            free = llm_client.BackendConfig(llm_client.Backend("free-pool"), "https://gw.invalid/free/v1", "f")
            if llm_client._call_backend(free, messages).status_code == 429:
                cave = llm_client.BackendConfig(llm_client.Backend("cave"), "https://gw.invalid/v1", "m",
                                                {"X-Spark-Priority": "interactive"})
                llm_client._call_backend(cave, messages)
            post_check_run("t")
            findings = []
            if "def new" in diff:
                findings.append(types.SimpleNamespace(rule_name="seen-new", severity="high"))
            if "[ ] Ship it" in issue["body"] and "new.py" in heads and bases == {"old.py": "\\n\\n\\n"}:
                findings.append(types.SimpleNamespace(rule_name="seen-context", severity="medium"))
            plan_publish(types.SimpleNamespace(findings=findings, degraded_reason=None))
            return {"result": "ok"}
    """,
}


@pytest.fixture
def grug(tmp_path):
    root = tmp_path / "grug"
    (root / "k8s").mkdir(parents=True)
    (root / "k8s" / "consumer-deployment.yaml").write_text(_MANIFEST)
    for rel, src in _STUBS.items():
        path = root / "services" / "_shared" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(src))
    env, path, mods = dict(os.environ), list(sys.path), set(sys.modules)
    yield root
    os.environ.clear()
    os.environ.update(env)
    sys.path[:] = path
    for name in set(sys.modules) - mods:
        del sys.modules[name]


def _fixture(fid, label="DAMAGING"):
    diff = (
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n"
        "@@ -0,0 +1,1 @@\n+def new(): pass\n"
    )
    return {
        "id": fid,
        "label": label,
        "classes": ["intent-mismatch"] if label == "DAMAGING" else [],
        "repo": "example/app",
        "title": "Add new",
        "body": "Refs ISSUE-7",
        "diff": diff,
        "files": [
            {"path": "new.py", "status": "added", "base_lines": None, "previous_path": None},
            {"path": "old.py", "status": "modified", "base_lines": 3, "previous_path": None},
        ],
        "linked": [
            {"number": 7, "title": "T", "health": False, "criteria": [{"state": "open", "text": "Ship it"}]}
        ],
    }


def test_routing_comes_from_the_manifest_without_keys_or_cluster_addresses(tmp_path):
    root = tmp_path / "g"
    (root / "k8s").mkdir(parents=True)
    (root / "k8s" / "consumer-deployment.yaml").write_text(_MANIFEST)
    env = lr_pipeline.production_env(root, "https://gateway.example/")
    assert env == {
        "GRUG_REVIEW_BACKEND_PRIORITY": "cloud",
        "GRUG_CLOUD_FREE_POOL": "true",
        "GRUG_DISABLED_BACKENDS": "opencode-go,openrouter:paid",
        "GRUG_CAVE_GATEWAY_URL": "https://gateway.example",
        "GRUG_CAVE_REVIEW_MODEL": "spark:warm-any",
        "GRUG_DEEP_SAMPLE_RATE": "0.20",
    }


def _replay(grug, tmp_path, corpus):
    return lr_pipeline.replay_pipeline(
        grug, corpus, gateway_url="https://gw.invalid", cache_dir=tmp_path / "c", workers=2
    )


def test_replay_is_isolated_and_scores_what_dispatch_published(grug, tmp_path):
    orig_aws_key = os.environ.get("AWS_ACCESS_KEY_ID")
    verdicts, _cache = _replay(grug, tmp_path, [_fixture("a"), _fixture("b", "GOOD")])
    import llm_client
    from personas.code_reviewer import dispatch

    assert dispatch.LEAKS == []
    assert [v.error for v in verdicts] == ["", ""]
    assert verdicts[0].findings == (("seen-new", "high"), ("seen-context", "medium"))
    assert verdicts[0].blocked and verdicts[1].blocked
    # Replay never jumps the gateway queue ahead of live reviews.
    assert {h["X-Spark-Priority"] for h in llm_client.HEADERS} == {"batch"}
    assert os.environ.get("AWS_ACCESS_KEY_ID") == orig_aws_key


def test_replay_reviews_keeps_the_published_findings_and_wall_time(grug, tmp_path):
    reviews, _cache = lr_pipeline.replay_reviews(
        grug, [_fixture("a")], gateway_url="https://gw.invalid", cache_dir=tmp_path / "c", workers=1
    )
    (review,) = reviews
    assert review.fixture_id == "a" and review.error == ""
    assert [f.rule_name for f in review.findings] == ["seen-new", "seen-context"]
    assert isinstance(review.seconds, int) and review.seconds >= 0


def test_a_rerun_walks_the_chain_from_the_cache_failures_included(grug, tmp_path):
    corpus = [_fixture("a"), _fixture("b", "GOOD")]
    verdicts, cache = _replay(grug, tmp_path, corpus)
    import llm_client

    # Per fixture: the free pool's 429, then the Cave's reply. The second
    # fixture repeats the first's messages: each call is its own occurrence.
    tiers = [tier for tier, _ in llm_client.CALLS]
    assert sorted(tiers) == ["cave", "cave", "free-pool", "free-pool"]  # two workers interleave
    assert (cache.hits, cache.misses) == (0, 4)
    rerun, cache = _replay(grug, tmp_path, corpus)
    assert len(llm_client.CALLS) == 4  # no new call
    assert (cache.hits, cache.misses) == (4, 0)
    assert [v.findings for v in rerun] == [v.findings for v in verdicts]
    assert cache.models == {"stub-model": 2}


def test_sample_is_fixed_and_balanced():
    import lr_runner

    corpus = [_fixture(f"d{i}") for i in range(5)] + [_fixture(f"g{i}", "GOOD") for i in range(5)]
    picked = lr_runner.sample(corpus, 2)
    assert [f["label"] for f in picked] == ["DAMAGING", "DAMAGING", "GOOD", "GOOD"]
    assert lr_runner.sample(list(reversed(corpus)), 2) == picked


def test_cache_replays_outcomes_per_tier_in_order(tmp_path):
    import httpx

    cache = lr_pipeline.ReplyCache(tmp_path / "r.jsonl")
    messages = [{"role": "user", "content": "x"}]
    cave, free = cache.digest("cave:/v1", messages), cache.digest("free-pool:/free/v1", messages)
    assert cave != free
    cache.put(cache.next_key(cave), {"body": {"n": 1}, "model": "m1"})
    cache.put(cache.next_key(cave), {"body": {"n": 2}, "model": "m2"})
    cache.put(cache.next_key(free), {"error": "ReadTimeout"})
    again = lr_pipeline.ReplyCache(tmp_path / "r.jsonl")
    first = lr_pipeline._replayed(again.get(again.next_key(cave)), "https://gw.invalid/v1")
    assert first.json() == {"n": 1}
    assert again.get(again.next_key(cave))["body"] == {"n": 2}
    assert again.get(again.next_key(cave)) is None
    with pytest.raises(httpx.ReadTimeout):
        lr_pipeline._replayed(again.get(again.next_key(free)), "https://gw.invalid/free/v1")
    status = lr_pipeline._replayed({"status": 503, "text": "down"}, "https://gw.invalid/v1")
    assert status.status_code == 503
    # A local limiter's error is not an httpx class: made again, not replayed.
    assert lr_pipeline._replayable({"error": "ReadTimeout"})
    assert not lr_pipeline._replayable({"error": "RateLimitTimeoutError"})
    assert again.models == {"m1": 1, "m2": 1}


def test_issue_and_added_files_are_rebuilt_from_the_fixture():
    fx = _fixture("a")
    fx["linked"][0]["criteria"].append({"state": "ticked", "text": "Close ISSUE-3"})
    issue = lr_pipeline._issue(fx["linked"][0])
    assert "## Acceptance criteria" in issue["body"]
    assert "- [ ] Ship it" in issue["body"] and "- [x] Close #3" in issue["body"]
    assert lr_pipeline._added_contents(fx) == {"new.py": "def new(): pass\n"}


def test_index_keeps_rows_whose_run_json_is_gone(tmp_path):
    import lr_index
    import lr_score

    old_row = "| 2026-01-01-old.json | an old run | 1/2 | 1/1 | 2/2 | 0/2 | 0/2 |"
    old_bullet = "- `2026-01-01-old.json`: intent-mismatch 1/2. Rules blocking GOOD: none."
    (tmp_path / "index.md").write_text(f"# lane_review results\n\n{old_row}\n\n{old_bullet}\n")
    verdicts = [lr_score.Verdict("a", "DAMAGING", ("semantic",), (("r", "high"),))]
    score = lr_score.score(verdicts).as_dict()
    (tmp_path / "2026-02-02-new.json").write_text(json.dumps({"source": "a new run", "score": score}))
    page = lr_index.render(tmp_path)
    assert old_row in page and old_bullet in page
    assert "| 2026-02-02-new.json | a new run | 1/1 |" in page
    assert page.index(old_row) < page.index("2026-02-02-new.json")


def test_context_executor_runs_nested_pools_concurrently():
    sentinel = object()
    caller_tid = threading.get_ident()
    outer_barrier = threading.Barrier(2, timeout=5)

    def outer_task(_):
        outer_barrier.wait()
        outer_run = getattr(lr_pipeline._CURRENT, "run", None)
        nested_barrier = threading.Barrier(2, timeout=5)

        def nested_task(_):
            nested_barrier.wait()
            return threading.get_ident(), getattr(lr_pipeline._CURRENT, "run", None)

        with lr_pipeline._ContextThreadPoolExecutor(max_workers=2) as inner:
            nested = list(inner.map(nested_task, (1, 2)))
        return threading.get_ident(), outer_run, nested

    lr_pipeline._CURRENT.run = sentinel
    try:
        with lr_pipeline._ContextThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(outer_task, (1, 2)))
    finally:
        if hasattr(lr_pipeline._CURRENT, "run"):
            del lr_pipeline._CURRENT.run

    for tid, outer_run, nested in results:
        assert tid != caller_tid
        assert outer_run is sentinel
        assert [run for _, run in nested] == [sentinel, sentinel]
        assert len({nested_tid for nested_tid, _ in nested}) == 2


def test_context_executor_cleans_up_reused_worker_thread():
    sentinel = object()

    with lr_pipeline._ContextThreadPoolExecutor(max_workers=1) as pool:
        lr_pipeline._CURRENT.run = sentinel
        try:
            assert pool.submit(lambda: lr_pipeline._CURRENT.run).result() is sentinel

            def boom():
                assert lr_pipeline._CURRENT.run is sentinel
                raise RuntimeError("boom")

            with pytest.raises(RuntimeError, match="boom"):
                pool.submit(boom).result()
        finally:
            if hasattr(lr_pipeline._CURRENT, "run"):
                del lr_pipeline._CURRENT.run

        assert not pool.submit(lambda: hasattr(lr_pipeline._CURRENT, "run")).result()


def test_review_detail_clears_current_run_on_return_and_error(grug, tmp_path):
    run_ok = lr_pipeline._Run(1, _fixture("ok"))
    run_err = lr_pipeline._Run(2, _fixture("err"))
    runs = {1: run_ok, 2: run_err}

    with (
        lr_pipeline._prepared(grug, "https://gw.invalid"),
        lr_pipeline.ReplyCache(tmp_path / "replies.jsonl") as cache,
        lr_pipeline._patched("gw.invalid", runs, cache),
    ):
        review = lr_pipeline._review_detail(run_ok)
        assert review.error == ""
        assert not hasattr(lr_pipeline._CURRENT, "run")

        from personas.code_reviewer import dispatch as cr

        real_dispatch = cr.dispatch_code_review

        def failing_dispatch(_payload, *, blocking):
            assert lr_pipeline._CURRENT.run is run_err
            raise ValueError("simulated failure")

        cr.dispatch_code_review = failing_dispatch
        try:
            failed = lr_pipeline._review_detail(run_err)
        finally:
            cr.dispatch_code_review = real_dispatch

        assert failed.error == "ValueError: simulated failure"
        assert not hasattr(lr_pipeline._CURRENT, "run")


def test_patched_nested_executor_and_published_appends_are_thread_safe(grug, tmp_path):
    run = lr_pipeline._Run(1, _fixture("concurrent"))
    runs = {1: run}

    with (
        lr_pipeline._prepared(grug, "https://gw.invalid"),
        lr_pipeline.ReplyCache(tmp_path / "replies.jsonl") as cache,
        lr_pipeline._patched("gw.invalid", runs, cache),
    ):
        from personas import review_publish
        from personas.code_reviewer import dispatch as cr

        assert cr.ThreadPoolExecutor is lr_pipeline._ContextThreadPoolExecutor
        assert review_publish.ThreadPoolExecutor is lr_pipeline._ContextThreadPoolExecutor

        workers = 4
        per_worker = 50
        barrier = threading.Barrier(workers, timeout=5)

        def worker(worker_id):
            barrier.wait()
            assert lr_pipeline._CURRENT.run is run
            for idx in range(per_worker):
                cr.plan_publish(types.SimpleNamespace(worker_id=worker_id, idx=idx))

        lr_pipeline._CURRENT.run = run
        try:
            with cr.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(worker, wid) for wid in range(workers)]
                for future in futures:
                    future.result()
        finally:
            if hasattr(lr_pipeline._CURRENT, "run"):
                del lr_pipeline._CURRENT.run

    assert len(run.published) == workers * per_worker
    assert {(item.worker_id, item.idx) for item in run.published} == {
        (wid, idx) for wid in range(workers) for idx in range(per_worker)
    }


def test_reply_cache_lazily_opens_reuses_flushes_and_closes_handle(tmp_path):
    path = tmp_path / "replies.jsonl"

    with lr_pipeline.ReplyCache(path) as cache:
        assert cache._file is None
        first_key = cache.next_key(cache.digest("cave:/v1", [{"role": "user", "content": "init"}]))
        cache.put(first_key, {"body": {"n": 1}, "model": "m0"})
        handle = cache._file
        assert handle is not None and not handle.closed

        second_key = cache.next_key(cache.digest("cave:/v1", [{"role": "user", "content": "second"}]))
        cache.put(second_key, {"body": {"n": 2}, "model": "m1"})
        assert cache._file is handle and not handle.closed

        # Every put is flushed immediately, so a reader sees all lines before close().
        reloaded = lr_pipeline.ReplyCache(path)
        assert reloaded.get(first_key)["body"] == {"n": 1}
        assert reloaded.get(second_key)["body"] == {"n": 2}

    assert cache._file is None
    assert handle.closed


def test_reply_cache_handles_concurrent_puts_with_single_handle(tmp_path):
    path = tmp_path / "replies.jsonl"
    threads = 8
    per_thread = 25
    barrier = threading.Barrier(threads, timeout=5)

    with lr_pipeline.ReplyCache(path) as cache:
        first_key = cache.next_key(cache.digest("cave:/v1", [{"role": "user", "content": "init"}]))
        cache.put(first_key, {"body": {"n": -1}, "model": "m0"})
        handle = cache._file

        def writer(tid):
            barrier.wait()
            for idx in range(per_thread):
                digest = cache.digest("cave:/v1", [{"role": "user", "content": f"{tid}-{idx}"}])
                cache.put(cache.next_key(digest), {"body": {"tid": tid, "idx": idx}, "model": "m1"})

        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = [pool.submit(writer, tid) for tid in range(threads)]
            for future in futures:
                future.result()

        assert cache._file is handle and not handle.closed
        assert cache.misses == 1 + threads * per_thread

    reloaded = lr_pipeline.ReplyCache(path)
    assert len(reloaded._rows) == 1 + threads * per_thread
    assert reloaded.get(first_key)["body"] == {"n": -1}


def test_reply_cache_finalizer_closes_handle_without_context_manager(tmp_path):
    path = tmp_path / "replies.jsonl"
    cache = lr_pipeline.ReplyCache(path)
    key = cache.next_key(cache.digest("cave:/v1", [{"role": "user", "content": "gc"}]))
    cache.put(key, {"body": {"n": 1}, "model": "m0"})
    handle = cache._file
    assert handle is not None and not handle.closed

    del cache
    gc.collect()
    assert handle.closed


def _set_current_run(expected: object, unset: object) -> None:
    """Set or clear thread-local `lr_pipeline._CURRENT.run` for stress-test submissions."""
    if expected is unset:
        if hasattr(lr_pipeline._CURRENT, "run"):
            del lr_pipeline._CURRENT.run
    else:
        lr_pipeline._CURRENT.run = expected


def _assert_context_stress_batches(batches) -> None:
    """Assert every submitted task observed its expected context or raised as requested."""
    for batch in batches:
        for future, expected, should_fail in batch:
            if should_fail:
                with pytest.raises(RuntimeError, match="expected task failure"):
                    future.result()
            else:
                assert future.result() == (expected, expected)


def test_context_executor_stress_isolates_and_restores_current_run():
    unset = object()
    submitters = 4
    per_submitter = 25
    start_barrier = threading.Barrier(submitters, timeout=5)

    def check_task(expected, should_fail):
        before = getattr(lr_pipeline._CURRENT, "run", unset)
        time.sleep(0)
        after = getattr(lr_pipeline._CURRENT, "run", unset)
        if before is not expected or after is not expected:
            raise AssertionError(f"context mismatch: expected={expected!r} before={before!r} after={after!r}")
        if should_fail:
            raise RuntimeError("expected task failure")
        return before, after

    def submit_batch(pool, sid):
        start_barrier.wait()
        submitted = []
        try:
            for idx in range(per_submitter):
                expected = unset if idx % 4 == 0 else object()
                should_fail = idx % 5 == 0
                _set_current_run(expected, unset)
                submitted.append((pool.submit(check_task, expected, should_fail), expected, should_fail))
        finally:
            _set_current_run(unset, unset)
        return submitted

    with lr_pipeline._ContextThreadPoolExecutor(max_workers=2) as pool:
        with ThreadPoolExecutor(max_workers=submitters) as callers:
            batches = [
                f.result() for f in [callers.submit(submit_batch, pool, sid) for sid in range(submitters)]
            ]

        _assert_context_stress_batches(batches)

        # Verify both reused worker threads have no stale _CURRENT.run when submitted unset.
        reuse_barrier = threading.Barrier(2, timeout=5)

        def check_clean():
            reuse_barrier.wait()
            time.sleep(0)
            return hasattr(lr_pipeline._CURRENT, "run")

        clean_futures = [pool.submit(check_clean) for _ in range(2)]
        assert [future.result() for future in clean_futures] == [False, False]


def test_reply_cache_stress_serializes_concurrent_put_and_close(tmp_path):
    path = tmp_path / "replies.jsonl"
    writer_threads = 4
    per_writer = 40
    closer_threads = 2
    barrier = threading.Barrier(writer_threads + closer_threads, timeout=5)
    done = threading.Event()
    cache = lr_pipeline.ReplyCache(path)

    def writer(wid):
        barrier.wait()
        for idx in range(per_writer):
            digest = cache.digest("cave:/v1", [{"role": "user", "content": f"w{wid}-{idx}"}])
            cache.put(cache.next_key(digest), {"body": {"wid": wid, "idx": idx}, "model": "m1"})
            time.sleep(0)

    def closer():
        barrier.wait()
        while not done.is_set():
            cache.close()
            time.sleep(0)

    try:
        with ThreadPoolExecutor(max_workers=writer_threads + closer_threads) as pool:
            writer_futures = [pool.submit(writer, wid) for wid in range(writer_threads)]
            closer_futures = [pool.submit(closer) for _ in range(closer_threads)]
            for future in writer_futures:
                future.result()
            done.set()
            for future in closer_futures:
                future.result()
    finally:
        cache.close()

    assert cache._file is None
    assert cache.misses == writer_threads * per_writer

    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == writer_threads * per_writer
    assert {(row["body"]["wid"], row["body"]["idx"]) for row in rows} == {
        (wid, idx) for wid in range(writer_threads) for idx in range(per_writer)
    }


def _run_concurrent_cold_reserve(path, messages, threads):
    barrier = threading.Barrier(threads, timeout=5)
    with lr_pipeline.ReplyCache(path) as cache:
        digest = cache.digest("cave:/v1", messages)

        def cold_worker(tid):
            barrier.wait()
            key, row = cache.reserve(digest, scope="fx-1")
            assert row is None
            cache.put(key, {"body": {"tid": tid}, "model": "m1"})
            return key

        with ThreadPoolExecutor(max_workers=threads) as pool:
            return digest, list(pool.map(cold_worker, range(threads)))


def _run_concurrent_warm_reserve(path, messages, threads):
    barrier = threading.Barrier(threads, timeout=5)
    with lr_pipeline.ReplyCache(path) as reloaded:
        digest = reloaded.digest("cave:/v1", messages)

        def warm_worker(_):
            barrier.wait()
            key, row = reloaded.reserve(digest, scope="fx-1")
            assert row is not None
            return key, row["body"]["tid"]

        with ThreadPoolExecutor(max_workers=threads) as pool:
            warm_results = list(pool.map(warm_worker, range(threads)))
        return warm_results, (reloaded.hits, reloaded.misses)


def test_reply_cache_concurrent_cold_and_warm_reserve_has_no_duplicate_keys(tmp_path):
    path = tmp_path / "replies.jsonl"
    threads = 8
    messages = [{"role": "user", "content": "same prompt"}]

    digest, cold_keys = _run_concurrent_cold_reserve(path, messages, threads)
    assert len(set(cold_keys)) == threads
    assert set(cold_keys) == {f"fx-1:{digest}:{i}" for i in range(threads)}

    disk_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(disk_rows) == threads
    assert len({r["key"] for r in disk_rows}) == threads
    assert {r["body"]["tid"] for r in disk_rows} == set(range(threads))

    warm_results, counts = _run_concurrent_warm_reserve(path, messages, threads)
    assert counts == (threads, 0)
    assert len({k for k, _ in warm_results}) == threads
    assert {tid for _, tid in warm_results} == set(range(threads))


def test_replay_workers_1_and_2_produce_identical_cache_keys_replies_and_verdicts(grug, tmp_path):
    corpus = [_fixture("fx-a"), _fixture("fx-b", "GOOD")]
    v1, c1 = lr_pipeline.replay_pipeline(
        grug, corpus, gateway_url="https://gw.invalid", cache_dir=tmp_path / "w1", workers=1, seed=0
    )
    v2, c2 = lr_pipeline.replay_pipeline(
        grug, corpus, gateway_url="https://gw.invalid", cache_dir=tmp_path / "w2", workers=2, seed=0
    )
    rows1 = {
        r["key"]: r for r in map(json.loads, (tmp_path / "w1" / "replies.jsonl").read_text().splitlines())
    }
    rows2 = {
        r["key"]: r for r in map(json.loads, (tmp_path / "w2" / "replies.jsonl").read_text().splitlines())
    }

    assert set(rows1) == set(rows2)
    assert any(k.startswith("fx-a:") and k.endswith(":0") for k in rows1)
    assert any(k.startswith("fx-b:") and k.endswith(":0") for k in rows1)
    assert (c1.hits, c1.misses) == (0, 4)
    assert (c2.hits, c2.misses) == (0, 4)
    assert [(v.fixture_id, v.findings, v.error) for v in v1] == [
        (v.fixture_id, v.findings, v.error) for v in v2
    ]


def test_reply_cache_digest_is_sensitive_to_model_and_sampling_config(grug, tmp_path):
    messages = [{"role": "user", "content": "check diff"}]
    base = types.SimpleNamespace(backend=types.SimpleNamespace(value="cave"), url="https://gw/v1", model="m1")
    other_model = types.SimpleNamespace(
        backend=types.SimpleNamespace(value="cave"), url="https://gw/v1", model="m2"
    )
    with_temp_0 = types.SimpleNamespace(
        backend=types.SimpleNamespace(value="cave"), url="https://gw/v1", model="m1", temperature=0.0
    )
    with_temp_2 = types.SimpleNamespace(
        backend=types.SimpleNamespace(value="cave"), url="https://gw/v1", model="m1", temperature=0.2
    )
    with_headers = types.SimpleNamespace(
        backend=types.SimpleNamespace(value="cave"),
        url="https://gw/v1",
        model="m1",
        extra_headers={"X-Spark-Priority": "batch"},
    )
    with_extra_body = types.SimpleNamespace(
        backend=types.SimpleNamespace(value="cave"),
        url="https://gw/v1",
        model="m1",
        extra_body={"top_p": 0.9},
    )

    d_base = lr_pipeline.ReplyCache.digest("cave:/v1", messages, base)
    assert d_base == lr_pipeline.ReplyCache.digest("cave:/v1", messages, with_headers)
    assert d_base != lr_pipeline.ReplyCache.digest("cave:/v1", messages, other_model)
    assert d_base != lr_pipeline.ReplyCache.digest("cave:/v1", messages, with_temp_0)
    assert lr_pipeline.ReplyCache.digest("cave:/v1", messages, with_temp_0) != lr_pipeline.ReplyCache.digest(
        "cave:/v1", messages, with_temp_2
    )
    assert d_base != lr_pipeline.ReplyCache.digest("cave:/v1", messages, with_extra_body)

    # End-to-end cache miss when config.model changes on a warm cache.
    cache_dir = tmp_path / "cache"
    corpus = [_fixture("a")]
    _, first = lr_pipeline.replay_pipeline(
        grug, corpus, gateway_url="https://gw.invalid", cache_dir=cache_dir, workers=1
    )
    assert (first.hits, first.misses) == (0, 2)

    from personas.code_reviewer import dispatch as cr

    orig_dispatch = cr.dispatch_code_review

    def dispatch_new_model(payload, *, blocking):
        import llm_client

        messages = [{"role": "user", "content": payload["pull_request"]["title"]}]
        cfg = llm_client.BackendConfig(llm_client.Backend("cave"), "https://gw.invalid/v1", "m-upgraded")
        llm_client._call_backend(cfg, messages)
        cr.plan_publish(types.SimpleNamespace(findings=[], degraded_reason=None))
        return {"result": "ok"}

    cr.dispatch_code_review = dispatch_new_model
    try:
        _, second = lr_pipeline.replay_pipeline(
            grug, corpus, gateway_url="https://gw.invalid", cache_dir=cache_dir, workers=1
        )
        assert (second.hits, second.misses) == (0, 1)
    finally:
        cr.dispatch_code_review = orig_dispatch


def test_seeded_deep_sampling_is_deterministic_across_worker_counts(grug, tmp_path):
    with lr_pipeline._prepared(grug, "https://gw.invalid"):
        from personas.code_reviewer import dispatch as cr

    orig_dispatch = cr.dispatch_code_review

    def sampling_dispatch(payload, *, blocking):
        import random

        rate = float(os.environ.get("GRUG_DEEP_SAMPLE_RATE", "0"))
        # Yield to encourage thread interleaving under workers > 1.
        time.sleep(0.001)
        escalated = random.random() < rate
        findings = [types.SimpleNamespace(rule_name="deep-escalated", severity="high")] if escalated else []
        cr.plan_publish(types.SimpleNamespace(findings=findings, degraded_reason=None))
        return {"result": "ok"}

    corpus = [_fixture(f"fx-{i}") for i in range(12)]
    cr.dispatch_code_review = sampling_dispatch
    try:
        v_w1, _ = lr_pipeline.replay_pipeline(
            grug, corpus, gateway_url="https://gw.invalid", cache_dir=tmp_path / "c1", workers=1, seed=7
        )
        v_w2, _ = lr_pipeline.replay_pipeline(
            grug, corpus, gateway_url="https://gw.invalid", cache_dir=tmp_path / "c2", workers=4, seed=7
        )
        v_other_seed, _ = lr_pipeline.replay_pipeline(
            grug, corpus, gateway_url="https://gw.invalid", cache_dir=tmp_path / "c3", workers=2, seed=99
        )
    finally:
        cr.dispatch_code_review = orig_dispatch

    decisions_w1 = [(v.fixture_id, v.blocked) for v in v_w1]
    decisions_w2 = [(v.fixture_id, v.blocked) for v in v_w2]
    decisions_other = [(v.fixture_id, v.blocked) for v in v_other_seed]
    assert decisions_w1 == decisions_w2
    assert decisions_w1 != decisions_other


def test_review_normalizes_uppercase_and_enum_severities(grug, tmp_path):
    import enum

    class Sev(enum.Enum):
        HIGH = "HIGH"
        CRITICAL = "CRITICAL"

    with lr_pipeline._prepared(grug, "https://gw.invalid"):
        from personas.code_reviewer import dispatch as cr

    orig_dispatch = cr.dispatch_code_review

    def enum_dispatch(payload, *, blocking):
        findings = [
            types.SimpleNamespace(rule_name="r-upper", severity="HIGH"),
            types.SimpleNamespace(rule_name="r-enum", severity=Sev.CRITICAL),
        ]
        cr.plan_publish(types.SimpleNamespace(findings=findings, degraded_reason=None))
        return {"result": "ok"}

    cr.dispatch_code_review = enum_dispatch
    try:
        verdicts, _ = lr_pipeline.replay_pipeline(
            grug, [_fixture("a")], gateway_url="https://gw.invalid", cache_dir=tmp_path / "c", workers=1
        )
    finally:
        cr.dispatch_code_review = orig_dispatch

    (verdict,) = verdicts
    assert verdict.findings == (("r-upper", "high"), ("r-enum", "critical"))
    assert verdict.blocked


def test_index_renders_errors_column_and_backfills_legacy_rows(tmp_path):
    import lr_index
    import lr_score

    legacy_row = "| 2026-01-01-legacy.json | legacy run | 1/2 | 1/1 | 2/2 | 0/2 | 0/2 |"
    modern_kept_row = "| 2026-01-15-modern.json | modern kept | 2/2 | 1/1 | 2/2 | 0/2 | 0/2 | 4 |"
    (tmp_path / "index.md").write_text(f"# lane_review results\n\n{legacy_row}\n{modern_kept_row}\n")

    score_clean = lr_score.score(
        [lr_score.Verdict("a", "DAMAGING", ("semantic",), (("r", "high"),))]
    ).as_dict()
    score_err = lr_score.score(
        [
            lr_score.Verdict("a", "DAMAGING", ("semantic",), (("r", "high"),)),
            lr_score.Verdict("b", "DAMAGING", ("semantic",), error="degraded: timeout"),
            lr_score.Verdict("c", "GOOD", (), error="nothing published"),
        ]
    ).as_dict()
    (tmp_path / "2026-02-01-clean.json").write_text(json.dumps({"source": "clean run", "score": score_clean}))
    (tmp_path / "2026-02-02-err.json").write_text(json.dumps({"source": "err run", "score": score_err}))

    page = lr_index.render(tmp_path)
    assert "| GOOD flagged | errors |" in page
    assert "|---|---|---|---|---|---|---|---|" in page
    assert "| 2026-01-01-legacy.json | legacy run | 1/2 | 1/1 | 2/2 | 0/2 | 0/2 | - |" in page
    assert modern_kept_row in page
    assert "| 2026-02-01-clean.json | clean run | 1/1 | - | 1/1 | - | - | 0 |" in page
    assert "| 2026-02-02-err.json | err run | 1/1 | - | 1/1 | - | - | 2 |" in page


def test_lr_runner_seed_flag_defaults_to_zero_and_threads_to_pipeline(tmp_path, monkeypatch):
    import lr_runner

    default_args = lr_runner._parser().parse_args(["--grug", str(tmp_path), "--pipeline"])
    assert default_args.seed == 0

    seeded_args = lr_runner._parser().parse_args(["--grug", str(tmp_path), "--pipeline", "--seed", "42"])
    assert seeded_args.seed == 42

    captured = {}

    def fake_replay_pipeline(grug, corpus, *, gateway_url, cache_dir, workers=2, seed=0):
        captured["seed"] = seed
        return [], types.SimpleNamespace(hits=0, misses=0, models=lr_pipeline.Counter())

    monkeypatch.setenv("LR_GATEWAY_URL", "https://gw.invalid")
    monkeypatch.setattr(lr_pipeline, "replay_pipeline", fake_replay_pipeline)
    lr_runner._replay_pipeline(seeded_args, [])
    assert captured["seed"] == 42


def test_drive_uses_fixture_pr_number_and_falls_back_to_one_based_index(grug, tmp_path):
    with lr_pipeline._prepared(grug, "https://gw.invalid"):
        from personas.code_reviewer import dispatch as cr

    orig_dispatch = cr.dispatch_code_review
    seen: dict[str, int] = {}

    def capture_dispatch(payload, *, blocking):
        pr = payload["pull_request"]
        diff = cr.fetch_pr_diff("t", "o", "r", pr["number"])
        assert "def new" in diff
        seen[lr_pipeline._CURRENT.run.fixture["id"]] = pr["number"]
        cr.plan_publish(types.SimpleNamespace(findings=[], degraded_reason=None))
        return {"result": "ok"}

    corpus = [
        _fixture("no-pr"),
        {**_fixture("explicit-pr"), "pr_number": 99},
        {**_fixture("none-pr"), "pr_number": None},
    ]
    cr.dispatch_code_review = capture_dispatch
    try:
        reviews, _ = lr_pipeline.replay_reviews(
            grug, corpus, gateway_url="https://gw.invalid", cache_dir=tmp_path / "c", workers=1
        )
    finally:
        cr.dispatch_code_review = orig_dispatch

    assert [r.error for r in reviews] == ["", "", ""]
    assert seen == {"no-pr": 1, "explicit-pr": 99, "none-pr": 3}


def test_duplicate_pr_numbers_are_isolated_under_concurrent_execution(grug, tmp_path):
    with lr_pipeline._prepared(grug, "https://gw.invalid"):
        from personas.code_reviewer import dispatch as cr

    orig_dispatch = cr.dispatch_code_review
    barrier = threading.Barrier(2, timeout=5.0)
    seen_numbers: dict[str, int] = {}
    lock = threading.Lock()

    def concurrent_dispatch(payload, *, blocking):
        pr = payload["pull_request"]
        barrier.wait()
        diff = cr.fetch_pr_diff("t", "o", "r", pr["number"])
        marker = "repo_a_only" if "repo_a_only" in diff else "repo_b_only"
        with lock:
            seen_numbers[lr_pipeline._CURRENT.run.fixture["id"]] = pr["number"]
        finding = types.SimpleNamespace(rule_name=marker, severity="high")
        cr.plan_publish(types.SimpleNamespace(findings=[finding], degraded_reason=None))
        return {"result": "ok"}

    fx_a = {
        **_fixture("repo-a-1"),
        "repo": "example/repo-a",
        "pr_number": 1,
        "diff": (
            "diff --git a/a.py b/a.py\nnew file mode 100644\n--- /dev/null\n+++ b/a.py\n"
            "@@ -0,0 +1,1 @@\n+def repo_a_only(): pass\n"
        ),
    }
    fx_b = {
        **_fixture("repo-b-1"),
        "repo": "example/repo-b",
        "pr_number": 1,
        "diff": (
            "diff --git a/b.py b/b.py\nnew file mode 100644\n--- /dev/null\n+++ b/b.py\n"
            "@@ -0,0 +1,1 @@\n+def repo_b_only(): pass\n"
        ),
    }

    cr.dispatch_code_review = concurrent_dispatch
    try:
        reviews, _ = lr_pipeline.replay_reviews(
            grug,
            [fx_a, fx_b],
            gateway_url="https://gw.invalid",
            cache_dir=tmp_path / "c",
            workers=2,
        )
    finally:
        cr.dispatch_code_review = orig_dispatch

    assert seen_numbers == {"repo-a-1": 1, "repo-b-1": 1}
    assert [(r.fixture_id, [f.rule_name for f in r.findings], r.error) for r in reviews] == [
        ("repo-a-1", ["repo_a_only"], ""),
        ("repo-b-1", ["repo_b_only"], ""),
    ]


def test_fetch_diff_prefers_current_run_and_falls_back_to_run_of(grug, tmp_path):
    run_a = lr_pipeline._Run(1, {**_fixture("a"), "diff": "diff-a"})
    run_b = lr_pipeline._Run(1, {**_fixture("b"), "diff": "diff-b"})

    with (
        lr_pipeline._prepared(grug, "https://gw.invalid"),
        lr_pipeline.ReplyCache(tmp_path / "replies.jsonl") as cache,
        lr_pipeline._patched("gw.invalid", {1: run_a}, cache),
    ):
        from personas.code_reviewer import dispatch as cr

        lr_pipeline._CURRENT.run = run_b
        try:
            assert cr.fetch_pr_diff("t", "o", "r", 1) == "diff-b"
        finally:
            del lr_pipeline._CURRENT.run

        assert cr.fetch_pr_diff("t", "o", "r", 1) == "diff-a"


def test_reply_cache_is_shared_from_tools_checkpoint():
    """Verify lr_pipeline uses the shared tools/checkpoint.py ReplyCache implementation."""
    import checkpoint

    assert lr_pipeline.ReplyCache is checkpoint.ReplyCache


def test_replay_pipeline_restores_environ_and_sys_path_on_normal_exit(grug, tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "orig-profile")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "orig-token")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "orig-key")
    monkeypatch.setenv("GRUG_DATABASE_URL", "postgres://example.invalid/db")
    monkeypatch.setenv("GRUG_CAVE_GATEWAY_URL", "https://orig.invalid")
    monkeypatch.delenv("GRUG_REVIEW_BACKEND_PRIORITY", raising=False)

    env_before = dict(os.environ)
    path_before = list(sys.path)
    shared = str(grug.resolve() / "services" / "_shared")

    verdicts, _ = lr_pipeline.replay_pipeline(
        grug, [_fixture("a")], gateway_url="https://gw.invalid", cache_dir=tmp_path / "c", workers=1
    )

    assert [v.error for v in verdicts] == [""]
    assert dict(os.environ) == env_before
    assert list(sys.path) == path_before
    assert shared not in sys.path


def test_replay_pipeline_restores_environ_and_sys_path_on_exception(grug, tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "orig-profile")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "orig-token")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "orig-key")
    monkeypatch.setenv("GRUG_DATABASE_URL", "postgres://example.invalid/db")
    monkeypatch.setenv("GRUG_CAVE_GATEWAY_URL", "https://orig.invalid")
    monkeypatch.delenv("GRUG_REVIEW_BACKEND_PRIORITY", raising=False)

    env_before = dict(os.environ)
    path_before = list(sys.path)
    shared = str(grug.resolve() / "services" / "_shared")
    seen_during: dict[str, object] = {}

    def exploding_corpus():
        seen_during["aws_key"] = os.environ.get("AWS_ACCESS_KEY_ID")
        seen_during["aws_profile"] = os.environ.get("AWS_PROFILE")
        seen_during["database_url"] = os.environ.get("GRUG_DATABASE_URL")
        seen_during["gateway_url"] = os.environ.get("GRUG_CAVE_GATEWAY_URL")
        seen_during["shared_on_path"] = shared in sys.path
        raise RuntimeError("corpus exploded")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="corpus exploded"):
        lr_pipeline.replay_pipeline(
            grug, exploding_corpus(), gateway_url="https://gw.invalid", cache_dir=tmp_path / "c", workers=1
        )

    assert seen_during == {
        "aws_key": "replay",
        "aws_profile": None,
        "database_url": None,
        "gateway_url": "https://gw.invalid",
        "shared_on_path": True,
    }
    assert dict(os.environ) == env_before
    assert list(sys.path) == path_before
    assert shared not in sys.path
