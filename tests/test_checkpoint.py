"""Offline unit tests for tools/checkpoint.py."""

from __future__ import annotations

import gc
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import checkpoint
import pytest


def test_run_checkpoint_records_with_fsync_and_resumes_completed_items(tmp_path, monkeypatch):
    """Verify RunCheckpoint writes durably via os.fsync and skips completed items on resume."""
    path = tmp_path / "run.checkpoint.jsonl"
    meta = {"model": "demo-model", "split": "v2"}
    fsync_fds: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsync_fds.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(checkpoint.os, "fsync", spy_fsync)

    with checkpoint.RunCheckpoint(path, metadata=meta) as ckpt:
        assert len(ckpt) == 0
        ckpt.record("row-0", {"score": 1.0})
        ckpt.record("row-1", {"score": 0.5})
        assert "row-0" in ckpt
        assert ckpt.get("row-1") == {"score": 0.5}

    # Header + 2 item writes = 3 fsync calls.
    assert len(fsync_fds) == 3

    with checkpoint.RunCheckpoint(path, metadata=meta) as resumed:
        assert len(resumed) == 2
        assert resumed.items() == {"row-0": {"score": 1.0}, "row-1": {"score": 0.5}}
        executed: list[str] = []
        for key in ("row-0", "row-1", "row-2"):
            if key in resumed:
                continue
            executed.append(key)
            resumed.record(key, {"score": 0.75})
        assert executed == ["row-2"]

    with checkpoint.RunCheckpoint(path, metadata=meta) as final:
        assert final.items() == {
            "row-0": {"score": 1.0},
            "row-1": {"score": 0.5},
            "row-2": {"score": 0.75},
        }


def test_run_checkpoint_rejects_metadata_mismatch(tmp_path):
    """Verify RunCheckpoint raises CheckpointError when run metadata differs."""
    path = tmp_path / "run.checkpoint.jsonl"
    with checkpoint.RunCheckpoint(path, metadata={"model": "m1", "split": "v2"}) as ckpt:
        ckpt.record("row-0", {"ok": True})

    with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'model'"):
        checkpoint.RunCheckpoint(path, metadata={"model": "m2", "split": "v2"})

    with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'extra'"):
        checkpoint.RunCheckpoint(path, metadata={"model": "m1", "split": "v2", "extra": 1})


def test_run_checkpoint_rejects_bool_vs_int_metadata_mismatch(tmp_path):
    """Verify RunCheckpoint rejects bool-vs-int metadata mismatches (True vs 1, False vs 0)."""
    for ckpt_val, run_val in ((True, 1), (False, 0), (1, True), (0, False)):
        path = tmp_path / f"bool_int_{type(ckpt_val).__name__}_{ckpt_val}.checkpoint.jsonl"
        with checkpoint.RunCheckpoint(path, metadata={"timeout": ckpt_val}) as ckpt:
            ckpt.record("row-0", {"ok": True})

        with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'timeout'"):
            checkpoint.RunCheckpoint(path, metadata={"timeout": run_val})

    nested_path = tmp_path / "nested_bool_int.checkpoint.jsonl"
    with checkpoint.RunCheckpoint(nested_path, metadata={"env": {"flag": True}, "flags": [False]}) as ckpt:
        ckpt.record("row-0", {"ok": True})

    with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'env'"):
        checkpoint.RunCheckpoint(nested_path, metadata={"env": {"flag": 1}, "flags": [False]})

    with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'flags'"):
        checkpoint.RunCheckpoint(nested_path, metadata={"env": {"flag": True}, "flags": [0]})


def test_run_checkpoint_recovers_truncated_trailing_line_and_appends_cleanly(tmp_path):
    """Verify a crash-truncated final line is recovered and truncated before further appends."""
    path = tmp_path / "run.checkpoint.jsonl"
    meta = {"model": "m1"}
    with checkpoint.RunCheckpoint(path, metadata=meta) as ckpt:
        ckpt.record("row-0", {"ok": True})

    with path.open("ab") as fh:
        fh.write(b'{"type":"item","key":"row-1","value":{"ok":')

    with checkpoint.RunCheckpoint(path, metadata=meta) as resumed:
        assert resumed.items() == {"row-0": {"ok": True}}
        resumed.record("row-1", {"ok": False})

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert [json.loads(line)["type"] for line in lines] == ["meta", "item", "item"]
    assert json.loads(lines[2])["value"] == {"ok": False}


def test_run_checkpoint_rejects_mid_file_corruption_and_invalid_keys(tmp_path):
    """Verify mid-file JSON corruption and invalid record keys raise errors."""
    path = tmp_path / "corrupt.checkpoint.jsonl"
    path.write_text(
        '{"type":"meta","version":1,"metadata":{"m":"a"}}\n'
        "{not valid json\n"
        '{"type":"item","key":"row-1","value":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(checkpoint.CheckpointError, match="line 2 is not valid JSON"):
        checkpoint.RunCheckpoint(path, metadata={"m": "a"})

    with checkpoint.RunCheckpoint(tmp_path / "valid.jsonl", metadata={"m": "a"}) as ckpt:
        with pytest.raises(ValueError, match="non-empty string"):
            ckpt.record("", {"ok": True})


def test_run_checkpoint_concurrent_appends_are_thread_safe(tmp_path):
    """Verify concurrent threads recording into RunCheckpoint produce intact JSONL."""
    path = tmp_path / "concurrent.checkpoint.jsonl"
    meta = {"run": "parallel"}
    threads = 6
    per_thread = 20
    barrier = threading.Barrier(threads, timeout=5)

    with checkpoint.RunCheckpoint(path, metadata=meta, fsync=False) as ckpt:

        def worker(tid: int) -> None:
            barrier.wait()
            for idx in range(per_thread):
                ckpt.record(f"t{tid}-{idx}", {"tid": tid, "idx": idx})

        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = [pool.submit(worker, tid) for tid in range(threads)]
            for future in futures:
                future.result()

    with checkpoint.RunCheckpoint(path, metadata=meta) as reloaded:
        assert len(reloaded) == threads * per_thread
        assert reloaded.get("t0-0") == {"tid": 0, "idx": 0}
        assert reloaded.get(f"t{threads - 1}-{per_thread - 1}") == {
            "tid": threads - 1,
            "idx": per_thread - 1,
        }


def test_run_checkpoint_finalizer_closes_handle_on_gc(tmp_path):
    """Verify RunCheckpoint closes its file handle via finalizer if not used as a context manager."""
    path = tmp_path / "gc.checkpoint.jsonl"
    ckpt = checkpoint.RunCheckpoint(path, metadata={"m": "a"})
    ckpt.record("row-0", 1)
    handle = ckpt._file
    assert handle is not None and not handle.closed
    del ckpt
    gc.collect()
    assert handle.closed


def test_reply_cache_persists_with_fsync_and_replays_by_content_digest(tmp_path, monkeypatch):
    """Verify ReplyCache computes content-addressed digests, fsyncs writes, and replays across reload."""
    path = tmp_path / "replies.jsonl"
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(checkpoint.os, "fsync", spy_fsync)

    messages = [{"role": "user", "content": "hello"}]
    d1 = checkpoint.ReplyCache.digest("cave:/v1", messages, {"model": "m1", "temperature": 0})
    d2 = checkpoint.ReplyCache.digest("cave:/v1", messages, {"model": "m1", "temperature": 0.2})
    assert d1 != d2

    with checkpoint.ReplyCache(path) as cache:
        key0, hit0 = cache.reserve(d1, scope="fx-1")
        assert hit0 is None
        cache.put(key0, {"body": {"ok": True}, "model": "m1"})
        assert (cache.hits, cache.misses) == (0, 1)

    assert len(fsync_calls) == 1

    with checkpoint.ReplyCache(path) as reloaded:
        key_again, hit = reloaded.reserve(d1, scope="fx-1")
        assert key_again == key0
        assert hit is not None and hit["body"] == {"ok": True}
        assert (reloaded.hits, reloaded.misses) == (1, 0)
        assert reloaded.models == {"m1": 1}


def test_reply_cache_recovers_truncated_trailing_line_and_rejects_mid_file_corruption(tmp_path):
    """Verify ReplyCache recovers truncated trailing lines and rejects mid-file corruption."""
    path = tmp_path / "replies.jsonl"
    digest = checkpoint.ReplyCache.digest("cave:/v1", [{"role": "user", "content": "x"}])
    with checkpoint.ReplyCache(path) as cache:
        k0 = cache.next_key(digest, scope="s1")
        cache.put(k0, {"body": {"n": 1}, "model": "m1"})

    with path.open("ab") as fh:
        fh.write(b'{"key":"s1:truncated')

    with checkpoint.ReplyCache(path) as recovered:
        assert recovered.get(k0)["body"] == {"n": 1}
        k1 = recovered.next_key(digest, scope="s2")
        recovered.put(k1, {"body": {"n": 2}, "model": "m1"})

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["body"]["n"] for line in lines] == [1, 2]

    bad_path = tmp_path / "bad_replies.jsonl"
    bad_path.write_text('{"key":"k1","body":{"n":1}}\n{bad\n{"key":"k2","body":{"n":2}}\n', encoding="utf-8")
    with pytest.raises(checkpoint.CheckpointError, match="line 2 is not valid JSON"):
        checkpoint.ReplyCache(bad_path)
