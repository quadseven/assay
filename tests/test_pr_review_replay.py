"""The pr_review replay: stand-in pull requests, findings-file shape and error
handling, over fakes. No network, no model, no grug checkout."""

from __future__ import annotations

import hashlib
import json
import queue
import textwrap
import threading
import time
import types

import gh_client
import prr_corpus as corpus
import prr_replay as replay
import prr_runner as runner
import pytest
import replay_digests

DIFF = (
    "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n"
    "@@ -0,0 +1,2 @@\n+def new():\n+    return 1\n"
    "diff --git a/old.py b/old.py\n--- a/old.py\n+++ b/old.py\n"
    "@@ -10,3 +10,4 @@ def f():\n a\n+b\n c\n d\n"
    "diff --git a/was.py b/now.py\nsimilarity index 90%\nrename from was.py\nrename to now.py\n"
    "--- a/was.py\n+++ b/now.py\n@@ -1,2 +1,2 @@\n-x\n+y\n z\n"
    "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n--- a/gone.py\n+++ /dev/null\n"
    "@@ -1,1 +0,0 @@\n-bye\n"
)

# Precomputed SHA-256 digests for DIFF and canonicalized {"body":"B","title":"T7"}.
DIFF_SHA256 = "d933a0fc9e9fee5646ccbc556fb91918edff020d9ed062f2927547105b4a391f"
T7_B_TEXT_SHA256 = "1a74c2980d7a9ea8711b8f833b8670bfe4fa0795f3623ffce3e6a2bd1b28293d"


def _case(cid="c1", kind="bug", line=1):
    defects = (
        [
            {
                "id": "d1",
                "scope": "lines",
                "description": "x",
                "evidence": "https://github.com/quadseven/x/pull/1",
                "locations": [{"path": "new.py", "start": line, "end": line}],
            }
        ]
        if kind == "bug"
        else []
    )
    return {
        "id": cid,
        "repo": "quadseven/x",
        "pr": 7,
        "kind": kind,
        "base_sha": "b" * 40,
        "head_sha": "h" * 40,
        "merged_at": "2026-09-01T00:00:00Z",
        "defects": defects,
    }


def _finding(path="new.py", line=1, severity="high", rule="r", message="boom"):
    return types.SimpleNamespace(file=path, line=line, severity=severity, rule_name=rule, message=message)


def _review(**kw):
    return types.SimpleNamespace(**{"error": "", "findings": (), "seconds": 3, **kw})


def _fetchers(calls=None):
    def diff(repo, base, head):
        if calls is not None:
            calls.append((repo, base, head))
        return DIFF

    return diff, lambda repo, number: {"title": f"T{number}", "body": "B"}


def test_files_come_from_the_diff_headers():
    files = {f["path"]: f for f in replay.files_of(DIFF)}
    assert files["new.py"]["status"] == "added" and files["new.py"]["base_lines"] is None
    assert files["old.py"]["status"] == "modified" and files["old.py"]["base_lines"] == 12
    assert files["now.py"]["status"] == "renamed" and files["now.py"]["previous_path"] == "was.py"
    assert files["gone.py"]["status"] == "removed"


def test_the_fixture_carries_the_fetched_diff_and_the_pull_request_text():
    fx = replay.fixture_of(_case(), DIFF, {"title": "T", "body": "B"})
    assert (fx["id"], fx["repo"], fx["title"], fx["body"], fx["diff"]) == (
        "c1",
        "quadseven/x",
        "T",
        "B",
        DIFF,
    )
    assert fx["linked"] == []


def test_the_diff_is_fetched_by_base_and_head_sha_at_run_time():
    calls: list = []
    diff, text = _fetchers(calls)
    replay.replay([_case()], lambda fx: [_review()], diff, text, allow_unverified=True)
    assert calls == [("quadseven/x", "b" * 40, "h" * 40)]


def test_a_review_becomes_findings_rows_and_wall_time():
    diff, text = _fetchers()
    seen: list = []

    def review(fixtures):
        seen.extend(fixtures)
        return [_review(findings=(_finding(severity=types.SimpleNamespace(value="medium")),), seconds=41)]

    rows = replay.replay([_case()], review, diff, text, allow_unverified=True)
    assert rows["c1"] == {
        "status": "scored",
        "findings": [{"path": "new.py", "line": 1, "severity": "medium", "text": "boom", "rule": "r"}],
        "verdict_seconds": 41,
    }
    assert [f["title"] for f in seen] == ["T7"]


def test_a_degraded_or_failed_review_is_an_error_never_an_empty_scored_case():
    diff, text = _fetchers()
    rows = replay.replay(
        [_case("a"), _case("b")],
        lambda fx: [_review(error="degraded: partial_review"), _review(error="nothing published: {}")],
        diff,
        text,
        allow_unverified=True,
    )
    assert [r["status"] for r in rows.values()] == ["error", "error"]
    assert rows["a"]["error"] == "degraded: partial_review"
    assert all(r["findings"] == [] for r in rows.values())


def test_an_unreadable_diff_is_an_error_and_never_reaches_the_reviewer():
    def diff(repo, base, head):
        raise corpus.GitHubError("gh api failed")

    reviewed: list = []
    rows = replay.replay(
        [_case()], lambda fx: reviewed.extend(fx) or [], diff, lambda *_: {}, allow_unverified=True
    )
    assert reviewed == []
    assert rows["c1"]["status"] == "error" and "unreadable" in rows["c1"]["error"]


def test_an_empty_diff_is_an_error():
    rows = replay.replay(
        [_case()],
        lambda fx: [],
        lambda *_: "  \n",
        lambda *_: {"title": "", "body": ""},
        allow_unverified=True,
    )
    assert rows["c1"]["status"] == "error"


def test_rows_keep_corpus_order_when_some_cases_fail_to_fetch():
    def diff(repo, base, head):
        if head == "x" * 40:
            raise corpus.GitHubError("nope")
        return DIFF

    cases = [_case("a"), {**_case("b"), "head_sha": "x" * 40}, _case("c")]
    rows = replay.replay(
        cases,
        lambda fx: [_review(), _review()],
        diff,
        lambda *_: {"title": "", "body": ""},
        allow_unverified=True,
    )
    assert list(rows) == ["a", "b", "c"]
    assert [r["status"] for r in rows.values()] == ["scored", "error", "scored"]


def test_the_live_replay_is_off_unless_asked(tmp_path, capsys):
    out = tmp_path / "replay.json"
    assert replay.main(["--grug", str(tmp_path), "--out", str(out)]) == 2
    assert not out.exists()
    assert "--live" in capsys.readouterr().err


def test_replay_output_feeds_the_runner_unchanged_and_errors_leave_the_denominators(tmp_path, monkeypatch):
    cases = [_case("hit", line=1), _case("miss", line=1), _case("ctl", kind="clean"), _case("bad", line=1)]
    diff, text = _fetchers()
    reviews = [
        _review(findings=(_finding(line=1),), seconds=9),
        _review(findings=(), seconds=5),
        _review(findings=(), seconds=4),
        _review(error="degraded: partial_review"),
    ]
    rows = replay.replay(cases, lambda fx: reviews, diff, text, allow_unverified=True)
    findings = tmp_path / "replay.json"
    findings.write_text(json.dumps({"cases": rows}), encoding="utf-8")
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: cases)
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")
    out = tmp_path / "run.json"
    code = runner.main(["--findings", str(findings), "--grug-sha", "abc1234", "--out", str(out)])
    assert code == 1
    stored = json.loads(out.read_text(encoding="utf-8"))
    summary = stored["summary"]["public"]["all"]
    assert (summary["bug_cases"], summary["caught"], summary["clean_cases"]) == (2, 1, 1)
    assert summary["not_scored"] == {"error": 1}
    by_id = {c["id"]: c for c in stored["cases"]}
    assert by_id["bad"]["status"] == "error" and by_id["bad"]["error"] == "degraded: partial_review"
    assert by_id["hit"]["verdict_seconds"] == 9


@pytest.mark.parametrize("status", ["error"])
def test_the_runner_exits_1_on_a_replayed_error_case(tmp_path, monkeypatch, status):
    case = _case("only")
    findings = tmp_path / "f.json"
    findings.write_text(json.dumps({"cases": {"only": {"status": status, "error": "x", "findings": []}}}))
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: [case])
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")
    assert (
        runner.main(["--findings", str(findings), "--grug-sha", "a", "--out", str(tmp_path / "o.json")]) == 1
    )


def test_prr_replay_seed_flag_defaults_to_zero_and_threads_to_pipeline(tmp_path, monkeypatch):
    import lr_pipeline

    default_args = replay._parser().parse_args(["--grug", str(tmp_path), "--out", str(tmp_path / "out.json")])
    assert default_args.seed == 0

    seeded_args = replay._parser().parse_args(
        ["--grug", str(tmp_path), "--out", str(tmp_path / "out.json"), "--seed", "17"]
    )
    assert seeded_args.seed == 17

    captured = {}

    def fake_replay_reviews(grug, fixtures, *, gateway_url, cache_dir, workers=2, seed=0):
        captured["seed"] = seed
        return [], types.SimpleNamespace(hits=0, misses=0)

    monkeypatch.setenv("LR_GATEWAY_URL", "https://gw.invalid")
    monkeypatch.setattr(lr_pipeline, "replay_reviews", fake_replay_reviews)
    review_fn = replay._pipeline_review(seeded_args)
    assert review_fn([]) == []
    assert captured["seed"] == 17


def test_runner_fails_closed_on_missing_replay_cases_unless_allow_partial(tmp_path, monkeypatch):
    cases = [_case("present", line=1), _case("missing", line=1)]
    findings = tmp_path / "partial.json"
    findings.write_text(
        json.dumps({"cases": {"present": {"status": "scored", "findings": [], "verdict_seconds": 5}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: cases)
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")

    out_fail = tmp_path / "fail.json"
    code_fail = runner.main(["--findings", str(findings), "--grug-sha", "abc1234", "--out", str(out_fail)])
    assert code_fail == 1
    stored_fail = json.loads(out_fail.read_text(encoding="utf-8"))
    assert stored_fail["summary"]["public"]["all"]["not_scored"] == {"not-replayed": 1}

    out_ok = tmp_path / "ok.json"
    code_ok = runner.main(
        ["--findings", str(findings), "--grug-sha", "abc1234", "--out", str(out_ok), "--allow-partial"]
    )
    assert code_ok == 0
    stored_ok = json.loads(out_ok.read_text(encoding="utf-8"))
    assert stored_ok["summary"]["public"]["all"]["not_scored"] == {"not-replayed": 1}
    assert stored_ok["summary"]["public"]["all"]["bug_cases"] == 1


def test_runner_allow_partial_still_exits_1_when_other_case_errors(tmp_path, monkeypatch):
    cases = [_case("err_case", line=1), _case("missing", line=1)]
    findings = tmp_path / "partial_err.json"
    findings.write_text(
        json.dumps(
            {"cases": {"err_case": {"status": "error", "error": "degraded: timeout", "findings": []}}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: cases)
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")
    out = tmp_path / "out.json"
    code = runner.main(
        ["--findings", str(findings), "--grug-sha", "abc1234", "--out", str(out), "--allow-partial"]
    )
    assert code == 1


def test_replay_detects_diff_and_pr_text_digest_drift():
    diff, text = _fetchers()
    pinned_diff = hashlib.sha256(DIFF.encode("utf-8")).hexdigest()
    pinned_text = hashlib.sha256(b'{"body":"B","title":"T7"}').hexdigest()

    ok_case = {
        **_case("ok"),
        "replay_digests": {"diff_sha256": pinned_diff, "pr_text_sha256": pinned_text},
    }
    diff_drift = {
        **_case("diff-drift"),
        "replay_digests": {"diff_sha256": "0" * 64, "pr_text_sha256": pinned_text},
    }
    text_drift = {
        **_case("text-drift"),
        "replay_digests": {"diff_sha256": pinned_diff, "pr_text_sha256": "f" * 64},
    }
    sidecar_drift = _case("sidecar-drift")

    reviewed_ids: list[str] = []

    def review(fixtures):
        reviewed_ids.extend(fx["id"] for fx in fixtures)
        return [_review() for _ in fixtures]

    rows = replay.replay(
        [ok_case, diff_drift, text_drift, sidecar_drift],
        review,
        diff,
        lambda repo, number: {"title": " T7\r\n", "body": "B \r\n"},
        digests={"sidecar-drift": {"diff_sha256": pinned_diff, "pr_text_sha256": "1" * 64}},
    )
    assert reviewed_ids == ["ok"]
    assert rows["ok"]["status"] == "scored"
    assert rows["diff-drift"]["status"] == "error"
    assert "input drift" in rows["diff-drift"]["error"] and "diff_sha256" in rows["diff-drift"]["error"]
    assert rows["text-drift"]["status"] == "error"
    assert "input drift" in rows["text-drift"]["error"] and "pr_text_sha256" in rows["text-drift"]["error"]
    assert rows["sidecar-drift"]["status"] == "error"
    assert "input drift" in rows["sidecar-drift"]["error"]
    assert all(rows[k]["findings"] == [] for k in ("diff-drift", "text-drift", "sidecar-drift"))


def test_replay_fails_closed_when_expected_digests_are_missing_or_incomplete():
    diff, text = _fetchers()

    missing = _case("missing")
    incomplete = {**_case("incomplete"), "replay_digests": {"diff_sha256": DIFF_SHA256}}
    ok = {**_case("ok"), "replay_digests": {"diff_sha256": DIFF_SHA256, "pr_text_sha256": T7_B_TEXT_SHA256}}
    reviewed_ids: list[str] = []

    def review(fixtures):
        reviewed_ids.extend(fx["id"] for fx in fixtures)
        return [_review() for _ in fixtures]

    rows = replay.replay([missing, incomplete, ok], review, diff, text)
    assert reviewed_ids == ["ok"]
    assert rows["ok"]["status"] == "scored"
    assert rows["missing"]["status"] == "error"
    assert "missing replay digest" in rows["missing"]["error"]
    assert rows["incomplete"]["status"] == "error"
    assert "missing replay digest" in rows["incomplete"]["error"]
    assert rows["missing"]["findings"] == [] and rows["incomplete"]["findings"] == []


def test_replay_allow_unverified_opt_in_and_cli_flag(tmp_path):
    default_args = replay._parser().parse_args(["--grug", str(tmp_path), "--out", str(tmp_path / "out.json")])
    assert default_args.allow_unverified is False

    unverified_args = replay._parser().parse_args(
        ["--grug", str(tmp_path), "--out", str(tmp_path / "out.json"), "--allow-unverified"]
    )
    assert unverified_args.allow_unverified is True

    diff, text = _fetchers()
    rows = replay.replay([_case("unpinned")], lambda fx: [_review()], diff, text, allow_unverified=True)
    assert rows["unpinned"]["status"] == "scored"


def test_replay_main_loads_committed_sidecar_by_default(tmp_path, monkeypatch):
    (tmp_path / "services" / "_shared" / "personas" / "code_reviewer").mkdir(parents=True)
    sidecar = tmp_path / "replay_digests.json"
    sidecar.write_text(
        json.dumps(
            {
                "version": 1,
                "digests": {"c1": {"diff_sha256": DIFF_SHA256, "pr_text_sha256": T7_B_TEXT_SHA256}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LR_GATEWAY_URL", "http://127.0.0.1:9999")
    monkeypatch.setattr(corpus, "REPLAY_DIGESTS", sidecar)
    monkeypatch.setattr(corpus, "verify", lambda: None)
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: [_case("c1")])
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")
    monkeypatch.setattr(replay, "grug_sha", lambda _path: "deadbeef")
    monkeypatch.setattr(
        replay, "_pipeline_review", lambda args: lambda fixtures: [_review() for _ in fixtures]
    )

    seen: dict = {}
    orig_replay = replay.replay

    def spy_replay(*args, **kwargs):
        seen.update(kwargs)
        kwargs["fetch_diff"] = _fetchers()[0]
        kwargs["fetch_text"] = _fetchers()[1]
        return orig_replay(*args, **kwargs)

    monkeypatch.setattr(replay, "replay", spy_replay)
    out = tmp_path / "out.json"
    rc = replay.main(["--grug", str(tmp_path), "--out", str(out), "--live"])
    assert rc == 0
    assert seen["allow_unverified"] is False
    assert seen["digests"] == {"c1": {"diff_sha256": DIFF_SHA256, "pr_text_sha256": T7_B_TEXT_SHA256}}
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["cases"]["c1"]["status"] == "scored"


def test_replay_main_fails_closed_on_sidecar_diff_digest_mismatch(tmp_path, monkeypatch):
    (tmp_path / "services" / "_shared" / "personas" / "code_reviewer").mkdir(parents=True)
    sidecar = tmp_path / "replay_digests.json"
    sidecar.write_text(
        json.dumps(
            {"version": 1, "digests": {"c1": {"diff_sha256": "0" * 64, "pr_text_sha256": T7_B_TEXT_SHA256}}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LR_GATEWAY_URL", "http://127.0.0.1:9999")
    monkeypatch.setattr(corpus, "REPLAY_DIGESTS", sidecar)
    monkeypatch.setattr(corpus, "verify", lambda: None)
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: [_case("c1")])
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")
    monkeypatch.setattr(replay, "grug_sha", lambda _path: "deadbeef")

    reviewed: list[str] = []
    monkeypatch.setattr(
        replay,
        "_pipeline_review",
        lambda args: lambda fixtures: reviewed.extend(fx["id"] for fx in fixtures) or [],
    )
    orig_replay = replay.replay

    def spy_replay(*args, **kwargs):
        kwargs["fetch_diff"] = _fetchers()[0]
        kwargs["fetch_text"] = _fetchers()[1]
        return orig_replay(*args, **kwargs)

    monkeypatch.setattr(replay, "replay", spy_replay)
    out = tmp_path / "out.json"
    rc = replay.main(["--grug", str(tmp_path), "--out", str(out), "--live"])
    assert rc == 0
    assert reviewed == []
    written = json.loads(out.read_text(encoding="utf-8"))
    row = written["cases"]["c1"]
    assert row["status"] == "error"
    assert "input drift" in row["error"] and "diff_sha256" in row["error"]
    assert row["findings"] == []


def test_verify_case_digests_handles_none_text_without_attribute_error():
    case = _case("c1")
    digests = {"c1": {"diff_sha256": DIFF_SHA256, "pr_text_sha256": T7_B_TEXT_SHA256}}
    err = replay_digests.verify_case_digests(case, DIFF, text=None, digests=digests, require_pr_text=True)
    assert err is not None
    assert "input drift" in err and "pr_text_sha256" in err


class _ConcurrencyTracker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.events: list[tuple[str, str]] = []

    def enter(self, kind: str, key: str) -> None:
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.events.append((kind, key))

    def exit(self) -> None:
        with self.lock:
            self.active -= 1


def test_fetch_diff_and_text_overlap_and_respect_gh_workers_semaphore():
    barrier = threading.Barrier(2, timeout=2.0)

    def overlapping_diff(repo, base, head):
        barrier.wait()
        return DIFF

    def overlapping_text(repo, number):
        barrier.wait()
        return {"title": f"T{number}", "body": "B"}

    rows = replay.replay(
        [_case("solo")],
        lambda fx: [_review()],
        overlapping_diff,
        overlapping_text,
        gh_workers=2,
        allow_unverified=True,
    )
    assert rows["solo"]["status"] == "scored"

    tracker = _ConcurrencyTracker()

    def bounded_diff(repo, base, head):
        tracker.enter("diff", head)
        try:
            time.sleep(0.02)
            return DIFF
        finally:
            tracker.exit()

    def bounded_text(repo, number):
        tracker.enter("text", str(number))
        try:
            time.sleep(0.02)
            return {"title": f"T{number}", "body": "B"}
        finally:
            tracker.exit()

    cases = [{**_case(f"c{i}"), "pr": i, "head_sha": f"{i}" * 40} for i in range(4)]
    bounded_rows = replay.replay(
        cases,
        lambda fx: [_review() for _ in fx],
        bounded_diff,
        bounded_text,
        gh_workers=3,
        allow_unverified=True,
    )
    assert list(bounded_rows) == ["c0", "c1", "c2", "c3"]
    assert 1 < tracker.peak <= 3


def test_fetch_diff_and_text_stay_sequential_at_gh_workers_one():
    tracker = _ConcurrencyTracker()
    cases = [
        {**_case("c0"), "pr": 1, "head_sha": "1" * 40},
        {**_case("c1"), "pr": 2, "head_sha": "2" * 40},
        {**_case("c2"), "pr": 3, "head_sha": "3" * 40},
    ]

    def seq_diff(repo, base, head):
        tracker.enter("diff", head[:1])
        try:
            if head.startswith("2"):
                raise corpus.GitHubError("diff unavailable")
            return DIFF
        finally:
            tracker.exit()

    def seq_text(repo, number):
        tracker.enter("text", str(number))
        try:
            return {"title": f"T{number}", "body": "B"}
        finally:
            tracker.exit()

    rows = replay.replay(
        cases, lambda fx: [_review() for _ in fx], seq_diff, seq_text, gh_workers=1, allow_unverified=True
    )
    assert tracker.peak == 1
    assert tracker.events == [("diff", "1"), ("text", "1"), ("diff", "2"), ("diff", "3"), ("text", "3")]
    assert [rows[cid]["status"] for cid in ("c0", "c1", "c2")] == ["scored", "error", "scored"]


def test_fetch_errors_propagate_cleanly_in_concurrent_mode():
    cases = [
        {**_case("ok"), "pr": 1, "head_sha": "1" * 40},
        {**_case("text-err"), "pr": 2, "head_sha": "2" * 40},
    ]

    def text_with_gh_error(repo, number):
        if number == 2:
            raise corpus.GitHubError("pull not found")
        return {"title": "T1", "body": "B"}

    rows = replay.replay(
        cases,
        lambda fx: [_review() for _ in fx],
        lambda *_: DIFF,
        text_with_gh_error,
        gh_workers=2,
        allow_unverified=True,
    )
    assert rows["ok"]["status"] == "scored"
    assert rows["text-err"]["status"] == "error"
    assert "pull not found" in rows["text-err"]["error"]

    def crashing_text(repo, number):
        raise RuntimeError("unexpected fetch crash")

    with pytest.raises(RuntimeError, match="unexpected fetch crash"):
        replay.replay(
            [_case("boom")],
            lambda fx: [_review()],
            lambda *_: DIFF,
            crashing_text,
            gh_workers=2,
            allow_unverified=True,
        )


def test_streaming_replay_starts_review_before_all_fetches_finish_and_preserves_order():
    first_review_started = threading.Event()
    cases = [
        {**_case("c0"), "pr": 10, "head_sha": "0" * 40},
        {**_case("c1"), "pr": 11, "head_sha": "1" * 40},
        {**_case("c2"), "pr": 12, "head_sha": "2" * 40},
    ]

    def fetch_diff(repo, base, head):
        if head.startswith("0"):
            assert first_review_started.wait(timeout=2.0), "review did not start before c0 fetch completed"
        if head.startswith("2"):
            raise corpus.GitHubError("gone")
        return DIFF

    reviewed_order: list[str] = []

    def streaming_review(fixtures):
        out = []
        for fx in fixtures:
            reviewed_order.append(fx["id"])
            first_review_started.set()
            out.append(_review(seconds=len(out) + 1))
        return out

    rows = replay.replay(
        cases,
        streaming_review,
        fetch_diff,
        lambda repo, number: {"title": f"T{number}", "body": "B"},
        gh_workers=2,
        stream=True,
        allow_unverified=True,
    )
    assert first_review_started.is_set()
    assert reviewed_order == ["c1", "c0"]
    assert list(rows) == ["c0", "c1", "c2"]
    assert [rows[cid]["status"] for cid in ("c0", "c1", "c2")] == ["scored", "scored", "error"]


def test_streaming_replay_handles_all_failed_and_unexpected_errors():
    called = False

    def never_called(fixtures):
        nonlocal called
        called = True
        return list(fixtures)

    rows = replay.replay(
        [_case("a"), _case("b")],
        never_called,
        lambda *_: (_ for _ in ()).throw(corpus.GitHubError("nope")),
        lambda *_: {"title": "", "body": ""},
        gh_workers=2,
        stream=True,
        allow_unverified=True,
    )
    assert not called
    assert [rows["a"]["status"], rows["b"]["status"]] == ["error", "error"]

    def failing_review(fixtures):
        next(iter(fixtures))
        raise ValueError("review exploded")

    with pytest.raises(ValueError, match="review exploded"):
        replay.replay(
            [_case("a"), _case("b")],
            failing_review,
            lambda *_: DIFF,
            lambda *_: {"title": "T", "body": "B"},
            gh_workers=2,
            stream=True,
            allow_unverified=True,
        )

    def crashing_second_diff(repo, base, head):
        if head.startswith("2"):
            time.sleep(0.02)
            raise RuntimeError("mid-stream fetch crash")
        return DIFF

    cases = [{**_case("a"), "head_sha": "1" * 40}, {**_case("b"), "head_sha": "2" * 40}]
    with pytest.raises(RuntimeError, match="mid-stream fetch crash"):
        replay.replay(
            cases,
            lambda fixtures: [_review() for _ in fixtures],
            crashing_second_diff,
            lambda *_: {"title": "T", "body": "B"},
            gh_workers=2,
            stream=True,
            allow_unverified=True,
        )


def _write_streaming_grug_stub(root, on_review_started_flag: str):
    (root / "k8s").mkdir(parents=True)
    (root / "k8s" / "consumer-deployment.yaml").write_text(
        "env:\n  - {name: GRUG_CAVE_GATEWAY_URL, value: http://gw.invalid}\n",
        encoding="utf-8",
    )
    stubs = {
        "llm_client.py": (
            "def _call_backend(config, messages, cancel_event=None): raise AssertionError('unused')\n"
            "def _load_poolside_key(): return ''\n"
            "def _load_openrouter_key(): return ''\n"
            "def _load_opencode_go_key(): return ''\n"
        ),
        "github_app_auth/__init__.py": "def get_install_token(i): return 't'\n",
        "adapters/__init__.py": "",
        "adapters/install_store.py": (
            "def get_elder_last_reviewed(**k): return None\ndef put_elder_last_reviewed(**k): return None\n"
        ),
        "personas/__init__.py": "",
        "personas/review_publish.py": (
            "from concurrent.futures import ThreadPoolExecutor\n"
            "def is_real_degradation(reason): return bool(reason)\n"
            "def with_install_token_retry(i, fn): return fn('t')\n"
        ),
        "personas/code_reviewer/__init__.py": "",
        "personas/code_reviewer/dispatch.py": textwrap.dedent(
            f"""
            from concurrent.futures import ThreadPoolExecutor
            import threading, types
            REVIEW_STARTED = threading.Event()
            SEEN_TITLES = []
            def with_install_token_retry(i, fn): return fn("t")
            def fetch_pr_diff(*a, **k): return ""
            def fetch_file_contents(*a, **k): return {{}}
            def build_issue_details_fetcher(**k): return lambda n: {{}}
            def post_check_run(*a, **k): return {{"id": 1}}
            def post_review(*a, **k): return {{"id": 2}}
            def plan_publish(evaluation, **k): return evaluation
            def dispatch_code_review(payload, *, blocking):
                pr = payload["pull_request"]
                diff = with_install_token_retry(1, lambda t: fetch_pr_diff(t, "o", "r", pr["number"]))
                SEEN_TITLES.append(pr["title"])
                if pr["title"] == "{on_review_started_flag}":
                    REVIEW_STARTED.set()
                finding = types.SimpleNamespace(
                    file="new.py", line=1, severity="high", rule_name="r1", message=f"len={{len(diff)}}"
                )
                plan_publish(types.SimpleNamespace(findings=[finding], degraded_reason=None))
                return {{"result": "ok"}}
            """
        ),
    }
    for rel, src in stubs.items():
        path = root / "services" / "_shared" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")


def test_streaming_replay_end_to_end_with_lr_pipeline(tmp_path, monkeypatch):
    import os
    import sys

    grug_root = tmp_path / "grug"
    _write_streaming_grug_stub(grug_root, on_review_started_flag="T11")
    saved_env, saved_path, saved_mods = dict(os.environ), list(sys.path), set(sys.modules)
    try:
        monkeypatch.setenv("LR_GATEWAY_URL", "https://gw.invalid")
        args = replay._parser().parse_args(
            [
                "--grug",
                str(grug_root),
                "--out",
                str(tmp_path / "out.json"),
                "--cache",
                str(tmp_path / "cache"),
                "--workers",
                "2",
                "--gh-workers",
                "2",
            ]
        )
        review_fn = replay._pipeline_review(args)
        sys.path.insert(0, str(grug_root / "services" / "_shared"))
        from personas.code_reviewer import dispatch as stub_dispatch

        cases = [
            {**_case("c0"), "pr": 10, "head_sha": "0" * 40},
            {**_case("c1"), "pr": 11, "head_sha": "1" * 40},
        ]

        def fetch_diff(repo, base, head):
            if head.startswith("0"):
                assert stub_dispatch.REVIEW_STARTED.wait(timeout=2.0), (
                    "lr_pipeline did not start reviewing c1 before c0 fetch completed"
                )
            return DIFF

        rows = replay.replay(
            cases,
            review_fn,
            fetch_diff,
            lambda repo, number: {"title": f"T{number}", "body": "B"},
            gh_workers=2,
            allow_unverified=True,
        )
        assert stub_dispatch.REVIEW_STARTED.is_set()
        assert list(rows) == ["c0", "c1"]
        assert [rows["c0"]["status"], rows["c1"]["status"]] == ["scored", "scored"]
        assert rows["c0"]["findings"][0]["rule"] == "r1"
        assert rows["c1"]["findings"][0]["rule"] == "r1"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        sys.path[:] = saved_path
        for name in set(sys.modules) - saved_mods:
            del sys.modules[name]


def test_start_fetch_stream_handles_empty_cases_and_high_concurrency_without_race():
    empty_inbox: queue.Queue = queue.Queue()
    empty_pool = replay._start_fetch_stream(
        [],
        lambda case: (case["id"], None, None),
        gh_workers=4,
        inbox=empty_inbox,
        stop_event=threading.Event(),
    )
    try:
        kind, payload = empty_inbox.get(timeout=2.0)
        assert kind is replay._FETCH_DONE and payload is None
    finally:
        empty_pool.shutdown(wait=True, cancel_futures=True)
    assert empty_inbox.empty()

    total_cases = 64
    cases = [_case(f"c{i}") for i in range(total_cases)]
    inbox: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    def fetch_one(case: dict) -> tuple[str, dict | None, dict | None]:
        idx = int(case["id"][1:])
        if idx % 3 == 0:
            time.sleep(0.001)
        return case["id"], {"id": case["id"]}, None

    pool = replay._start_fetch_stream(cases, fetch_one, gh_workers=8, inbox=inbox, stop_event=stop_event)
    seen_ids: list[str] = []
    done_count = 0
    try:
        while True:
            kind, payload = inbox.get(timeout=5.0)
            if kind is replay._FETCH_DONE:
                done_count += 1
                break
            assert kind is replay._FETCH_RESULT
            cid, fixture, err = payload
            assert err is None and fixture == {"id": cid}
            seen_ids.append(cid)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    assert done_count == 1
    assert len(seen_ids) == total_cases
    assert set(seen_ids) == {f"c{i}" for i in range(total_cases)}
    assert inbox.empty()


def test_fixture_of_includes_case_pr_number():
    fx = replay.fixture_of({**_case(), "pr": 42}, DIFF, {"title": "T", "body": "B"})
    assert fx["pr_number"] == 42


def _write_cached_pr_number_grug_stub(root):
    (root / "k8s").mkdir(parents=True)
    (root / "k8s" / "consumer-deployment.yaml").write_text(
        "env:\n  - {name: GRUG_CAVE_GATEWAY_URL, value: http://gw.invalid}\n",
        encoding="utf-8",
    )
    stubs = {
        "llm_client.py": textwrap.dedent(
            """
            import dataclasses
            import httpx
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
                return httpx.Response(
                    200,
                    json={"model": "stub-model", "ok": True},
                    request=httpx.Request("POST", config.url),
                )
            def _load_poolside_key(): return ""
            def _load_openrouter_key(): return ""
            def _load_opencode_go_key(): return ""
            """
        ),
        "github_app_auth/__init__.py": "def get_install_token(i): return 't'\n",
        "adapters/__init__.py": "",
        "adapters/install_store.py": (
            "def get_elder_last_reviewed(**k): return None\ndef put_elder_last_reviewed(**k): return None\n"
        ),
        "personas/__init__.py": "",
        "personas/review_publish.py": (
            "from concurrent.futures import ThreadPoolExecutor\n"
            "def is_real_degradation(reason): return bool(reason)\n"
            "def with_install_token_retry(i, fn): return fn('t')\n"
        ),
        "personas/code_reviewer/__init__.py": "",
        "personas/code_reviewer/dispatch.py": textwrap.dedent(
            """
            from concurrent.futures import ThreadPoolExecutor
            import threading
            import types
            import llm_client
            LOCK = threading.Lock()
            SEEN_NUMBERS = {}
            def with_install_token_retry(i, fn): return fn("t")
            def fetch_pr_diff(*a, **k): return ""
            def fetch_file_contents(*a, **k): return {}
            def build_issue_details_fetcher(**k): return lambda n: {}
            def post_check_run(*a, **k): return {"id": 1}
            def post_review(*a, **k): return {"id": 2}
            def plan_publish(evaluation, **k): return evaluation
            def dispatch_code_review(payload, *, blocking):
                pr = payload["pull_request"]
                diff = with_install_token_retry(1, lambda t: fetch_pr_diff(t, "o", "r", pr["number"]))
                with LOCK:
                    SEEN_NUMBERS[pr["title"]] = pr["number"]
                cfg = llm_client.BackendConfig(llm_client.Backend("cave"), "https://gw.invalid/v1", "stub")
                messages = [{"role": "user", "content": f"PR #{pr['number']}\\n{diff}"}]
                llm_client._call_backend(cfg, messages)
                finding = types.SimpleNamespace(
                    file="new.py",
                    line=1,
                    severity="high",
                    rule_name="r1",
                    message=f"pr={pr['number']}",
                )
                plan_publish(types.SimpleNamespace(findings=[finding], degraded_reason=None))
                return {"result": "ok"}
            """
        ),
    }
    for rel, src in stubs.items():
        path = root / "services" / "_shared" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")


def _run_pr_number_replay(grug_root, cache_dir, cases, delays, *, stream, fail_heads=()):
    import lr_pipeline
    from personas.code_reviewer import dispatch as stub_dispatch

    stub_dispatch.SEEN_NUMBERS.clear()
    captured: dict = {}

    def fetch_diff(repo, base, head):
        key = head[:1]
        if key in fail_heads:
            raise corpus.GitHubError("diff unavailable")
        if delays.get(key):
            time.sleep(delays[key])
        return DIFF + f"# head={key}\n"

    def review(fixtures):
        reviews, cache = lr_pipeline.replay_reviews(
            grug_root,
            fixtures,
            gateway_url="https://gw.invalid",
            cache_dir=cache_dir,
            workers=2,
            seed=0,
        )
        captured["counts"] = (cache.hits, cache.misses)
        return reviews

    rows = replay.replay(
        cases,
        replay._StreamingReview(review),
        fetch_diff,
        lambda repo, number: {"title": f"T{number}", "body": "B"},
        gh_workers=3,
        stream=stream,
        allow_unverified=True,
    )
    return rows, dict(stub_dispatch.SEEN_NUMBERS), captured["counts"]


def test_replay_pr_number_and_reply_cache_are_invariant_to_stream_order_and_subsets(tmp_path, monkeypatch):
    import os
    import sys

    grug_root = tmp_path / "grug"
    cache_dir = tmp_path / "cache"
    _write_cached_pr_number_grug_stub(grug_root)
    cases = [
        {**_case("c0"), "pr": 101, "head_sha": "0" * 40},
        {**_case("c1"), "pr": 202, "head_sha": "1" * 40},
        {**_case("c2"), "pr": 303, "head_sha": "2" * 40},
    ]
    expected_numbers = {"T101": 101, "T202": 202, "T303": 303}

    saved_env, saved_path, saved_mods = dict(os.environ), list(sys.path), set(sys.modules)
    try:
        monkeypatch.setenv("LR_GATEWAY_URL", "https://gw.invalid")
        sys.path.insert(0, str(grug_root / "services" / "_shared"))

        # Cold streaming run with forward fetch delays populates ReplyCache.
        rows_fwd, seen_fwd, counts_fwd = _run_pr_number_replay(
            grug_root, cache_dir, cases, {"0": 0.0, "1": 0.02, "2": 0.04}, stream=True
        )
        assert seen_fwd == expected_numbers
        assert counts_fwd == (0, 3)
        assert [rows_fwd[cid]["findings"][0]["text"] for cid in ("c0", "c1", "c2")] == [
            "pr=101",
            "pr=202",
            "pr=303",
        ]

        # Reversed fetch delays under stream=True must keep PR numbers and hit cache 100%.
        _, seen_rev, counts_rev = _run_pr_number_replay(
            grug_root, cache_dir, cases, {"0": 0.04, "1": 0.02, "2": 0.0}, stream=True
        )
        assert seen_rev == expected_numbers
        assert counts_rev == (3, 0)

        # Non-streaming run must also hit the same warm cache entries.
        _, seen_nonstream, counts_nonstream = _run_pr_number_replay(
            grug_root, cache_dir, cases, {"0": 0.04, "1": 0.02, "2": 0.0}, stream=False
        )
        assert seen_nonstream == expected_numbers
        assert counts_nonstream == (3, 0)

        # Subset (--only) and fetch failure runs must keep each case's real PR number and hit cache.
        _, seen_only, counts_only = _run_pr_number_replay(grug_root, cache_dir, [cases[1]], {}, stream=True)
        assert seen_only == {"T202": 202}
        assert counts_only == (1, 0)

        rows_fail, seen_fail, counts_fail = _run_pr_number_replay(
            grug_root, cache_dir, cases, {}, stream=True, fail_heads=("0",)
        )
        assert rows_fail["c0"]["status"] == "error"
        assert seen_fail == {"T202": 202, "T303": 303}
        assert counts_fail == (2, 0)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        sys.path[:] = saved_path
        for name in set(sys.modules) - saved_mods:
            del sys.modules[name]


class _CountingSemaphore(threading.Semaphore):
    def __init__(self, value: int = 1) -> None:
        super().__init__(value)
        self._count_lock = threading.Lock()
        self.acquires = 0

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        acquired = super().acquire(blocking=blocking, timeout=timeout)
        if acquired:
            with self._count_lock:
                self.acquires += 1
        return acquired

    __enter__ = acquire


def _make_retry_runner(lock: threading.Lock, state: dict, healthy_ran: threading.Event):
    import json
    import subprocess

    def _reply(cmd):
        endpoint = cmd[2]
        with lock:
            n = state["attempts"].get(endpoint, 0)
            state["attempts"][endpoint] = n + 1
        is_c0 = ("0" * 40 in endpoint) or endpoint.endswith("/pulls/10")
        if is_c0 and n == 0:
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 Service Unavailable")
        if not is_c0:
            healthy_ran.set()
        if "/compare/" in endpoint:
            return subprocess.CompletedProcess(cmd, 0, DIFF, "")
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"title": "T", "body": "B"}), "")

    def fake_run(cmd, capture_output=True, text=True, timeout=None):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            return _reply(cmd)
        finally:
            with lock:
                state["active"] -= 1

    return fake_run


def test_replay_releases_semaphore_during_retry_sleep(tmp_path, monkeypatch):
    import functools

    import gh_client

    cache = gh_client.DiskCache(tmp_path / "cache")
    lock = threading.Lock()
    state: dict = {"active": 0, "peak": 0, "attempts": {}}
    healthy_ran = threading.Event()
    cases = [
        {**_case("c0"), "pr": 10, "head_sha": "0" * 40},
        {**_case("c1"), "pr": 11, "head_sha": "1" * 40},
    ]

    def fake_sleep(_delay: float) -> None:
        assert healthy_ran.wait(timeout=2.0), "semaphore permits remained held across retry sleep"

    monkeypatch.setattr(gh_client.subprocess, "run", _make_retry_runner(lock, state, healthy_ran))
    monkeypatch.setattr(gh_client.time, "sleep", fake_sleep)

    rows = replay.replay(
        cases,
        lambda fx: [_review() for _ in fx],
        fetch_diff=functools.partial(replay.compare_diff, cache=cache),
        fetch_text=functools.partial(replay.pr_text, cache=cache),
        gh_workers=2,
        allow_unverified=True,
    )

    assert healthy_ran.is_set()
    assert state["peak"] <= 2
    assert [rows["c0"]["status"], rows["c1"]["status"]] == ["scored", "scored"]


def test_replay_warm_cache_hits_acquire_zero_permits(tmp_path, monkeypatch):
    import functools

    import gh_client

    cache = gh_client.DiskCache(tmp_path / "cache")
    warm_case = {**_case("warm"), "pr": 21, "head_sha": "1" * 40}
    cache.write(("compare_diff", warm_case["repo"], warm_case["base_sha"], warm_case["head_sha"]), DIFF)
    cache.write(("pr_text", warm_case["repo"], str(warm_case["pr"])), {"title": "T21", "body": "B"})

    created: list[_CountingSemaphore] = []

    def make_semaphore(value: int = 1) -> _CountingSemaphore:
        sem = _CountingSemaphore(value)
        # ThreadPoolExecutor creates threading.Semaphore(0) for _idle_semaphore;
        # only record replay()'s positive-capacity gh_workers permit semaphore.
        if value > 0:
            created.append(sem)
        return sem

    monkeypatch.setattr(replay.threading, "Semaphore", make_semaphore)

    rows = replay.replay(
        [warm_case],
        lambda fx: [_review() for _ in fx],
        fetch_diff=functools.partial(replay.compare_diff, cache=cache),
        fetch_text=functools.partial(replay.pr_text, cache=cache),
        gh_workers=2,
        allow_unverified=True,
    )

    assert rows["warm"]["status"] == "scored"
    assert len(created) == 1 and created[0].acquires == 0


def test_replay_warm_cache_does_not_block_behind_retrying_cache_miss(tmp_path, monkeypatch):
    import functools
    import json
    import subprocess

    import gh_client

    cache = gh_client.DiskCache(tmp_path / "cache")
    cold_case = {**_case("cold"), "pr": 20, "head_sha": "0" * 40}
    warm_case = {**_case("warm"), "pr": 21, "head_sha": "1" * 40}
    cache.write(("compare_diff", warm_case["repo"], warm_case["base_sha"], warm_case["head_sha"]), DIFF)
    cache.write(("pr_text", warm_case["repo"], str(warm_case["pr"])), {"title": "T21", "body": "B"})

    warm_reviewed = threading.Event()
    cold_attempts: dict[str, int] = {}
    lock = threading.Lock()

    def fake_run(cmd, capture_output=True, text=True, timeout=None):
        endpoint = cmd[2]
        with lock:
            n = cold_attempts.get(endpoint, 0)
            cold_attempts[endpoint] = n + 1
        if n == 0:
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 Service Unavailable")
        if "/compare/" in endpoint:
            return subprocess.CompletedProcess(cmd, 0, DIFF, "")
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"title": "T20", "body": "B"}), "")

    def fake_sleep(_delay: float) -> None:
        assert warm_reviewed.wait(timeout=2.0), "warm cache case blocked behind retrying cold case"

    def streaming_review(fixtures):
        out = []
        for fx in fixtures:
            if fx["id"] == "warm":
                warm_reviewed.set()
            out.append(_review())
        return out

    monkeypatch.setattr(gh_client.subprocess, "run", fake_run)
    monkeypatch.setattr(gh_client.time, "sleep", fake_sleep)

    rows = replay.replay(
        [cold_case, warm_case],
        streaming_review,
        fetch_diff=functools.partial(replay.compare_diff, cache=cache),
        fetch_text=functools.partial(replay.pr_text, cache=cache),
        gh_workers=2,
        stream=True,
        allow_unverified=True,
    )

    assert warm_reviewed.is_set()
    assert [rows["cold"]["status"], rows["warm"]["status"]] == ["scored", "scored"]


def test_replay_legacy_fetchers_without_semaphore_still_bound_concurrency():
    import functools

    assert gh_client.accepts_semaphore(replay.compare_diff)
    assert gh_client.accepts_semaphore(replay.pr_text)
    assert gh_client.accepts_semaphore(functools.partial(replay.compare_diff, no_cache=True))
    assert gh_client.accepts_semaphore(functools.partial(replay.pr_text, no_cache=True))

    tracker = _ConcurrencyTracker()

    def legacy_diff(repo, base, head):
        tracker.enter("diff", head)
        try:
            time.sleep(0.01)
            return DIFF
        finally:
            tracker.exit()

    def legacy_text(repo, number):
        tracker.enter("text", str(number))
        try:
            time.sleep(0.01)
            return {"title": f"T{number}", "body": "B"}
        finally:
            tracker.exit()

    assert not gh_client.accepts_semaphore(legacy_diff)
    assert not gh_client.accepts_semaphore(legacy_text)

    cases = [{**_case(f"c{i}"), "pr": i, "head_sha": f"{i}" * 40} for i in range(4)]
    rows = replay.replay(
        cases,
        lambda fx: [_review() for _ in fx],
        legacy_diff,
        legacy_text,
        gh_workers=2,
        allow_unverified=True,
    )
    assert list(rows) == ["c0", "c1", "c2", "c3"]
    assert tracker.peak <= 2


def test_prr_replay_does_not_insert_lane_review_onto_sys_path(tmp_path, monkeypatch):
    """Verify prr_replay loads lr_pipeline without mutating sys.path with suites/lane_review."""
    import sys
    from pathlib import Path

    source = Path(replay.__file__).read_text(encoding="utf-8")
    assert "LANE_REVIEW" not in source
    assert "sys.path.insert" in source  # only for tools/

    lane_review_dir = str((Path(replay.__file__).resolve().parent.parent / "lane_review").resolve())
    saved_path = list(sys.path)
    saved_mod = sys.modules.pop("lr_pipeline", None)
    try:
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != Path(lane_review_dir)]
        loaded = replay._load_lr_pipeline()
        assert hasattr(loaded, "replay_reviews")
        assert all(Path(p).resolve() != Path(lane_review_dir) for p in sys.path)
    finally:
        sys.path[:] = saved_path
        if saved_mod is not None:
            sys.modules["lr_pipeline"] = saved_mod
        else:
            sys.modules.pop("lr_pipeline", None)
