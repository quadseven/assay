"""The pr_review replay: stand-in pull requests, findings-file shape and error
handling, over fakes. No network, no model, no grug checkout."""

from __future__ import annotations

import hashlib
import json
import types

import prr_corpus as corpus
import prr_replay as replay
import prr_runner as runner
import pytest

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
    replay.replay([_case()], lambda fx: [_review()], diff, text)
    assert calls == [("quadseven/x", "b" * 40, "h" * 40)]


def test_a_review_becomes_findings_rows_and_wall_time():
    diff, text = _fetchers()
    seen: list = []

    def review(fixtures):
        seen.extend(fixtures)
        return [_review(findings=(_finding(severity=types.SimpleNamespace(value="medium")),), seconds=41)]

    rows = replay.replay([_case()], review, diff, text)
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
    )
    assert [r["status"] for r in rows.values()] == ["error", "error"]
    assert rows["a"]["error"] == "degraded: partial_review"
    assert all(r["findings"] == [] for r in rows.values())


def test_an_unreadable_diff_is_an_error_and_never_reaches_the_reviewer():
    def diff(repo, base, head):
        raise corpus.GitHubError("gh api failed")

    reviewed: list = []
    rows = replay.replay([_case()], lambda fx: reviewed.extend(fx) or [], diff, lambda *_: {})
    assert reviewed == []
    assert rows["c1"]["status"] == "error" and "unreadable" in rows["c1"]["error"]


def test_an_empty_diff_is_an_error():
    rows = replay.replay([_case()], lambda fx: [], lambda *_: "  \n", lambda *_: {"title": "", "body": ""})
    assert rows["c1"]["status"] == "error"


def test_rows_keep_corpus_order_when_some_cases_fail_to_fetch():
    def diff(repo, base, head):
        if head == "x" * 40:
            raise corpus.GitHubError("nope")
        return DIFF

    cases = [_case("a"), {**_case("b"), "head_sha": "x" * 40}, _case("c")]
    rows = replay.replay(cases, lambda fx: [_review(), _review()], diff, lambda *_: {"title": "", "body": ""})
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
    rows = replay.replay(cases, lambda fx: reviews, diff, text)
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
