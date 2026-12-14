"""pr_review historical mode: parsing the bot's comments and check runs, no network."""

from __future__ import annotations

import prr_history as h

LIVE = "\U0001f525 high | _correctness_ | `inverted-logic`\n\n**What Elder sees**\n\nbody"
ADDRESSED = (
    "<!-- grug-state:addressed:de11b70 -->\n**Addressed in de11b70**: later push.\n\n"
    "<!-- grug-original -->\n~~\U0001f7e0 medium | _data-integrity_ | `inverted-logic`~~\n\nbody"
)
QUICK = "\U0001f441 low | _stability_ | `resource-leak` | " + chr(0x26A1) + " quick win\n\nbody"


def _comment(body, line=10, original_line=10, login=h.BOT, created="2026-11-01T00:00:00Z"):
    return {
        "user": {"login": login},
        "body": body,
        "path": "a.py",
        "line": line,
        "original_line": original_line,
        "created_at": created,
        "commit_id": "abcdef1234567890",
    }


def test_parse_header_reads_severity_category_and_rule():
    assert h.parse_header(LIVE) == ("high", "correctness", "inverted-logic")
    assert h.parse_header(QUICK) == ("low", "stability", "resource-leak")


def test_parse_header_reads_a_struck_through_addressed_finding():
    assert h.parse_header(ADDRESSED) == ("medium", "data-integrity", "inverted-logic")


def test_parse_header_ignores_a_comment_that_is_not_a_finding():
    assert h.parse_header("Thanks, fixed in abc123.") is None
    assert h.parse_header("") is None


def test_findings_keep_only_the_bots_findings_posted_before_merge():
    comments = [
        _comment(LIVE),
        _comment(LIVE, login="someone-else"),
        _comment("plain reply"),
        _comment(LIVE, created="2026-12-01T00:00:00Z"),
    ]
    found = h.findings_from_comments(comments, merged_at="2026-11-02T00:00:00Z")
    assert len(found) == 1
    assert found[0]["severity"] == "high" and found[0]["line"] == 10 and not found[0]["outdated"]


def test_an_outdated_comment_keeps_its_original_line_and_is_marked():
    found = h.findings_from_comments(
        [_comment(ADDRESSED, line=None, original_line=44)], "2026-11-02T00:00:00Z"
    )
    assert found[0]["line"] == 44 and found[0]["outdated"]


def _run(conclusion="success", completed="2026-11-01T00:05:00Z", title="Elder clear", name=h.VERDICT_CHECK):
    return {
        "name": name,
        "status": "completed",
        "conclusion": conclusion,
        "completed_at": completed,
        "output": {"title": title},
    }


def test_pick_verdict_takes_the_first_concluded_elder_run():
    runs = [
        _run(completed="2026-11-01T00:09:00Z"),
        _run(conclusion="cancelled", completed="2026-11-01T00:01:00Z"),
        _run(completed="2026-11-01T00:05:00Z", title="Degraded review (timeout): not a verdict"),
        _run(name="Grug - Chief", completed="2026-11-01T00:00:30Z"),
    ]
    v = h.pick_verdict(runs)
    assert v["completed_at"] == "2026-11-01T00:05:00Z" and v["degraded"]


def test_pick_verdict_is_none_with_no_elder_run():
    assert h.pick_verdict([_run(name="Grug - Guard")]) is None


def test_pushed_at_prefers_the_earliest_check_suite():
    suites = [{"created_at": "2026-11-01T00:02:00Z"}, {"created_at": "2026-11-01T00:01:00Z"}]
    assert h.pushed_at(suites, "2026-10-31T00:00:00Z") == "2026-11-01T00:01:00Z"
    assert h.pushed_at([], "2026-10-31T00:00:00Z") == "2026-10-31T00:00:00Z"


def test_collect_paginates_check_runs_and_check_suites_across_pages(tmp_path, monkeypatch):
    import json

    import gh_client

    head_sha = "a" * 40
    runs_ep = f"repos/quadseven/x/commits/{head_sha}/check-runs"
    suites_ep = f"repos/quadseven/x/commits/{head_sha}/check-suites"
    commit_ep = f"repos/quadseven/x/commits/{head_sha}"
    responses = {
        runs_ep: [
            {"total_count": 2, "check_runs": [_run(completed="2026-11-01T00:10:00Z")]},
            {
                "total_count": 2,
                "check_runs": [_run(completed="2026-11-01T00:04:00Z", title="Elder clear p2")],
            },
        ],
        suites_ep: [
            {"total_count": 2, "check_suites": [{"created_at": "2026-11-01T00:03:00Z"}]},
            {"total_count": 2, "check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]},
        ],
        commit_ep: {"commit": {"committer": {"date": "2026-10-31T23:59:00Z"}}},
    }
    json_calls: dict[str, tuple[str, ...]] = {}

    def fake_gh(*args: str, **kwargs):
        assert "/comments" in " ".join(args)
        return json.dumps(_comment(LIVE)) + "\n"

    def fake_gh_json(*args: str, **kwargs):
        endpoint = args[1].split("?")[0]
        json_calls[endpoint] = args
        return responses[endpoint]

    monkeypatch.setattr(h, "gh", fake_gh)
    monkeypatch.setattr(h, "gh_json", fake_gh_json)
    cache = gh_client.DiskCache(tmp_path / "cache")
    got = h.collect("quadseven/x", 12, head_sha, "2026-11-02T00:00:00Z", cache=cache, no_cache=True)
    assert got["verdict"]["completed_at"] == "2026-11-01T00:04:00Z"
    assert got["verdict"]["title"] == "Elder clear p2"
    assert got["pushed_at"] == "2026-11-01T00:01:00Z"
    assert len(got["findings"]) == 1
    assert "--paginate" in json_calls[runs_ep]
    assert "--slurp" in json_calls[runs_ep]
    assert "--paginate" in json_calls[suites_ep]
    assert "--slurp" in json_calls[suites_ep]


def test_observe_history_marks_degraded_verdict_as_error_and_runner_exits_1(tmp_path, monkeypatch):
    import json

    import prr_corpus as corpus
    import prr_runner as runner

    degraded_verdict = {
        "completed_at": "2026-11-01T00:05:00Z",
        "conclusion": "neutral",
        "title": "Degraded review (timeout): not a verdict",
        "degraded": True,
    }
    good_verdict = {
        "completed_at": "2026-11-01T00:05:00Z",
        "conclusion": "success",
        "title": "Elder clear",
        "degraded": False,
    }

    def fake_collect(repo, pr, head_sha, merged_at, *, cache=None, no_cache=False):
        if pr == 1:
            return {
                "findings": [{"path": "a.py", "line": 10, "severity": "high", "rule": "r"}],
                "verdict": degraded_verdict,
                "pushed_at": "2026-11-01T00:04:00Z",
            }
        return {
            "findings": [],
            "verdict": good_verdict,
            "pushed_at": "2026-11-01T00:04:00Z",
        }

    monkeypatch.setattr(h, "collect", fake_collect)
    case_bad = {
        "id": "x-1",
        "repo": "quadseven/x",
        "pr": 1,
        "kind": "bug",
        "base_sha": "b" * 40,
        "head_sha": "h" * 40,
        "merged_at": "2026-11-02T00:00:00Z",
        "defects": [
            {
                "id": "d1",
                "scope": "lines",
                "description": "bug",
                "evidence": "https://github.com/quadseven/x/pull/2",
                "locations": [{"path": "a.py", "start": 10, "end": 10}],
            }
        ],
    }
    case_clean = {
        "id": "x-2",
        "repo": "quadseven/x",
        "pr": 2,
        "kind": "clean",
        "base_sha": "b" * 40,
        "head_sha": "c" * 40,
        "merged_at": "2026-11-02T00:00:00Z",
        "defects": [],
    }

    obs = runner.observe_history(case_bad)
    assert obs["status"] == "error"
    assert obs["findings"] == []
    assert "degraded" in obs["error"].lower()

    monkeypatch.setattr(corpus, "verify", lambda path=None: None)
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: [case_bad, case_clean])
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")
    out = tmp_path / "hist.json"
    code = runner.main(["--historical", "--grug-sha", "abc1234", "--out", str(out), "--no-cache"])
    assert code == 1
    stored = json.loads(out.read_text(encoding="utf-8"))
    summary = stored["summary"]["public"]["all"]
    assert summary["bug_cases"] == 0
    assert summary["clean_cases"] == 1
    assert summary["not_scored"] == {"error": 1}
    by_id = {c["id"]: c for c in stored["cases"]}
    assert by_id["x-1"]["status"] == "error"
    assert by_id["x-1"]["findings"] == []
    assert "degraded" in by_id["x-1"]["error"].lower()


def test_historical_runner_scores_non_degraded_cases_and_exits_0(tmp_path, monkeypatch):
    import json

    import prr_corpus as corpus
    import prr_runner as runner

    good_verdict = {
        "completed_at": "2026-11-01T00:05:00Z",
        "conclusion": "success",
        "title": "Elder clear",
        "degraded": False,
    }
    collected = {
        1: {
            "findings": [{"path": "a.py", "line": 10, "severity": "high", "rule": "r"}],
            "verdict": good_verdict,
            "pushed_at": "2026-11-01T00:04:00Z",
        },
        2: {
            "findings": [],
            "verdict": good_verdict,
            "pushed_at": "2026-11-01T00:04:00Z",
        },
    }

    monkeypatch.setattr(
        h,
        "collect",
        lambda repo, pr, head_sha, merged_at, *, cache=None, no_cache=False: collected[pr],
    )
    case_bug = {
        "id": "x-1",
        "repo": "quadseven/x",
        "pr": 1,
        "kind": "bug",
        "base_sha": "b" * 40,
        "head_sha": "h" * 40,
        "merged_at": "2026-11-02T00:00:00Z",
        "defects": [
            {
                "id": "d1",
                "scope": "lines",
                "description": "bug",
                "evidence": "https://github.com/quadseven/x/pull/2",
                "locations": [{"path": "a.py", "start": 10, "end": 10}],
            }
        ],
    }
    case_clean = {
        "id": "x-2",
        "repo": "quadseven/x",
        "pr": 2,
        "kind": "clean",
        "base_sha": "b" * 40,
        "head_sha": "c" * 40,
        "merged_at": "2026-11-02T00:00:00Z",
        "defects": [],
    }

    monkeypatch.setattr(corpus, "verify", lambda path=None: None)
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: [case_bug, case_clean])
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")
    out = tmp_path / "hist_ok.json"
    code = runner.main(["--historical", "--grug-sha", "abc1234", "--out", str(out), "--no-cache"])
    assert code == 0
    stored = json.loads(out.read_text(encoding="utf-8"))
    summary = stored["summary"]["public"]["all"]
    assert summary["bug_cases"] == 1
    assert summary["caught"] == 1
    assert summary["clean_cases"] == 1
    assert summary["false_positives_on_clean"] == 0
    assert summary["not_scored"] == {}
    by_id = {c["id"]: c for c in stored["cases"]}
    assert by_id["x-1"]["status"] == "scored"
    assert by_id["x-2"]["status"] == "scored"
