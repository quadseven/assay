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


def test_pick_verdict_classifies_production_degraded_and_valid_titles():
    degraded_titles = [
        "Living Hunt 7491e36c..963ab9eb - WARN Grug eyes clouded (no_diff)",
        "WARN Grug eyes clouded (all_failed)",
        "Living Hunt da4e2dd1..3dc4ce89 - WARN Grug eyes clouded (no_diff)",
        "Living Hunt 12b93e5c..34cfbe51 - WARN Elder review coverage partial",
        "Living Hunt 01711f93..c3606586 - WARN Grug eyes clouded (parse_failed)",
        "WARN Grug eyes clouded (parse_failed)",
        "Living Hunt 8718a93d..4865950b - WARN Elder review coverage partial",
        "Living Hunt 3dc608cd..5720ab89 - WARN Elder review coverage partial",
        "Degraded review (timeout): not a verdict",
    ]
    for title in degraded_titles:
        v = h.pick_verdict([_run(conclusion="neutral", title=title)])
        assert v is not None and v["degraded"] is True, title

    valid_cases = [
        ("neutral", "\U0001faa8 Grug found 4 omens (from the Cave)"),
        ("success", "Elder clear - no markings"),
        ("success", "Elder markings - 0 blocking, 3 total"),
        (
            "success",
            "Living Hunt f6a97638..70d71031 - Elder markings - 0 blocking, 1 total; 6 earlier finding(s) still open (0 high/critical)",
        ),
    ]
    for conclusion, title in valid_cases:
        v = h.pick_verdict([_run(conclusion=conclusion, title=title)])
        assert v is not None and v["degraded"] is False, title


def test_rescore_fails_on_stale_degraded_case_and_passes_on_updated_baseline(tmp_path, capsys):
    import json

    import prr_runner as runner

    baseline = runner.RESULTS / "2026-11-16-94ca4c9.json"
    assert runner.rescore(baseline) == 0
    stored = json.loads(baseline.read_text(encoding="utf-8"))
    summary = stored["summary"]["public"]["all"]
    assert summary["bug_cases"] == 16
    assert summary["clean_cases"] == 15
    assert summary["catch_rate"] == 0.0625
    assert summary["false_positives_on_clean"] == 5
    assert summary["not_scored"]["error"] == 8

    # Mutate a degraded case back to status="scored" to simulate a stale baseline.
    stale = json.loads(baseline.read_text(encoding="utf-8"))
    degraded_case = next(c for c in stale["cases"] if c["id"] == "mod-overseer-99")
    degraded_case["status"] = "scored"
    degraded_case["verdict"]["degraded"] = False
    stale_path = tmp_path / "stale.json"
    stale_path.write_text(json.dumps(stale, indent=1) + "\n", encoding="utf-8")

    capsys.readouterr()
    assert runner.rescore(stale_path) == 1
    assert "mod-overseer-99" in capsys.readouterr().err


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

    def fake_collect(repo, pr, head_sha, merged_at, *, cache=None, no_cache=False, semaphore=None):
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
        lambda repo, pr, head_sha, merged_at, *, cache=None, no_cache=False, semaphore=None: collected[pr],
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


def _clean_case(pr: int, head_char: str) -> dict:
    return {
        "id": f"x-{pr}",
        "repo": "quadseven/x",
        "pr": pr,
        "kind": "clean",
        "base_sha": "b" * 40,
        "head_sha": head_char * 40,
        "merged_at": "2026-11-02T00:00:00Z",
        "defects": [],
    }


def test_collect_skips_commit_fetch_when_check_suites_has_created_at(tmp_path, monkeypatch):
    import gh_client

    head_sha = "1" * 40
    endpoints: list[str] = []

    def fake_gh(*args: str, **kwargs):
        endpoints.append("comments")
        return ""

    def fake_gh_json(*args: str, **kwargs):
        endpoint = args[1].split("?")[0]
        endpoints.append(endpoint)
        if endpoint.endswith("/check-runs"):
            return {"check_runs": [_run()]}
        if endpoint.endswith("/check-suites"):
            return {"check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]}
        raise AssertionError(f"commit endpoint should not be called: {endpoint}")

    monkeypatch.setattr(h, "gh", fake_gh)
    monkeypatch.setattr(h, "gh_json", fake_gh_json)
    cache = gh_client.DiskCache(tmp_path / "cache")
    got = h.collect("quadseven/x", 10, head_sha, "2026-11-02T00:00:00Z", cache=cache)
    assert got["pushed_at"] == "2026-11-01T00:01:00Z"
    assert len(endpoints) == 3
    hit, cached = cache.read(("prr_history", "quadseven/x", "10", head_sha))
    assert hit and cached["commit"] is None


def test_collect_fetches_commit_fallback_when_check_suites_lacks_created_at(tmp_path, monkeypatch):
    import gh_client

    head_sha = "2" * 40
    suite_payloads = [
        {"check_suites": []},
        {"check_suites": [{"created_at": None}, {"created_at": ""}]},
    ]
    commit_calls = 0

    def fake_gh(*args: str, **kwargs):
        return ""

    def fake_gh_json(*args: str, **kwargs):
        nonlocal commit_calls
        endpoint = args[1].split("?")[0]
        if endpoint.endswith("/check-runs"):
            return {"check_runs": [_run()]}
        if endpoint.endswith("/check-suites"):
            return suite_payloads.pop(0)
        commit_calls += 1
        return {"commit": {"committer": {"date": "2026-10-31T23:59:00Z"}}}

    monkeypatch.setattr(h, "gh", fake_gh)
    monkeypatch.setattr(h, "gh_json", fake_gh_json)
    cache = gh_client.DiskCache(tmp_path / "cache")
    for pr in (21, 22):
        got = h.collect("quadseven/x", pr, head_sha, "2026-11-02T00:00:00Z", cache=cache)
        assert got["pushed_at"] == "2026-10-31T23:59:00Z"
    assert commit_calls == 2


def test_collect_fallback_commit_non_dict_raises_github_error_without_caching(tmp_path, monkeypatch):
    import gh_client
    import pytest

    head_sha = "3" * 40

    def fake_gh(*args: str, **kwargs):
        return ""

    def fake_gh_json(*args: str, **kwargs):
        endpoint = args[1].split("?")[0]
        if endpoint.endswith("/check-runs"):
            return {"check_runs": [_run()]}
        if endpoint.endswith("/check-suites"):
            return {"check_suites": []}
        return ["not-a-dict"]

    monkeypatch.setattr(h, "gh", fake_gh)
    monkeypatch.setattr(h, "gh_json", fake_gh_json)
    cache = gh_client.DiskCache(tmp_path / "cache")
    with pytest.raises(h.GitHubError, match="unreadable check data"):
        h.collect("quadseven/x", 30, head_sha, "2026-11-02T00:00:00Z", cache=cache)
    assert cache.read(("prr_history", "quadseven/x", "30", head_sha)) == (False, None)


def test_collect_reads_legacy_cached_payload_with_populated_commit(tmp_path, monkeypatch):
    import gh_client

    head_sha = "4" * 40
    cache = gh_client.DiskCache(tmp_path / "cache")
    cache.write(
        ("prr_history", "quadseven/x", "40", head_sha),
        {
            "comments": [_comment(LIVE)],
            "runs": {"check_runs": [_run()]},
            "suites": {"check_suites": []},
            "commit": {"commit": {"committer": {"date": "2026-10-31T23:59:00Z"}}},
        },
    )

    def fail_if_called(*args: str, **kwargs):
        raise AssertionError("network should not be called on warm cache")

    monkeypatch.setattr(h, "gh", fail_if_called)
    monkeypatch.setattr(h, "gh_json", fail_if_called)
    got = h.collect("quadseven/x", 40, head_sha, "2026-11-02T00:00:00Z", cache=cache)
    assert got["pushed_at"] == "2026-10-31T23:59:00Z"
    assert len(got["findings"]) == 1
    assert got["verdict"]["conclusion"] == "success"


def test_collect_runs_independent_reads_concurrently_bounded_by_semaphore(tmp_path, monkeypatch):
    import threading
    import time

    import gh_client

    head_sha = "5" * 40
    lock = threading.Lock()
    active = 0
    peak = 0
    started = 0
    barrier = threading.Barrier(2)

    def _enter() -> None:
        nonlocal active, peak, started
        with lock:
            active += 1
            started += 1
            peak = max(peak, active)
            should_wait = started <= 2
        if should_wait:
            barrier.wait(timeout=1.0)
        time.sleep(0.02)

    def _exit() -> None:
        nonlocal active
        with lock:
            active -= 1

    def fake_gh(*args: str, **kwargs):
        _enter()
        try:
            return ""
        finally:
            _exit()

    def fake_gh_json(*args: str, **kwargs):
        _enter()
        try:
            if args[1].split("?")[0].endswith("/check-runs"):
                return {"check_runs": [_run()]}
            return {"check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]}
        finally:
            _exit()

    monkeypatch.setattr(h, "gh", fake_gh)
    monkeypatch.setattr(h, "gh_json", fake_gh_json)
    cache = gh_client.DiskCache(tmp_path / "cache")
    sem = threading.Semaphore(2)
    got = h.collect("quadseven/x", 50, head_sha, "2026-11-02T00:00:00Z", cache=cache, semaphore=sem)
    assert got["pushed_at"] == "2026-11-01T00:01:00Z"
    assert peak == 2


def test_collect_concurrent_error_propagates_without_caching(tmp_path, monkeypatch):
    import threading

    import gh_client
    import pytest

    head_sha = "6" * 40

    def fake_gh(*args: str, **kwargs):
        return ""

    def fake_gh_json(*args: str, **kwargs):
        if args[1].split("?")[0].endswith("/check-runs"):
            raise h.GitHubError("rate limit")
        return {"check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]}

    monkeypatch.setattr(h, "gh", fake_gh)
    monkeypatch.setattr(h, "gh_json", fake_gh_json)
    cache = gh_client.DiskCache(tmp_path / "cache")
    with pytest.raises(h.GitHubError, match="rate limit"):
        h.collect(
            "quadseven/x",
            60,
            head_sha,
            "2026-11-02T00:00:00Z",
            cache=cache,
            semaphore=threading.Semaphore(3),
        )
    assert cache.read(("prr_history", "quadseven/x", "60", head_sha)) == (False, None)


def test_historical_runner_gh_workers_1_stays_sequential(tmp_path, monkeypatch):
    import threading
    import time

    import gh_client
    import prr_corpus as corpus
    import prr_runner as runner

    seen_semaphores: list[object] = []
    lock = threading.Lock()
    active = 0
    peak = 0
    real_collect = h.collect

    def spy_collect(*args, **kwargs):
        seen_semaphores.append(kwargs.get("semaphore"))
        return real_collect(*args, **kwargs)

    def _track(fn):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.01)
            return fn()
        finally:
            with lock:
                active -= 1

    cache = gh_client.DiskCache(tmp_path / "cache")
    monkeypatch.setattr(h, "collect", spy_collect)
    monkeypatch.setattr(h, "gh", lambda *a, **kw: _track(lambda: ""))
    monkeypatch.setattr(
        h,
        "gh_json",
        lambda *a, **kw: _track(
            lambda: (
                {"check_runs": [_run()]}
                if a[1].split("?")[0].endswith("/check-runs")
                else {"check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]}
            )
        ),
    )
    monkeypatch.setattr(gh_client, "DiskCache", lambda: cache)
    monkeypatch.setattr(corpus, "verify", lambda path=None: None)
    monkeypatch.setattr(corpus, "load", lambda path=corpus.CASES: [_clean_case(1, "a"), _clean_case(2, "b")])
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")

    out = tmp_path / "seq.json"
    code = runner.main(
        ["--historical", "--grug-sha", "abc1234", "--out", str(out), "--gh-workers", "1", "--no-cache"]
    )
    assert code == 0
    assert seen_semaphores == [None, None]
    assert peak == 1


def test_historical_runner_shares_semaphore_when_gh_workers_gt_1(tmp_path, monkeypatch):
    import threading
    import time

    import gh_client
    import prr_corpus as corpus
    import prr_runner as runner

    seen_semaphores: list[object] = []
    lock = threading.Lock()
    active = 0
    peak = 0
    real_collect = h.collect

    def spy_collect(*args, **kwargs):
        seen_semaphores.append(kwargs.get("semaphore"))
        return real_collect(*args, **kwargs)

    def _track(fn):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.02)
            return fn()
        finally:
            with lock:
                active -= 1

    cache = gh_client.DiskCache(tmp_path / "cache")
    monkeypatch.setattr(h, "collect", spy_collect)
    monkeypatch.setattr(h, "gh", lambda *a, **kw: _track(lambda: ""))
    monkeypatch.setattr(
        h,
        "gh_json",
        lambda *a, **kw: _track(
            lambda: (
                {"check_runs": [_run()]}
                if a[1].split("?")[0].endswith("/check-runs")
                else {"check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]}
            )
        ),
    )
    monkeypatch.setattr(gh_client, "DiskCache", lambda: cache)
    monkeypatch.setattr(corpus, "verify", lambda path=None: None)
    monkeypatch.setattr(
        corpus,
        "load",
        lambda path=corpus.CASES: [_clean_case(1, "a"), _clean_case(2, "b"), _clean_case(3, "c")],
    )
    monkeypatch.setattr(corpus, "PRIVATE_CASES", tmp_path / "none.json")

    out = tmp_path / "par.json"
    code = runner.main(
        ["--historical", "--grug-sha", "abc1234", "--out", str(out), "--gh-workers", "3", "--no-cache"]
    )
    assert code == 0
    assert len(seen_semaphores) == 3
    assert isinstance(seen_semaphores[0], threading.Semaphore)
    assert seen_semaphores[0] is seen_semaphores[1] is seen_semaphores[2]
    assert 2 <= peak <= 3


def test_collect_releases_semaphore_during_retry_sleep(tmp_path, monkeypatch):
    import json
    import subprocess
    import threading

    import gh_client

    head_sha = "9" * 40
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "run_attempts": 0}
    other_ran = threading.Event()

    def _response(cmd):
        endpoint = cmd[2].split("?")[0]
        if endpoint.endswith("/check-runs"):
            with lock:
                state["run_attempts"] += 1
                first_try = state["run_attempts"] == 1
            if first_try:
                return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 Service Unavailable")
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"check_runs": [_run()]}), "")
        other_ran.set()
        if endpoint.endswith("/check-suites"):
            payload = {"check_suites": [{"created_at": "2026-11-01T00:01:00Z"}]}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def fake_run(cmd, capture_output=True, text=True, timeout=None):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            return _response(cmd)
        finally:
            with lock:
                state["active"] -= 1

    def fake_sleep(_delay: float) -> None:
        assert other_ran.wait(timeout=2.0), "semaphore permit remained held across retry sleep"

    monkeypatch.setattr(gh_client.subprocess, "run", fake_run)
    monkeypatch.setattr(gh_client.time, "sleep", fake_sleep)
    cache = gh_client.DiskCache(tmp_path / "cache")
    sem = threading.Semaphore(1)

    got = h.collect("quadseven/x", 99, head_sha, "2026-11-02T00:00:00Z", cache=cache, semaphore=sem)

    assert other_ran.is_set()
    assert state["peak"] == 1
    assert state["run_attempts"] == 2
    assert got["pushed_at"] == "2026-11-01T00:01:00Z"
