"""The pr_review corpus, discovery rules and stored results: no network."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import gh_client
import prr_corpus as corpus
import prr_replay as replay
import prr_runner as runner
import prr_score as score
import pytest
import replay_digests

CASES = corpus.load()


def test_corpus_matches_its_frozen_fingerprint():
    assert corpus.fingerprint() == corpus.recorded_fingerprint()


def test_corpus_meets_its_size_floor():
    assert sum(c["kind"] == "bug" for c in CASES) >= 30
    assert sum(c["kind"] == "clean" for c in CASES) >= 15


def test_case_ids_are_unique():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_every_case_is_well_formed(case):
    assert case["repo"].startswith("quadseven/")
    assert len(case["base_sha"]) == 40 and len(case["head_sha"]) == 40
    runner.to_case(case)  # raises on a malformed case
    score.score_case(runner.to_case(case), [])
    for d in case["defects"]:
        assert d["description"].strip()
        assert d["evidence"].startswith(f"https://github.com/{case['repo']}/")
        assert all(loc["start"] <= loc["end"] for loc in d["locations"])


def test_tracked_files_hold_no_bare_issue_reference():
    for path in (corpus.CASES, corpus.SEEDS, corpus.REPLAY_DIGESTS):
        assert "#" not in path.read_text(encoding="utf-8"), path.name


def test_replay_digests_sidecar_covers_all_public_cases_and_preserves_corpus_fingerprint():
    assert corpus.recorded_fingerprint() == "688ec55989afe263d2b22b049173b1836a2a9e7899dbc1a5c1b1ca8fa93f8351"
    assert corpus.REPLAY_DIGESTS.exists()
    raw = json.loads(corpus.REPLAY_DIGESTS.read_text(encoding="utf-8"))
    assert raw["version"] == replay_digests.SIDECAR_VERSION
    digests = replay_digests.load_sidecar(corpus.REPLAY_DIGESTS)
    assert len(digests) == 50
    assert replay_digests.check_sidecar_coverage(CASES, digests) == []
    for cid, entry in digests.items():
        assert replay_digests.is_sha256_hex(entry["diff_sha256"]), cid
        assert replay_digests.is_sha256_hex(entry["pr_text_sha256"]), cid


def test_all_stored_baselines_rescore_without_skipping():
    assert len(RESULTS) >= 2
    for path in RESULTS:
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["corpus_sha256"] == corpus.fingerprint(), path.name
        assert runner.rescore(path) == 0, path.name


def test_seeds_and_cases_name_only_the_same_repositories():
    seeds = json.loads(corpus.SEEDS.read_text(encoding="utf-8"))["cases"]
    assert {s["repo"] for s in seeds} == {c["repo"] for c in CASES}


# --- discovery ---------------------------------------------------------------


def _pr(number, title, body="", merged="2026-10-01T00:00:00Z"):
    return {"number": number, "title": title, "body": body, "mergedAt": merged}


def test_find_candidates_pairs_a_revert_with_its_original():
    prs = [
        _pr(10, "Add the thing", merged="2026-10-01T00:00:00Z"),
        _pr(12, 'Revert "Add the thing"', merged="2026-10-02T00:00:00Z"),
    ]
    (c,) = corpus.find_candidates(prs)
    assert c["pr"] == 10 and c["fix"] == {"kind": "pr", "number": 12} and c["evidence_kind"] == "revert"


def test_find_candidates_reads_fix_language_and_title_refs():
    prs = [
        _pr(5, "Feature", merged="2026-10-01T00:00:00Z"),
        _pr(6, "Other", merged="2026-10-01T01:00:00Z"),
        _pr(
            9,
            "Retry the publish",
            body="This regressed in #5 when it shipped.",
            merged="2026-10-03T00:00:00Z",
        ),
        _pr(11, "fix: the step after #6", merged="2026-10-04T00:00:00Z"),
    ]
    found = {(c["pr"], c["fix"]["number"]) for c in corpus.find_candidates(prs)}
    assert found == {(5, 9), (6, 11)}


def test_find_candidates_ignores_a_later_or_unknown_target():
    prs = [
        _pr(5, "fix: regression from #7", merged="2026-10-01T00:00:00Z"),
        _pr(7, "Later", merged="2026-10-02T00:00:00Z"),
        _pr(8, "fix: broke by #" + "99", merged="2026-10-03T00:00:00Z"),
    ]
    assert corpus.find_candidates(prs) == []


def test_control_pool_drops_named_docs_and_out_of_window_prs():
    prs = [
        _pr(1, "Real change", merged="2026-09-01T00:00:00Z"),
        _pr(2, "docs: tidy", merged="2026-09-01T00:00:00Z"),
        _pr(3, "Named by a fix", merged="2026-09-01T00:00:00Z"),
        _pr(4, "Too new", merged="2026-11-01T00:00:00Z"),
    ]
    pool = corpus.control_pool(prs, "2026-08-01", "2026-10-01", exclude={3})
    assert [p["number"] for p in pool] == [1]


# --- stored results ---------------------------------------------------------


RESULTS = sorted(runner.RESULTS.glob("20*.json"))


def test_a_baseline_result_is_tracked():
    assert RESULTS


@pytest.mark.parametrize("path", RESULTS, ids=lambda p: p.name)
def test_stored_result_regrades_to_its_own_summary(path):
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["corpus_sha256"] != corpus.fingerprint():
        pytest.skip("recorded against an earlier corpus")
    assert runner.rescore(path) == 0


@pytest.mark.parametrize("path", RESULTS, ids=lambda p: p.name)
def test_stored_result_names_no_private_case(path):
    stored = json.loads(path.read_text(encoding="utf-8"))
    public = {c["id"] for c in CASES}
    assert {c["id"] for c in stored["cases"]} <= public


def test_build_case_computes_replay_digests_without_storing_raw_inputs(monkeypatch):
    raw_diff = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    raw_body = "Detailed body referencing #" + "123 and notes\r\n"
    compare_calls: list[tuple[str, str, str]] = []

    monkeypatch.setattr(
        corpus,
        "pr_meta",
        lambda repo, number: {
            "base_sha": "b" * 40,
            "head_sha": "h" * 40,
            "merged_at": "2026-09-01T00:00:00Z",
            "merge_sha": "m" * 40,
            "title": "Fix bug ",
            "body": raw_body,
            "additions": 1,
            "deletions": 1,
            "changed_files": 1,
        },
    )

    def fake_compare(repo: str, base: str, head: str) -> str:
        compare_calls.append((repo, base, head))
        return raw_diff

    monkeypatch.setattr(corpus, "compare_diff", fake_compare)

    seed = {"repo": "quadseven/x", "pr": 42, "note": "clean control"}
    public_case = corpus.build_case(seed)
    assert compare_calls == [("quadseven/x", "b" * 40, "h" * 40)]
    digests = public_case["replay_digests"]
    assert digests["diff_sha256"] == corpus.diff_digest(raw_diff)
    assert digests["pr_text_sha256"] == corpus.pr_text_digest("Fix bug", raw_body)
    assert len(digests["diff_sha256"]) == 64 and len(digests["pr_text_sha256"]) == 64
    serialized = json.dumps(public_case)
    assert "#" not in serialized
    assert raw_diff not in serialized
    assert raw_body not in serialized

    private_case = corpus.build_case(seed, private=True)
    assert "replay_digests" not in private_case
    assert len(compare_calls) == 1


# --- caching, concurrency and CLI -------------------------------------------


_SAMPLE_HEAD_DIFF = (
    "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-old\n+buggy\n keep\n"
)
_SAMPLE_FIX_DIFF = (
    "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-buggy\n+fixed\n keep\n"
)


def _pr_payload(number: int, *, additions: int = 50, deletions: int = 10, files: int = 2) -> dict:
    return {
        "base": {"sha": f"{number:040x}"},
        "head": {"sha": f"{number + 1000:040x}"},
        "merged_at": "2026-09-01T00:00:00Z",
        "merge_commit_sha": f"{number + 2000:040x}",
        "title": f"PR {number}",
        "body": f"Details for change {number}",
        "additions": additions,
        "deletions": deletions,
        "changed_files": files,
    }


def _track_concurrency(state: dict, delay: float) -> None:
    with state["lock"]:
        state["in_flight"] += 1
        state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
    try:
        time.sleep(delay)
    finally:
        with state["lock"]:
            state["in_flight"] -= 1


def test_compare_diff_shares_disk_cache_key_with_prr_replay(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path / "cache")
    version = {"n": 0}
    calls: list[tuple[str, ...]] = []

    def fake_gh(*args, **_kw):
        calls.append(args)
        version["n"] += 1
        return f"{_SAMPLE_HEAD_DIFF}# v{version['n']}\n"

    monkeypatch.setattr(corpus, "gh", fake_gh)
    base, head = "b" * 40, "h" * 40
    first = corpus.compare_diff("quadseven/x", base, head, cache=cache)
    second = replay.compare_diff("quadseven/x", base, head, cache=cache)
    assert second == first
    assert len(calls) == 1

    refreshed = corpus.compare_diff("quadseven/x", base, head, cache=cache, no_cache=True)
    assert refreshed != first
    assert len(calls) == 2
    assert replay.compare_diff("quadseven/x", base, head, cache=cache) == refreshed
    assert len(calls) == 2


def test_fetch_helpers_use_distinct_cache_keys_and_no_cache_refresh(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path / "cache")
    gh_calls: list[tuple[str, ...]] = []
    json_calls: list[tuple[str, ...]] = []
    merged_state = {"merged": False, "verdict": 0}

    def fake_gh(*args, **_kw):
        gh_calls.append(args)
        return f"diff:{args[1]}:{len(gh_calls)}"

    def fake_gh_json(*args, **_kw):
        json_calls.append(args)
        if "check-runs" in args[1]:
            return {"total_count": merged_state["verdict"]}
        payload = _pr_payload(7)
        if not merged_state["merged"]:
            payload["merged_at"] = None
        return payload

    monkeypatch.setattr(corpus, "gh", fake_gh)
    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    assert corpus.pr_diff("quadseven/x", 7, cache=cache) == corpus.pr_diff("quadseven/x", 7, cache=cache)
    assert corpus.commit_diff("quadseven/x", "a" * 40, cache=cache) == corpus.commit_diff(
        "quadseven/x", "a" * 40, cache=cache
    )
    assert corpus.compare_diff("quadseven/x", "b" * 40, "h" * 40, cache=cache) == corpus.compare_diff(
        "quadseven/x", "b" * 40, "h" * 40, cache=cache
    )
    assert len(gh_calls) == 3

    with pytest.raises(corpus.GitHubError, match="was not merged"):
        corpus.pr_meta("quadseven/x", 7, cache=cache)
    merged_state["merged"] = True
    meta = corpus.pr_meta("quadseven/x", 7, cache=cache)
    assert corpus.pr_meta("quadseven/x", 7, cache=cache) == meta

    assert corpus.has_verdict("quadseven/x", "h" * 40, cache=cache) is False
    assert corpus.has_verdict("quadseven/x", "h" * 40, cache=cache) is False
    assert len(json_calls) == 3

    merged_state["verdict"] = 1
    assert corpus.has_verdict("quadseven/x", "h" * 40, cache=cache, no_cache=True) is True
    assert corpus.has_verdict("quadseven/x", "h" * 40, cache=cache) is True
    assert len(json_calls) == 4


def _non_vis_calls(calls: list[tuple[str, tuple[str, ...]]]) -> list[tuple[str, tuple[str, ...]]]:
    return [c for c in calls if c[1][:2] != ("repo", "view")]


def _setup_concurrent_build(tmp_path, monkeypatch):
    seeds_path = tmp_path / "seeds.json"
    cases_path = tmp_path / "cases.json"
    sidecar_path = tmp_path / "corpus.sha256"
    cache = gh_client.DiskCache(tmp_path / "cache")

    seeds_data = {
        "cases": [
            {"repo": "quadseven/b", "pr": 20, "note": "clean b"},
            {
                "repo": "quadseven/a",
                "pr": 10,
                "defects": [{"description": "bug 10", "fix": {"kind": "pr", "number": 65}}],
            },
            {
                "repo": "quadseven/a",
                "pr": 11,
                "defects": [{"description": "bug 11", "fix": {"kind": "pr", "number": 65}}],
            },
            {
                "repo": "quadseven/b",
                "pr": 12,
                "defects": [{"description": "bug 12", "fix": {"kind": "commit", "sha": "c" * 40}}],
            },
            {"repo": "quadseven/a", "pr": 5, "note": "clean a"},
        ]
    }
    seeds_path.write_text(json.dumps(seeds_data), encoding="utf-8")
    monkeypatch.setattr(corpus, "SEEDS", seeds_path)
    monkeypatch.setattr(corpus, "CASES", cases_path)
    monkeypatch.setattr(corpus, "SIDECAR", sidecar_path)

    state = {"lock": threading.Lock(), "in_flight": 0, "max_in_flight": 0}
    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_gh(*args, **_kw):
        _track_concurrency(state, 0.03)
        with state["lock"]:
            calls.append(("gh", args))
        endpoint = args[1]
        if endpoint.endswith("/pulls/65") or "/commits/" in endpoint:
            return _SAMPLE_FIX_DIFF
        return _SAMPLE_HEAD_DIFF

    def fake_gh_json(*args, **_kw):
        _track_concurrency(state, 0.03)
        with state["lock"]:
            calls.append(("gh_json", args))
        if args[:2] == ("repo", "view"):
            return {"isPrivate": False}
        number = int(args[1].rsplit("/", 1)[1])
        return _pr_payload(number)

    monkeypatch.setattr(corpus, "gh", fake_gh)
    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)
    return cases_path, sidecar_path, cache, state, calls


def test_build_runs_concurrently_and_writes_sorted_cases(tmp_path, monkeypatch):
    cases_path, sidecar_path, cache, state, calls = _setup_concurrent_build(tmp_path, monkeypatch)

    assert corpus.build(False, gh_workers=4, cache=cache) == 0
    assert 1 < state["max_in_flight"] <= 4
    vis_calls = [c for c in calls if c[1][:2] == ("repo", "view")]
    assert len(vis_calls) == 2
    loaded = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    assert [(c["kind"], c["repo"], c["pr"]) for c in loaded] == [
        ("bug", "quadseven/a", 10),
        ("bug", "quadseven/a", 11),
        ("bug", "quadseven/b", 12),
        ("clean", "quadseven/a", 5),
        ("clean", "quadseven/b", 20),
    ]
    assert sidecar_path.read_text(encoding="utf-8").split()[0] == corpus.fingerprint(cases_path)


def test_build_reuses_warm_cache_and_refreshes_with_no_cache(tmp_path, monkeypatch):
    cases_path, _sidecar_path, cache, _state, calls = _setup_concurrent_build(tmp_path, monkeypatch)

    assert corpus.build(False, gh_workers=4, cache=cache) == 0
    cold_cases = cases_path.read_text(encoding="utf-8")

    calls.clear()
    assert corpus.build(False, gh_workers=4, cache=cache) == 0
    assert cases_path.read_text(encoding="utf-8") == cold_cases
    assert _non_vis_calls(calls) == []
    assert len(calls) == 2

    calls.clear()
    assert corpus.build(False, gh_workers=4, cache=cache, no_cache=True) == 0
    assert len(_non_vis_calls(calls)) > 0


def test_build_preserves_deterministic_output_and_keep_going_failure_order(tmp_path, monkeypatch, capsys):
    seeds_path = tmp_path / "seeds.json"
    cases_path = tmp_path / "cases.json"
    sidecar_path = tmp_path / "corpus.sha256"
    cache = gh_client.DiskCache(tmp_path / "cache")

    seeds_data = {
        "cases": [
            {"repo": "quadseven/priv", "pr": 1, "note": "wrong visibility 1"},
            {"repo": "quadseven/pub-b", "pr": 20, "note": "clean slow"},
            {"repo": "quadseven/pub-a", "pr": 10, "note": "boom gh"},
            {"repo": "quadseven/priv", "pr": 2, "note": "wrong visibility 2"},
            {
                "repo": "quadseven/pub-a",
                "pr": 5,
                "defects": [
                    {
                        "description": "fast bug",
                        "fix": {"kind": "pr", "number": 9},
                        "locations": [["a.py", 1, 1]],
                    }
                ],
            },
            {"repo": "quadseven/pub-b", "pr": 15, "note": "boom val"},
        ]
    }
    seeds_path.write_text(json.dumps(seeds_data), encoding="utf-8")
    monkeypatch.setattr(corpus, "SEEDS", seeds_path)
    monkeypatch.setattr(corpus, "CASES", cases_path)
    monkeypatch.setattr(corpus, "SIDECAR", sidecar_path)

    def fake_is_private(repo: str) -> bool:
        return repo == "quadseven/priv"

    def fake_build_case(seed: dict, *, private: bool = False, cache=None, no_cache: bool = False) -> dict:
        pr = int(seed["pr"])
        if pr == 20:
            time.sleep(0.04)
        if pr == 10:
            raise corpus.GitHubError("missing pr")
        if pr == 15:
            raise ValueError("bad seed")
        return {
            "id": f"{seed['repo'].split('/')[1]}-{pr}",
            "repo": seed["repo"],
            "pr": pr,
            "kind": "bug" if seed.get("defects") else "clean",
            "defects": [],
        }

    monkeypatch.setattr(corpus, "is_private", fake_is_private)
    monkeypatch.setattr(corpus, "build_case", fake_build_case)

    assert corpus.build(False, keep_going=False, gh_workers=4, cache=cache) == 1
    assert not cases_path.exists()
    failed_lines = capsys.readouterr().err.strip().splitlines()
    assert failed_lines == [
        "FAILED quadseven/priv: belongs in seeds.private.json",
        "FAILED quadseven/pub-a 10: missing pr",
        "FAILED quadseven/priv: belongs in seeds.private.json",
        "FAILED quadseven/pub-b 15: bad seed",
    ]

    assert corpus.build(False, keep_going=True, gh_workers=4, cache=cache) == 0
    skipped_lines = capsys.readouterr().err.strip().splitlines()
    assert skipped_lines == [
        "SKIPPED quadseven/priv: belongs in seeds.private.json",
        "SKIPPED quadseven/pub-a 10: missing pr",
        "SKIPPED quadseven/priv: belongs in seeds.private.json",
        "SKIPPED quadseven/pub-b 15: bad seed",
    ]
    built = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    assert [(c["kind"], c["repo"], c["pr"]) for c in built] == [
        ("bug", "quadseven/pub-a", 5),
        ("clean", "quadseven/pub-b", 20),
    ]


def test_build_keeps_is_private_uncached_and_fail_closed(tmp_path, monkeypatch):
    seeds_path = tmp_path / "seeds.json"
    cases_path = tmp_path / "cases.json"
    sidecar_path = tmp_path / "corpus.sha256"
    cache = gh_client.DiskCache(tmp_path / "cache")

    seeds_path.write_text(
        json.dumps({"cases": [{"repo": "quadseven/flip", "pr": 3, "note": "clean"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(corpus, "SEEDS", seeds_path)
    monkeypatch.setattr(corpus, "CASES", cases_path)
    monkeypatch.setattr(corpus, "SIDECAR", sidecar_path)

    vis = {"reply": {"isPrivate": False}}

    def fake_gh(*_args, **_kw):
        return _SAMPLE_HEAD_DIFF

    def fake_gh_json(*args, **_kw):
        if args[:2] == ("repo", "view"):
            return vis["reply"]
        return _pr_payload(3)

    monkeypatch.setattr(corpus, "gh", fake_gh)
    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    assert corpus.build(False, gh_workers=2, cache=cache) == 0

    vis["reply"] = {"isPrivate": True}
    assert corpus.build(False, gh_workers=2, cache=cache) == 1

    vis["reply"] = {}
    with pytest.raises(corpus.GitHubError, match="visibility unreadable"):
        corpus.build(False, gh_workers=2, cache=cache)


def test_suggest_controls_concurrent_batches_order_early_stop_and_cache(tmp_path, monkeypatch):
    cache = gh_client.DiskCache(tmp_path / "cache")
    merged_list = [_pr(i, f"Feature {i}", merged="2026-09-01T00:00:00Z") for i in range(1, 11)]
    state = {"lock": threading.Lock(), "in_flight": 0, "max_in_flight": 0}
    merged_calls: list[tuple[str, str | None]] = []
    fetched_prs: list[int] = []
    verdict_shas: list[str] = []

    def fake_merged_prs(repo: str, *, since: str | None = None, semaphore=None) -> list[dict]:
        merged_calls.append((repo, since))
        return merged_list

    def fake_gh_json(*args, **_kw):
        _track_concurrency(state, 0.03)
        endpoint = args[1]
        if "check-runs" in endpoint:
            sha = endpoint.split("/commits/")[1].split("/")[0]
            with state["lock"]:
                verdict_shas.append(sha)
            return {"total_count": 1}
        number = int(endpoint.rsplit("/", 1)[1])
        with state["lock"]:
            fetched_prs.append(number)
        additions = 5 if number == 1 else 60
        return _pr_payload(number, additions=additions, deletions=10, files=2)

    monkeypatch.setattr(corpus, "merged_prs", fake_merged_prs)
    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    picked = corpus.suggest_controls(
        "quadseven/x",
        "2026-08-01",
        "2026-10-01",
        3,
        gh_workers=4,
        cache=cache,
    )
    assert [p["pr"] for p in picked] == [2, 3, 4]
    assert 1 < state["max_in_flight"] <= 4
    assert set(fetched_prs) == {1, 2, 3, 4}

    fetched_prs.clear()
    verdict_shas.clear()
    picked_warm = corpus.suggest_controls(
        "quadseven/x",
        "2026-08-01",
        "2026-10-01",
        3,
        gh_workers=4,
        cache=cache,
    )
    assert picked_warm == picked
    assert merged_calls == [("quadseven/x", "2026-08-01"), ("quadseven/x", "2026-08-01")]
    assert fetched_prs == []
    assert verdict_shas == []


def test_cli_and_api_reject_invalid_gh_workers(tmp_path):
    with pytest.raises(SystemExit) as exc_build:
        corpus.main(["build", "--gh-workers", "0"])
    assert exc_build.value.code == 2

    with pytest.raises(SystemExit) as exc_controls:
        corpus.main(
            [
                "controls",
                "--repo",
                "quadseven/x",
                "--after",
                "2026-08-01",
                "--before",
                "2026-10-01",
                "--out",
                str(tmp_path / "controls.json"),
                "--gh-workers",
                "-1",
            ]
        )
    assert exc_controls.value.code == 2

    with pytest.raises(ValueError, match="gh_workers"):
        corpus.build(False, gh_workers=0)
    with pytest.raises(ValueError, match="gh_workers"):
        corpus.suggest_controls("quadseven/x", "2026-08-01", "2026-10-01", 2, gh_workers=0)


def test_build_cli_passes_workers_and_cache_flags(monkeypatch):
    seen_build: dict = {}

    def fake_build(private, keep_going=False, *, gh_workers=0, cache=None, no_cache=False):
        seen_build.update(
            private=private,
            keep_going=keep_going,
            gh_workers=gh_workers,
            cache=cache,
            no_cache=no_cache,
        )
        return 0

    monkeypatch.setattr(corpus, "build", fake_build)
    assert corpus.main(["build", "--keep-going", "--gh-workers", "3", "--no-cache"]) == 0
    assert seen_build["private"] is False
    assert seen_build["keep_going"] is True
    assert seen_build["gh_workers"] == 3
    assert seen_build["no_cache"] is True
    assert isinstance(seen_build["cache"], gh_client.DiskCache)


def test_controls_cli_passes_workers_and_shared_cache_flags(tmp_path, monkeypatch):
    seen_controls: list[dict] = []

    def fake_controls(
        repo,
        after,
        before,
        n,
        *,
        gh_workers=0,
        cache=None,
        no_cache=False,
        semaphore=None,
    ):
        seen_controls.append(
            {
                "repo": repo,
                "gh_workers": gh_workers,
                "cache": cache,
                "no_cache": no_cache,
                "n": n,
                "semaphore": semaphore,
            }
        )
        return []

    monkeypatch.setattr(corpus, "suggest_controls", fake_controls)
    out = tmp_path / "controls.json"
    rc = corpus.main(
        [
            "controls",
            "--repo",
            "quadseven/a",
            "--repo",
            "quadseven/b",
            "--after",
            "2026-08-01",
            "--before",
            "2026-10-01",
            "--out",
            str(out),
            "--gh-workers",
            "2",
            "--no-cache",
        ]
    )
    assert rc == 0
    assert len(seen_controls) == 2
    assert seen_controls[0]["cache"] is seen_controls[1]["cache"]
    assert isinstance(seen_controls[0]["cache"], gh_client.DiskCache)
    assert seen_controls[0]["semaphore"] is seen_controls[1]["semaphore"]
    assert isinstance(seen_controls[0]["semaphore"], threading.Semaphore)
    assert all(c["gh_workers"] == 2 and c["no_cache"] is True for c in seen_controls)


def test_discover_cli_rejects_invalid_gh_workers_and_no_cache(tmp_path):
    out = str(tmp_path / "candidates.json")
    with pytest.raises(SystemExit) as exc_workers:
        corpus.main(["discover", "--repo", "quadseven/a", "--out", out, "--gh-workers", "0"])
    assert exc_workers.value.code == 2

    with pytest.raises(SystemExit) as exc_nocache:
        corpus.main(["discover", "--repo", "quadseven/a", "--out", out, "--no-cache"])
    assert exc_nocache.value.code == 2


def test_discover_cli_runs_concurrently_and_preserves_repo_order(tmp_path, monkeypatch):
    delays = {"quadseven/slow": 0.06, "quadseven/fast": 0.01, "quadseven/mid": 0.03}
    state = {"lock": threading.Lock(), "in_flight": 0, "max_in_flight": 0}
    completed: list[str] = []

    def fake_discover(repo: str) -> list[dict]:
        _track_concurrency(state, delays[repo])
        with state["lock"]:
            completed.append(repo)
        return [{"repo": repo, "pr": 1}]

    monkeypatch.setattr(corpus, "discover", fake_discover)
    out = tmp_path / "candidates.json"
    rc = corpus.main(
        [
            "discover",
            "--repo",
            "quadseven/slow",
            "--repo",
            "quadseven/fast",
            "--repo",
            "quadseven/mid",
            "--out",
            str(out),
            "--gh-workers",
            "3",
        ]
    )
    assert rc == 0
    assert 1 < state["max_in_flight"] <= 3
    assert completed[0] == "quadseven/fast"
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert [row["repo"] for row in loaded] == ["quadseven/slow", "quadseven/fast", "quadseven/mid"]


def _controls_gh_response(cmd: list[str], repo_prs: dict[str, list[dict]]) -> str:
    if "--paginate" in cmd:
        repo = cmd[3].split("/pulls?", 1)[0].removeprefix("repos/")
        return "\n".join(json.dumps(pr) for pr in repo_prs[repo]) + "\n"
    endpoint = cmd[2]
    if "/pulls?" in endpoint:
        parsed = urlsplit(endpoint)
        repo = parsed.path.split("/pulls", 1)[0].removeprefix("repos/")
        qs = parse_qs(parsed.query)
        per_page = int(qs.get("per_page", ["100"])[0])
        page = int(qs.get("page", ["1"])[0])
        rows = [
            {
                "number": pr["number"],
                "title": pr["title"],
                "body": pr.get("body", ""),
                "merged_at": pr.get("merged_at", pr.get("mergedAt")),
                "updated_at": pr.get("updated_at", pr.get("merged_at", pr.get("mergedAt"))),
            }
            for pr in repo_prs[repo]
        ]
        start = (page - 1) * per_page
        return json.dumps(rows[start : start + per_page])
    if "check-runs" in endpoint:
        return json.dumps({"total_count": 1})
    number = int(endpoint.rsplit("/", 1)[1])
    return json.dumps(_pr_payload(number))


def _run_controls_cli(out: Path, repos: list[str], workers: int) -> list[dict]:
    argv = ["controls"]
    for repo in repos:
        argv.extend(["--repo", repo])
    argv.extend(
        [
            "--after",
            "2026-08-01",
            "--before",
            "2026-10-01",
            "--n",
            "2",
            "--out",
            str(out),
            "--gh-workers",
            str(workers),
            "--no-cache",
        ]
    )
    assert corpus.main(argv) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_controls_cli_caps_nested_concurrency_and_matches_sequential(tmp_path, monkeypatch):
    repos = ["quadseven/a", "quadseven/b", "quadseven/c"]
    repo_prs = {
        repo: [_pr(i, f"{repo} feature {i}", merged="2026-09-01T00:00:00Z") for i in range(1, 5)]
        for repo in repos
    }
    state = {"lock": threading.Lock(), "in_flight": 0, "max_in_flight": 0}

    def fake_run(cmd, **_kw):
        _track_concurrency(state, 0.02)
        stdout = _controls_gh_response(cmd, repo_prs)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    cache = gh_client.DiskCache(tmp_path / "cache")
    monkeypatch.setattr(gh_client, "DiskCache", lambda *_args, **_kw: cache)
    monkeypatch.setattr(gh_client.subprocess, "run", fake_run)

    parallel_out = _run_controls_cli(tmp_path / "parallel.json", repos, workers=2)
    assert 1 < state["max_in_flight"] <= 2

    state["max_in_flight"] = 0
    seq_out = _run_controls_cli(tmp_path / "seq.json", repos, workers=1)
    assert state["max_in_flight"] == 1
    assert parallel_out == seq_out
    assert [row["repo"] for row in parallel_out] == [
        "quadseven/a",
        "quadseven/a",
        "quadseven/b",
        "quadseven/b",
        "quadseven/c",
        "quadseven/c",
    ]


def _raw_pr(
    number: int,
    *,
    title: str | None = None,
    body: str = "",
    merged_at: str | None = "2026-09-01T00:00:00Z",
    updated_at: str | None = None,
    omit_updated_at: bool = False,
) -> dict:
    row: dict = {
        "number": number,
        "title": title if title is not None else f"Feature {number}",
        "body": body,
        "merged_at": merged_at,
    }
    if not omit_updated_at:
        row["updated_at"] = updated_at if updated_at is not None else merged_at
    return row


def test_merged_prs_unbounded_keeps_paginate_path(monkeypatch):
    seen_gh: list[tuple[tuple[str, ...], threading.Semaphore | None]] = []
    sem = threading.Semaphore(2)

    def fake_gh(*args, semaphore=None, **_kw):
        seen_gh.append((args, semaphore))
        return json.dumps(_pr(7, "Feature 7")) + "\n"

    def fail_gh_json(*_args, **_kw):
        raise AssertionError("gh_json should not be called when since is None")

    monkeypatch.setattr(corpus, "gh", fake_gh)
    monkeypatch.setattr(corpus, "gh_json", fail_gh_json)

    rows = corpus.merged_prs("quadseven/x", semaphore=sem)
    assert rows == [_pr(7, "Feature 7")]
    assert len(seen_gh) == 1
    assert seen_gh[0][0][:3] == ("api", "--paginate", "repos/quadseven/x/pulls?state=closed&per_page=100")
    assert seen_gh[0][1] is sem


def test_merged_prs_stops_pagination_at_updated_at_cutoff_and_forwards_semaphore(monkeypatch):
    pages = {
        1: [
            _raw_pr(400 - i, merged_at="2026-09-10T00:00:00Z", updated_at="2026-09-10T00:00:00Z")
            for i in range(100)
        ],
        2: [
            _raw_pr(300 - i, merged_at="2026-08-15T00:00:00Z", updated_at="2026-08-15T00:00:00Z")
            for i in range(40)
        ]
        + [
            _raw_pr(260 - i, merged_at="2026-07-15T00:00:00Z", updated_at="2026-07-15T00:00:00Z")
            for i in range(60)
        ],
        3: [
            _raw_pr(200 - i, merged_at="2026-06-15T00:00:00Z", updated_at="2026-06-15T00:00:00Z")
            for i in range(100)
        ],
        4: [
            _raw_pr(100 - i, merged_at="2026-05-15T00:00:00Z", updated_at="2026-05-15T00:00:00Z")
            for i in range(100)
        ],
    }
    requested_pages: list[int] = []
    seen_semaphores: list[threading.Semaphore | None] = []
    sem = threading.Semaphore(2)

    def fake_gh_json(*args, semaphore=None, **_kw):
        assert args[0] == "api"
        endpoint = args[1]
        assert "state=closed&sort=updated&direction=desc&per_page=100&page=" in endpoint
        page = int(parse_qs(urlsplit(endpoint).query)["page"][0])
        requested_pages.append(page)
        seen_semaphores.append(semaphore)
        if page > 2:
            raise AssertionError(f"merged_prs fetched page {page} past updated_at < since cutoff")
        return pages[page]

    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    rows = corpus.merged_prs("quadseven/x", since="2026-08-01", semaphore=sem)
    assert requested_pages == [1, 2]
    assert seen_semaphores == [sem, sem]
    assert len(rows) == 140
    assert all(set(row.keys()) == {"number", "title", "body", "mergedAt"} for row in rows)
    assert all(row["mergedAt"] >= "2026-08-01" for row in rows)
    assert [row["number"] for row in rows[:2]] == [400, 399]
    assert rows[-1]["number"] == 261


def test_merged_prs_deduplicates_across_page_boundaries(monkeypatch):
    pages = {
        1: [
            _raw_pr(200 - i, merged_at="2026-09-01T00:00:00Z", updated_at="2026-09-01T00:00:00Z")
            for i in range(100)
        ],
        2: [
            # PR 101 shifted across the page boundary due to a concurrent update.
            _raw_pr(101, merged_at="2026-09-01T00:00:00Z", updated_at="2026-09-01T00:00:00Z"),
            _raw_pr(100, merged_at="2026-08-20T00:00:00Z", updated_at="2026-08-20T00:00:00Z"),
            _raw_pr(99, merged_at="2026-07-01T00:00:00Z", updated_at="2026-07-01T00:00:00Z"),
        ],
    }

    def fake_gh_json(*args, **_kw):
        page = int(parse_qs(urlsplit(args[1]).query)["page"][0])
        return pages[page]

    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    rows = corpus.merged_prs("quadseven/x", since="2026-08-01")
    numbers = [row["number"] for row in rows]
    assert len(numbers) == 101
    assert len(set(numbers)) == 101
    assert numbers.count(101) == 1
    assert 100 in numbers
    assert 99 not in numbers


def test_merged_prs_filters_old_commented_and_unmerged_prs_without_premature_stop(monkeypatch):
    page1 = [
        _raw_pr(300 - i, merged_at="2026-09-05T00:00:00Z", updated_at="2026-09-05T00:00:00Z")
        for i in range(98)
    ] + [
        # Old PR merged before `since`, but recently commented on (updated_at >= since).
        _raw_pr(50, merged_at="2026-01-10T00:00:00Z", updated_at="2026-09-10T00:00:00Z"),
        # Closed unmerged PR with recent update.
        _raw_pr(51, merged_at=None, updated_at="2026-09-02T00:00:00Z"),
    ]
    page2 = [
        _raw_pr(500, merged_at="2026-08-10T00:00:00Z", updated_at="2026-08-10T00:00:00Z"),
        _raw_pr(501, merged_at="2026-07-10T00:00:00Z", updated_at="2026-07-10T00:00:00Z"),
    ]
    requested_pages: list[int] = []

    def fake_gh_json(*args, **_kw):
        page = int(parse_qs(urlsplit(args[1]).query)["page"][0])
        requested_pages.append(page)
        return {1: page1, 2: page2}[page]

    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    rows = corpus.merged_prs("quadseven/x", since="2026-08-01")
    numbers = {row["number"] for row in rows}
    assert requested_pages == [1, 2]
    assert 50 not in numbers
    assert 51 not in numbers
    assert 500 in numbers
    assert 501 not in numbers
    assert len(rows) == 99


def test_merged_prs_handles_missing_updated_at(monkeypatch):
    page1 = [_raw_pr(200 - i, merged_at="2026-09-01T00:00:00Z", omit_updated_at=True) for i in range(90)] + [
        _raw_pr(110 - i, merged_at="2026-07-01T00:00:00Z", omit_updated_at=True) for i in range(10)
    ]
    page2 = [_raw_pr(90 - i, merged_at="2026-08-15T00:00:00Z", omit_updated_at=True) for i in range(5)]
    requested_pages: list[int] = []

    def fake_gh_json(*args, **_kw):
        page = int(parse_qs(urlsplit(args[1]).query)["page"][0])
        requested_pages.append(page)
        return {1: page1, 2: page2}[page]

    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    rows = corpus.merged_prs("quadseven/x", since="2026-08-01")
    assert requested_pages == [1, 2]
    assert len(rows) == 95
    assert all(row["mergedAt"] >= "2026-08-01" for row in rows)


def test_bounded_merged_prs_matches_unbounded_control_pool_and_suggest_controls(tmp_path, monkeypatch):
    after, before = "2026-08-01", "2026-10-01"
    all_raw: list[dict] = [
        # Post-window fix referencing in-window PR 250.
        _raw_pr(
            350,
            title="fix: patch regression",
            body="This regressed in #" + "250 after deploy.",
            merged_at="2026-10-15T00:00:00Z",
            updated_at="2026-10-15T00:00:00Z",
        ),
        # Old PR with recent comment.
        _raw_pr(
            12,
            title="Old commented change",
            merged_at="2026-03-01T00:00:00Z",
            updated_at="2026-09-20T00:00:00Z",
        ),
        # Closed unmerged PR.
        _raw_pr(349, title="Abandoned", merged_at=None, updated_at="2026-09-18T00:00:00Z"),
    ]
    # In-window PRs (mix of code and docs) across page 1 and early page 2.
    for num in range(348, 228, -1):
        title = f"docs: notes {num}" if num % 5 == 0 else f"Feature {num}"
        ts = "2026-09-05T00:00:00Z" if num >= 250 else "2026-08-15T00:00:00Z"
        all_raw.append(_raw_pr(num, title=title, merged_at=ts, updated_at=ts))
    # Pre-window historical PRs filling the rest of page 2 plus pages 3 and 4.
    for num in range(228, 12, -1):
        all_raw.append(
            _raw_pr(
                num,
                title=f"Historical {num}",
                merged_at="2026-05-01T00:00:00Z",
                updated_at="2026-05-01T00:00:00Z",
            )
        )

    bounded_pages: list[int] = []

    def fake_gh(*args, **_kw):
        assert "--paginate" in args
        lines = [
            json.dumps(
                {
                    "number": r["number"],
                    "title": r["title"],
                    "body": r["body"],
                    "mergedAt": r["merged_at"],
                }
            )
            for r in all_raw
            if r.get("merged_at")
        ]
        return "\n".join(lines) + "\n"

    def fake_gh_json(*args, **_kw):
        endpoint = args[1]
        if "/pulls?" in endpoint:
            page = int(parse_qs(urlsplit(endpoint).query)["page"][0])
            bounded_pages.append(page)
            start = (page - 1) * 100
            return all_raw[start : start + 100]
        if "check-runs" in endpoint:
            return {"total_count": 1}
        number = int(endpoint.rsplit("/", 1)[1])
        return _pr_payload(number, additions=60, deletions=10, files=2)

    monkeypatch.setattr(corpus, "gh", fake_gh)
    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    unbounded_prs = corpus.merged_prs("quadseven/x")
    bounded_prs = corpus.merged_prs("quadseven/x", since=after)
    assert bounded_pages == [1, 2]

    unbounded_named = {c["pr"] for c in corpus.find_candidates(unbounded_prs)}
    bounded_named = {c["pr"] for c in corpus.find_candidates(bounded_prs)}
    assert 250 in unbounded_named and 250 in bounded_named
    unbounded_pool = corpus.control_pool(unbounded_prs, after, before, unbounded_named)
    bounded_pool = corpus.control_pool(bounded_prs, after, before, bounded_named)
    assert bounded_pool == unbounded_pool
    assert all(p["number"] != 250 for p in bounded_pool)

    bounded_pages.clear()
    bounded_controls = corpus.suggest_controls(
        "quadseven/x",
        after,
        before,
        5,
        gh_workers=2,
        cache=gh_client.DiskCache(tmp_path / "cache-bounded"),
    )
    assert bounded_pages == [1, 2]

    monkeypatch.setattr(corpus, "merged_prs", lambda repo, **_kw: unbounded_prs)
    unbounded_controls = corpus.suggest_controls(
        "quadseven/x",
        after,
        before,
        5,
        gh_workers=2,
        cache=gh_client.DiskCache(tmp_path / "cache-unbounded"),
    )
    assert bounded_controls == unbounded_controls
    assert len(bounded_controls) == 5


def test_digests_cli_generates_checks_and_excludes_private_repos(tmp_path, monkeypatch, capsys):
    cases_path = tmp_path / "cases.json"
    sidecar_path = tmp_path / "corpus.sha256"
    digests_path = tmp_path / "replay_digests.json"
    cache = gh_client.DiskCache(tmp_path / "cache")

    sample_cases = {
        "version": 1,
        "cases": [
            {
                "id": "a-10",
                "repo": "quadseven/a",
                "pr": 10,
                "kind": "clean",
                "base_sha": "1" * 40,
                "head_sha": "2" * 40,
                "merged_at": "2026-09-01T00:00:00Z",
                "defects": [],
            },
            {
                "id": "b-20",
                "repo": "quadseven/b",
                "pr": 20,
                "kind": "clean",
                "base_sha": "3" * 40,
                "head_sha": "4" * 40,
                "merged_at": "2026-09-01T00:00:00Z",
                "defects": [],
            },
        ],
    }
    cases_raw = json.dumps(sample_cases, indent=2) + "\n"
    cases_path.write_text(cases_raw, encoding="utf-8")
    sidecar_raw = f"{corpus.fingerprint(cases_path)}  cases.json\n"
    sidecar_path.write_text(sidecar_raw, encoding="utf-8")

    monkeypatch.setattr(corpus, "CASES", cases_path)
    monkeypatch.setattr(corpus, "SIDECAR", sidecar_path)
    monkeypatch.setattr(corpus, "REPLAY_DIGESTS", digests_path)

    vis = {"quadseven/a": False, "quadseven/b": False}

    def fake_gh(*args, **_kw):
        return _SAMPLE_HEAD_DIFF

    def fake_gh_json(*args, **_kw):
        if args[:2] == ("repo", "view"):
            return {"isPrivate": vis[args[2]]}
        number = int(args[1].rsplit("/", 1)[1])
        return _pr_payload(number)

    monkeypatch.setattr(corpus, "gh", fake_gh)
    monkeypatch.setattr(corpus, "gh_json", fake_gh_json)

    assert corpus.generate_replay_digests(gh_workers=2, cache=cache) == 0
    assert cases_path.read_text(encoding="utf-8") == cases_raw
    assert sidecar_path.read_text(encoding="utf-8") == sidecar_raw
    assert corpus.main(["digests", "--check"]) == 0

    # Corrupting an entry is caught by `digests --check`.
    broken = json.loads(digests_path.read_text(encoding="utf-8"))
    broken["digests"].pop("b-20")
    digests_path.write_text(json.dumps(broken), encoding="utf-8")
    assert corpus.main(["digests", "--check"]) == 1
    assert "b-20" in capsys.readouterr().err

    # Flipping a repo to private fails closed without writing.
    vis["quadseven/b"] = True
    assert corpus.generate_replay_digests(gh_workers=2, cache=cache) == 1
    assert "private repo" in capsys.readouterr().err


# --- README CLI flag and corpus schema sync ----------------------------------

PR_REVIEW_DIR = Path(corpus.__file__).resolve().parent
PR_REVIEW_README = PR_REVIEW_DIR / "README.md"


def _extract_cli_flags_from_source(source: str, filename: str = "<string>") -> set[str]:
    """Extract all option flags from `*.add_argument(...)` calls via AST."""
    tree = ast.parse(source, filename=filename)
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                    flags.add(arg.value)
    return flags


def _str_constant(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _case_keys_from_assign(assign: ast.Assign) -> set[str]:
    """Extract top-level string keys assigned to `case` in a single AST assignment."""
    keys: set[str] = set()
    for target in assign.targets:
        if isinstance(target, ast.Name) and target.id == "case" and isinstance(assign.value, ast.Dict):
            keys.update(name for key in assign.value.keys if (name := _str_constant(key)) is not None)
        elif (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "case"
            and (name := _str_constant(target.slice)) is not None
        ):
            keys.add(name)
    return keys


def _extract_build_case_keys_from_source(source: str, filename: str = "<string>") -> set[str]:
    """Extract top-level string keys assigned to `case` in `build_case` via AST."""
    tree = ast.parse(source, filename=filename)
    keys: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "build_case"):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Assign):
                keys.update(_case_keys_from_assign(inner))
    return keys


def _corpus_table_fields(readme_text: str) -> set[str]:
    """Extract backtick-quoted field names from the markdown table under `## Corpus`."""
    in_corpus = False
    fields: set[str] = set()
    for line in readme_text.splitlines():
        if line.startswith("## "):
            if in_corpus:
                break
            in_corpus = line.strip() == "## Corpus"
            continue
        if in_corpus and line.lstrip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells:
                for token in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)(?:\[\])?`", cells[0]):
                    fields.add(token)
    return fields


def _extract_cli_subcommands_from_source(source: str, filename: str = "<string>") -> set[str]:
    """Extract all subcommand names from `*.add_parser(...)` calls via AST."""
    tree = ast.parse(source, filename=filename)
    subcommands: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_parser"
            and node.args
        ):
            name = _str_constant(node.args[0])
            if name is not None:
                subcommands.add(name)
    return subcommands


def _find_missing_readme_cli_flags(readme_text: str, script_sources: dict[str, str]) -> list[tuple[str, str]]:
    """Return sorted (script_name, flag) pairs present in code but absent from readme_text."""
    missing: list[tuple[str, str]] = []
    for script_name, source in sorted(script_sources.items()):
        for flag in sorted(_extract_cli_flags_from_source(source, filename=script_name)):
            if flag not in readme_text:
                missing.append((script_name, flag))
    return missing


def _find_missing_readme_cli_subcommands(
    readme_text: str, script_sources: dict[str, str]
) -> list[tuple[str, str]]:
    """Return sorted (script_name, subcommand) pairs present in code but absent from readme_text."""
    missing: list[tuple[str, str]] = []
    for script_name, source in sorted(script_sources.items()):
        for subcmd in sorted(_extract_cli_subcommands_from_source(source, filename=script_name)):
            if not re.search(rf"\b{re.escape(script_name)}\s+{re.escape(subcmd)}\b", readme_text):
                missing.append((script_name, subcmd))
    return missing


def _find_missing_readme_corpus_keys(readme_text: str, corpus_keys: set[str]) -> list[str]:
    """Return sorted top-level corpus case keys absent from the `## Corpus` table."""
    documented = _corpus_table_fields(readme_text)
    return sorted(key for key in corpus_keys if key not in documented)


def test_pr_review_readme_documents_all_runner_and_replay_cli_flags():
    readme_text = PR_REVIEW_README.read_text(encoding="utf-8")
    assert readme_text.isascii(), "suites/pr_review/README.md must remain ASCII-only"
    script_sources = {
        name: (PR_REVIEW_DIR / name).read_text(encoding="utf-8")
        for name in ("prr_corpus.py", "prr_runner.py", "prr_replay.py")
    }
    missing = _find_missing_readme_cli_flags(readme_text, script_sources)
    assert missing == [], f"Undocumented pr_review CLI flags: {missing}"
    missing_subcommands = _find_missing_readme_cli_subcommands(readme_text, script_sources)
    assert missing_subcommands == [], f"Undocumented pr_review CLI subcommands: {missing_subcommands}"


def test_pr_review_replay_cache_docs_match_default_cache_path():
    readme_text = PR_REVIEW_README.read_text(encoding="utf-8")
    replay_source = (PR_REVIEW_DIR / "prr_replay.py").read_text(encoding="utf-8")
    assert "--cache .cache/pr_review" not in readme_text
    assert "--cache .cache/pr_review" not in replay_source
    assert "(default `.cache/pr_review`)" not in readme_text
    assert "<repo-root>/.cache/pr_review" in readme_text
    assert "<repo-root>/.cache/pr_review" in replay_source


def test_pr_review_readme_documents_all_public_corpus_case_keys():
    readme_text = PR_REVIEW_README.read_text(encoding="utf-8")
    case_keys = {key for case in CASES for key in case}
    built_keys = _extract_build_case_keys_from_source(
        (PR_REVIEW_DIR / "prr_corpus.py").read_text(encoding="utf-8"),
        filename="prr_corpus.py",
    )
    assert "replay_digests" in built_keys
    missing = _find_missing_readme_corpus_keys(readme_text, case_keys | built_keys)
    assert missing == [], f"Undocumented pr_review corpus keys: {missing}"


def test_pr_review_readme_sync_helpers_catch_synthetic_undocumented_flag_and_key():
    readme_text = PR_REVIEW_README.read_text(encoding="utf-8")
    synthetic_cli = (
        "import argparse\n"
        "ap = argparse.ArgumentParser()\n"
        'sub = ap.add_subparsers(dest="cmd")\n'
        'sub.add_parser("synthetic_subcmd")\n'
        'ap.add_argument("--synthetic-undocumented-flag", action="store_true")\n'
    )
    assert _find_missing_readme_cli_flags(readme_text, {"synthetic.py": synthetic_cli}) == [
        ("synthetic.py", "--synthetic-undocumented-flag")
    ]
    assert _find_missing_readme_cli_subcommands(readme_text, {"synthetic.py": synthetic_cli}) == [
        ("synthetic.py", "synthetic_subcmd")
    ]

    synthetic_corpus = (
        "def build_case(seed):\n"
        '    case = {"id": "x-1"}\n'
        '    case["synthetic_undocumented_key"] = True\n'
        "    return case\n"
    )
    synthetic_keys = _extract_build_case_keys_from_source(synthetic_corpus, filename="synthetic.py")
    assert _find_missing_readme_corpus_keys(readme_text, synthetic_keys) == ["synthetic_undocumented_key"]


def test_gh_wrappers_forward_optional_semaphore(monkeypatch):
    import threading

    seen: list[tuple[str, tuple[str, ...], threading.Semaphore | None]] = []

    def fake_gh(*args, attempts=gh_client.DEFAULT_ATTEMPTS, semaphore=None):
        seen.append(("gh", args, semaphore))
        return "ok"

    def fake_gh_json(*args, attempts=gh_client.DEFAULT_ATTEMPTS, semaphore=None):
        seen.append(("gh_json", args, semaphore))
        return {"ok": True}

    monkeypatch.setattr(gh_client, "gh", fake_gh)
    monkeypatch.setattr(gh_client, "gh_json", fake_gh_json)
    sem = threading.Semaphore(2)

    assert corpus.gh("api", "repos/example/r") == "ok"
    assert corpus.gh("api", "repos/example/r", semaphore=sem) == "ok"
    assert corpus.gh_json("api", "repos/example/r") == {"ok": True}
    assert corpus.gh_json("api", "repos/example/r", semaphore=sem) == {"ok": True}

    assert seen == [
        ("gh", ("api", "repos/example/r"), None),
        ("gh", ("api", "repos/example/r"), sem),
        ("gh_json", ("api", "repos/example/r"), None),
        ("gh_json", ("api", "repos/example/r"), sem),
    ]
