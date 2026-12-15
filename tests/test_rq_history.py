"""Pins how a pr_review case becomes a review_quality historical case."""

import json

import gh_client
import pytest
import replay_digests
import rq_corpus
import rq_history

DIFF = "diff --git a/src/app.py b/src/app.py\n--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n"


def raw(kind="bug", scope="lines"):
    defects = []
    if kind == "bug":
        locs = [{"path": "src/app.py", "start": 1, "end": 3}, {"path": "src/b.py", "start": 9, "end": 9}]
        defects = [{"id": "d1", "scope": scope, "locations": locs}]
    return {"id": "demo-7", "repo": "example/demo", "pr": 7, "kind": kind, "defects": defects}


def test_a_located_bug_keeps_every_range_and_is_not_whole_change():
    case = rq_history.to_case(raw(), DIFF)
    assert case.kind == "historical" and case.has_bug and case.size == rq_history.SIZE
    assert case.locations == (("src/app.py", 1, 3), ("src/b.py", 9, 9))
    assert not case.whole_pr and case.diff == DIFF and case.case_id == "hist-demo-7"


def test_a_reverted_change_is_graded_as_whole_change():
    assert rq_history.to_case(raw(scope="pr"), DIFF).whole_pr


def test_a_clean_control_is_a_clean_case():
    case = rq_history.to_case(raw(kind="clean"), DIFF)
    assert case.kind == "clean" and not case.has_bug and case.locations == ()


def test_historical_cases_come_from_the_frozen_pr_review_corpus():
    seen: list[tuple[str, str, str]] = []

    def fake_fetch(repo: str, base_sha: str, head_sha: str) -> str:
        seen.append((repo, base_sha, head_sha))
        return DIFF

    cases = rq_history.load_cases(fetch=fake_fetch, allow_unverified=True)
    assert len(cases) == 50
    assert sum(c.has_bug for c in cases) == 30
    assert all(c.size == rq_history.SIZE for c in cases)
    assert all(len(base) == 40 and len(head) == 40 for _, base, head in seen)


def test_gh_diff_uses_immutable_compare_endpoint(tmp_path, monkeypatch):
    seen_args: list[tuple[str, ...]] = []

    def fake_gh(*args, **_kw):
        seen_args.append(args)
        return DIFF

    monkeypatch.setattr(gh_client, "gh", fake_gh)
    base, head = "a" * 40, "b" * 40
    got = rq_history.gh_diff("quadseven/x", base, head, cache=gh_client.DiskCache(tmp_path))
    assert got == DIFF
    assert seen_args == [
        ("api", f"repos/quadseven/x/compare/{base}...{head}", "-H", "Accept: application/vnd.github.diff")
    ]


def test_load_cases_verifies_diff_digests_by_default_and_fails_closed():
    raw_cases = json.loads(rq_history.CASES.read_text(encoding="utf-8"))["cases"]
    pinned = {
        c["id"]: {"diff_sha256": replay_digests.diff_digest(DIFF), "pr_text_sha256": "0" * 64}
        for c in raw_cases
    }
    cases = rq_history.load_cases(fetch=lambda repo, base, head: DIFF, digests=pinned)
    assert len(cases) == 50

    # Missing digest entry fails closed before fetching.
    incomplete = dict(pinned)
    incomplete.pop(raw_cases[0]["id"])
    fetched = False

    def fail_if_called(repo: str, base: str, head: str) -> str:
        nonlocal fetched
        fetched = True
        return DIFF

    with pytest.raises(rq_history.ReplayDigestError, match="missing replay digest"):
        rq_history.load_cases(fetch=fail_if_called, digests=incomplete)
    assert not fetched

    # Mismatched diff digest fails closed.
    drifted = dict(pinned)
    drifted[raw_cases[0]["id"]] = {"diff_sha256": "f" * 64, "pr_text_sha256": "0" * 64}
    with pytest.raises(rq_history.ReplayDigestError, match="input drift"):
        rq_history.load_cases(fetch=lambda repo, base, head: DIFF, digests=drifted)


def test_load_cases_missing_sidecar_fails_closed_unless_allow_unverified(tmp_path, monkeypatch):
    monkeypatch.setattr(rq_history, "DIGESTS_SIDECAR", tmp_path / "missing.json")
    with pytest.raises(rq_history.ReplayDigestError, match="cannot read replay digests sidecar"):
        rq_history.load_cases(fetch=lambda repo, base, head: DIFF)

    cases = rq_history.load_cases(fetch=lambda repo, base, head: DIFF, allow_unverified=True)
    assert len(cases) == 50


def test_cli_parses_allow_unverified_flag(monkeypatch):
    seen: dict = {}

    def fake_load_cases(**kw):
        seen.update(kw)
        return []

    monkeypatch.setattr(rq_history, "load_cases", fake_load_cases)
    assert rq_history.main(["--allow-unverified", "--gh-workers", "2", "--no-cache"]) == 0
    assert seen["allow_unverified"] is True
    assert seen["gh_workers"] == 2
    assert seen["no_cache"] is True


def test_synthetic_cases_stay_single_location():
    case = rq_corpus.build_case("off_by_one", "10k")
    assert case.locations == () and not case.whole_pr
