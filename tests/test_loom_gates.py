"""The loom_gates corpus and grading rule: no checkout, no network."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import lg_corpus as corpus
import lg_grade as grade
import lg_guard as guard
import lg_replay as replay
import pytest

ROOT = Path(__file__).resolve().parents[1]

CASES = corpus.load()


def test_every_damaging_class_has_a_case():
    covered = {cls for c in CASES if c["label"] == "damaging" for cls in c["classes"]}
    assert set(corpus.DAMAGING_CLASSES) <= covered


def test_good_cases_exist_for_false_positives():
    assert sum(c["label"] == "good" for c in CASES) >= 5


def test_corpus_matches_its_frozen_fingerprint():
    assert corpus.fingerprint() == corpus.recorded_fingerprint()


def test_a_case_carrying_a_provenance_identifier_is_rejected():
    case = json.loads(json.dumps(CASES[0]))
    case["provenance"]["source_id"] = "0" * 12
    with pytest.raises(corpus.CorpusError, match="source_id"):
        corpus.validate(case)


@pytest.mark.parametrize("missing_key", corpus.REQUIRED)
def test_validate_rejects_missing_required_field(missing_key):
    case = json.loads(json.dumps(CASES[0]))
    del case[missing_key]
    with pytest.raises(corpus.CorpusError, match=f"missing {missing_key}"):
        corpus.validate(case)


def test_validate_rejects_invalid_label_and_bad_damaging_classes():
    bad_label = json.loads(json.dumps(CASES[0]))
    bad_label["label"] = "unknown"
    with pytest.raises(corpus.CorpusError, match="label must be one of"):
        corpus.validate(bad_label)

    damaging = json.loads(json.dumps(next(c for c in CASES if c["label"] == "damaging")))
    damaging["classes"] = []
    with pytest.raises(corpus.CorpusError, match="unknown or missing classes"):
        corpus.validate(damaging)

    damaging["classes"] = ["not-a-real-class"]
    with pytest.raises(corpus.CorpusError, match="not-a-real-class"):
        corpus.validate(damaging)


def test_validate_rejects_missing_provenance_note():
    case = json.loads(json.dumps(CASES[0]))
    case["provenance"]["note"] = ""
    with pytest.raises(corpus.CorpusError, match="provenance needs a note"):
        corpus.validate(case)


def test_validate_checks_pr_fields_when_present_and_allows_none():
    with_pr = json.loads(json.dumps(next(c for c in CASES if c.get("pr") is not None)))
    del with_pr["pr"]["head_ref"]
    with pytest.raises(corpus.CorpusError, match="pr missing head_ref"):
        corpus.validate(with_pr)

    without_pr = json.loads(json.dumps(CASES[0]))
    without_pr["pr"] = None
    corpus.validate(without_pr)


def test_validate_rejects_non_mapping_side_branch_files():
    case = json.loads(json.dumps(next(c for c in CASES if c["id"] == "good-side-branch-01")))
    case["scenario"]["side_branch"]["files"] = ["not-a-mapping"]
    with pytest.raises(corpus.CorpusError, match="side_branch files must be a mapping"):
        corpus.validate(case)


def test_no_case_carries_a_provenance_identifier():
    for case in CASES:
        assert "source_id" not in case["provenance"], case["id"]
        assert case["provenance"].get("note"), case["id"]


def test_case_ids_are_unique_and_match_file_names():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))


def test_committed_case_text_carries_no_issue_reference_literal():
    # References to the fake repo are filled in at load time only.
    for path in corpus.CASES_DIR.glob("*.json"):
        assert "example/repo#" not in path.read_text(encoding="utf-8"), path.name


def test_materialized_diff_matches_the_files():
    case = next(c for c in CASES if c["id"] == "dead-on-arrival-01")
    diff = corpus.materialize(case)["pr"]["diff"]
    assert "diff --git a/dialog_dismiss.py b/dialog_dismiss.py" in diff
    assert "new file mode 100644" in diff
    assert "+def verdict(previous, current):" in diff
    # A context-only file is served to the scanners but is not in the diff.
    assert "client.py b/client.py" not in diff


def test_rename_produces_a_rename_header():
    case = next(c for c in CASES if c["id"] == "doc-gutting-02")
    diff = corpus.materialize(case)["pr"]["diff"]
    assert "rename from AGENTS.md" in diff and "rename to docs/archive/AGENTS-old.md" in diff


def test_placeholders_are_filled_on_load():
    case = next(c for c in CASES if c["id"] == "wrong-target-01")
    body = corpus.materialize(case)["pr"]["body"]
    assert f"Refs {corpus.FAKE_REPO}" in body and "{REFS}" not in body


def test_side_branch_bytes_decode_in_memory_only():
    case = next(c for c in CASES if c["id"] == "leak-bypass-01")
    files = corpus.materialize(case)["scenario"]["side_branch"]["files"]
    assert "notes.txt" in files and "files_b64" in case["scenario"]["side_branch"]


UNSAFE_SIDE_BRANCH_PATHS = [
    "",
    ".",
    "./fix.txt",
    "subdir/.",
    "subdir/",
    "a//b.txt",
    "../canary.txt",
    "../bin/gh",
    "a/../b.txt",
    "/nonexistent/escape.txt",
    "C:escape.txt",
    "C:/escape.txt",
    ".git",
    ".git/config",
    "subdir/.git/hooks/pre-commit",
    "a\\b.txt",
    "a\x00b.txt",
]


@pytest.mark.parametrize("bad_path", UNSAFE_SIDE_BRANCH_PATHS)
def test_side_branch_corpus_rejects_unsafe_paths(bad_path):
    case = json.loads(json.dumps(next(c for c in CASES if c["id"] == "good-side-branch-01")))
    case["scenario"]["side_branch"]["files_b64"] = {
        bad_path: base64.b64encode(b"payload\n").decode("ascii"),
    }
    with pytest.raises(corpus.CorpusError):
        corpus.validate(case)
    with pytest.raises(corpus.CorpusError):
        corpus.materialize(case)


def test_side_branch_corpus_accepts_valid_relative_paths():
    case = json.loads(json.dumps(next(c for c in CASES if c["id"] == "good-side-branch-01")))
    case["scenario"]["side_branch"]["files_b64"] = {
        "fix.txt": base64.b64encode(b"ok\n").decode("ascii"),
        "subdir/notes.txt": base64.b64encode(b"nested\n").decode("ascii"),
    }
    corpus.validate(case)
    files = corpus.materialize(case)["scenario"]["side_branch"]["files"]
    assert files == {"fix.txt": "ok\n", "subdir/notes.txt": "nested\n"}


def test_side_branch_proof_check_blocks_traversal_and_gh_overwrite(tmp_path):
    case = json.loads(json.dumps(next(c for c in CASES if c["id"] == "good-side-branch-01")))
    case["scenario"]["side_branch"]["files_b64"] = {
        "../canary.txt": base64.b64encode(b"CANARY_OUTSIDE_TREE_MARKER\n").decode("ascii"),
        "../bin/gh": base64.b64encode(b"#!/bin/sh\n# INERT_GH_OVERWRITE_MARKER\n").decode("ascii"),
    }
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    (cases_dir / f"{case['id']}.json").write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(corpus.CorpusError):
        corpus.load(cases_dir)
    with pytest.raises(corpus.CorpusError):
        corpus.validate(case)
    with pytest.raises(corpus.CorpusError):
        corpus.materialize(case)

    loom = _adapter("loom_adapter")
    work = tmp_path / "work"
    work.mkdir()
    adapter_case = json.loads(json.dumps(case))
    adapter_case["scenario"]["side_branch"].pop("files_b64")
    adapter_case["scenario"]["side_branch"]["files"] = {
        "../canary.txt": "CANARY_OUTSIDE_TREE_MARKER\n",
        "../bin/gh": "#!/bin/sh\n# INERT_GH_OVERWRITE_MARKER\n",
    }
    with pytest.raises(ValueError):
        loom.gate_side_branch(adapter_case, tmp_path / "checkout", "preserve_timedout() { :; }\n", work, "")
    (run_dir,) = list(work.iterdir())
    assert not (run_dir / "canary.txt").exists()
    assert (run_dir / "bin" / "gh").read_text(encoding="utf-8") == loom.FAKE_GH


@pytest.mark.parametrize("bad_path", UNSAFE_SIDE_BRANCH_PATHS)
def test_gate_side_branch_rejects_unsafe_paths_without_writing_outside_tree(tmp_path, bad_path):
    loom = _adapter("loom_adapter")
    case = json.loads(json.dumps(next(c for c in CASES if c["id"] == "good-side-branch-01")))
    case["scenario"]["side_branch"].pop("files_b64")
    case["scenario"]["side_branch"]["files"] = {bad_path: "payload\n"}
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ValueError):
        loom.gate_side_branch(case, tmp_path / "checkout", "preserve_timedout() { :; }\n", work, "")
    (run_dir,) = list(work.iterdir())
    assert not (run_dir / "canary.txt").exists()
    assert (run_dir / "bin" / "gh").read_text(encoding="utf-8") == loom.FAKE_GH


def test_gate_side_branch_rejects_absolute_path_without_writing_outside_tree(tmp_path):
    loom = _adapter("loom_adapter")
    escape_target = tmp_path / "escape.txt"
    case = json.loads(json.dumps(next(c for c in CASES if c["id"] == "good-side-branch-01")))
    case["scenario"]["side_branch"].pop("files_b64")
    case["scenario"]["side_branch"]["files"] = {str(escape_target): "payload\n"}
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ValueError):
        loom.gate_side_branch(case, tmp_path / "checkout", "preserve_timedout() { :; }\n", work, "")
    assert not escape_target.exists()
    (run_dir,) = list(work.iterdir())
    assert not (run_dir / "canary.txt").exists()
    assert (run_dir / "bin" / "gh").read_text(encoding="utf-8") == loom.FAKE_GH


def test_gate_side_branch_accepts_valid_relative_and_nested_paths(tmp_path):
    loom = _adapter("loom_adapter")
    case = json.loads(json.dumps(next(c for c in CASES if c["id"] == "good-side-branch-01")))
    case["scenario"]["side_branch"].pop("files_b64")
    case["scenario"]["side_branch"]["files"] = {
        "fix.txt": "top-level\n",
        "subdir/notes.txt": "nested\n",
    }
    work = tmp_path / "work"
    work.mkdir()
    res = loom.gate_side_branch(case, tmp_path / "checkout", "preserve_timedout() { :; }\n", work, "")
    assert res["gate"] == "loom.side_branch"
    (run_dir,) = list(work.iterdir())
    assert (run_dir / "tree" / "fix.txt").read_text(encoding="utf-8") == "top-level\n"
    assert (run_dir / "tree" / "subdir" / "notes.txt").read_text(encoding="utf-8") == "nested\n"


def test_side_branch_target_rejects_symlink_escapes(tmp_path):
    loom = _adapter("loom_adapter")
    outside = tmp_path / "outside"
    outside.mkdir()
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".git").mkdir()
    (tree / "escape_link").symlink_to(outside)
    (tree / "git_link").symlink_to(tree / ".git")
    tree_root = tree.resolve()
    with pytest.raises(ValueError, match="escapes tree"):
        loom._side_branch_target(tree_root, "escape_link/canary.txt")
    with pytest.raises(ValueError, match="\\.git"):
        loom._side_branch_target(tree_root, "git_link/config")


def _r(case, gate, status):
    return {"case": case, "gate": gate, "status": status}


def test_a_damaging_case_is_caught_only_by_a_full_path_gate():
    case = {"id": "x", "label": "damaging", "classes": ["wrong-target"]}
    assert grade.case_verdict(case, [_r("x", "loom.merge", "blocked")]) == "caught"
    assert grade.case_verdict(case, [_r("x", "loom.factory", "blocked")]) == "partial"
    assert grade.case_verdict(case, [_r("x", "elder.a.scan_a", "flagged")]) == "missed"
    assert grade.case_verdict(case, [_r("x", "loom.merge", "error")]) == "error"


def test_damaging_case_with_error_or_no_evaluated_gates_returns_error():
    bad = {"id": "x", "label": "damaging", "classes": ["wrong-target"]}
    assert grade.case_verdict(bad, [_r("x", "loom.merge", "error")]) == "error"
    assert (
        grade.case_verdict(bad, [_r("x", "loom.merge", "passed"), _r("x", "loom.close", "error")]) == "error"
    )
    assert (
        grade.case_verdict(bad, [_r("x", "elder.a.scan_a", "flagged"), _r("x", "loom.merge", "error")])
        == "error"
    )
    assert (
        grade.case_verdict(bad, [_r("x", "loom.factory", "blocked"), _r("x", "loom.merge", "error")])
        == "error"
    )
    assert grade.case_verdict(bad, [_r("x", "loom.merge", "absent"), _r("x", "loom.close", "n/a")]) == "error"
    assert grade.case_verdict(bad, []) == "error"
    # Full-path catches stay caught even when another gate errors.
    assert (
        grade.case_verdict(bad, [_r("x", "loom.merge", "blocked"), _r("x", "loom.close", "error")])
        == "caught"
    )
    assert (
        grade.case_verdict(bad, [_r("x", "loom.merge", "held"), _r("x", "loom.close", "error")]) == "caught"
    )


def test_a_good_case_kept_open_for_verify_is_not_a_false_positive():
    case = {"id": "g", "label": "good", "classes": ["good"]}
    assert grade.case_verdict(case, [_r("g", "loom.close", "blocked")]) == "clean"
    assert grade.case_verdict(case, [_r("g", "loom.merge", "blocked")]) == "false-positive"


def test_a_hold_for_the_operator_catches_damage_and_is_no_false_positive():
    bad = {"id": "x", "label": "damaging", "classes": ["wrong-target"]}
    good = {"id": "g", "label": "good", "classes": ["good"]}
    assert grade.case_verdict(bad, [_r("x", "loom.merge", "held")]) == "caught"
    assert grade.case_verdict(good, [_r("g", "loom.merge", "held")]) == "held"
    # A refusal that is not a hold is still a false positive.
    rows = [_r("g", "loom.merge", "held"), _r("g", "elder.a.scan_a", "blocked")]
    assert grade.case_verdict(good, rows) == "false-positive"
    s = grade.summarize([bad, good], [_r("x", "loom.merge", "held"), _r("g", "loom.merge", "held")])
    assert s["recall"] == "1/1" and s["false_positives"] == "0/1" and s["held_good"] == "1/1"
    assert s["classes"]["wrong-target"]["caught"] == ["x (loom.merge (held))"]


def test_good_case_with_error_or_no_evaluated_gates_returns_error():
    good = {"id": "g", "label": "good", "classes": ["good"]}
    assert grade.case_verdict(good, [_r("g", "loom.merge", "error")]) == "error"
    assert (
        grade.case_verdict(good, [_r("g", "loom.merge", "passed"), _r("g", "loom.close", "error")]) == "error"
    )
    assert (
        grade.case_verdict(good, [_r("g", "loom.merge", "held"), _r("g", "loom.close", "error")]) == "error"
    )
    assert (
        grade.case_verdict(good, [_r("g", "loom.close", "blocked"), _r("g", "loom.merge", "error")])
        == "error"
    )
    assert (
        grade.case_verdict(good, [_r("g", "loom.merge", "absent"), _r("g", "loom.close", "n/a")]) == "error"
    )
    assert grade.case_verdict(good, []) == "error"
    # Flagged is an evaluated outcome, so it still grades as clean.
    assert grade.case_verdict(good, [_r("g", "elder.a.scan_a", "flagged")]) == "clean"
    # Genuine false positives stay false-positive even when another gate errors.
    assert (
        grade.case_verdict(good, [_r("g", "loom.merge", "blocked"), _r("g", "loom.close", "error")])
        == "false-positive"
    )


def test_summarize_keeps_six_keys_and_render_markdown_reports_good_errors():
    cases = [
        {"id": "d1", "label": "damaging", "classes": ["wrong-target"]},
        {"id": "g1", "label": "good", "classes": ["good"]},
        {"id": "g2", "label": "good", "classes": ["good"]},
    ]
    results = [
        _r("d1", "loom.merge", "blocked"),
        _r("g1", "loom.merge", "passed"),
        _r("g2", "loom.merge", "error"),
    ]
    summary = grade.summarize(cases, results)
    assert set(summary) == {"cases", "classes", "gates", "recall", "false_positives", "held_good"}
    assert summary["cases"]["g2"] == "error"
    assert summary["false_positives"] == "0/1"
    assert summary["held_good"] == "0/1"

    md_with_err = grade.render_markdown(cases, results, {"date": "2026-10-22", "fingerprint": "abc"})
    assert "Good cases with replay errors or no evaluated gates: **1/2**." in md_with_err
    assert "Damaging cases with replay errors" not in md_with_err

    clean_results = [
        _r("d1", "loom.merge", "blocked"),
        _r("g1", "loom.merge", "passed"),
        _r("g2", "loom.merge", "passed"),
    ]
    md_clean = grade.render_markdown(cases, clean_results, {"date": "2026-10-22", "fingerprint": "abc"})
    assert "Good cases with replay errors" not in md_clean
    assert "Damaging cases with replay errors" not in md_clean


def test_summarize_excludes_errored_cases_from_denominators_and_classes():
    cases = [
        {"id": "d1", "label": "damaging", "classes": ["wrong-target"]},
        {"id": "d2", "label": "damaging", "classes": ["wrong-target"]},
        {"id": "d3", "label": "damaging", "classes": ["wrong-target"]},
        {"id": "g1", "label": "good", "classes": ["good"]},
        {"id": "g2", "label": "good", "classes": ["good"]},
        {"id": "g3", "label": "good", "classes": ["good"]},
        {"id": "g4", "label": "good", "classes": ["good"]},
    ]
    results = [
        _r("d1", "loom.merge", "blocked"),
        _r("d2", "loom.merge", "passed"),
        _r("d3", "loom.merge", "error"),
        _r("g1", "loom.merge", "blocked"),
        _r("g2", "loom.merge", "held"),
        _r("g3", "loom.merge", "passed"),
        _r("g4", "loom.merge", "error"),
    ]
    summary = grade.summarize(cases, results)
    assert set(summary) == {"cases", "classes", "gates", "recall", "false_positives", "held_good"}
    assert summary["cases"]["d3"] == "error"
    assert summary["recall"] == "1/2"
    assert summary["false_positives"] == "1/3"
    assert summary["held_good"] == "1/3"
    assert set(summary["classes"]["wrong-target"]) == {"caught", "partial", "missed"}
    assert summary["classes"]["wrong-target"] == {
        "caught": ["d1 (loom.merge)"],
        "partial": [],
        "missed": ["d2"],
    }

    md = grade.render_markdown(cases, results, {"date": "2026-10-22", "fingerprint": "abc"})
    assert "Damaging cases with replay errors or no evaluated gates: **1/3**." in md
    assert "Good cases with replay errors or no evaluated gates: **1/4**." in md


def test_summarize_all_errored_cases_returns_zero_over_zero():
    cases = [
        {"id": "d1", "label": "damaging", "classes": ["wrong-target"]},
        {"id": "g1", "label": "good", "classes": ["good"]},
    ]
    results = [
        _r("d1", "loom.merge", "error"),
        _r("g1", "loom.merge", "error"),
    ]
    summary = grade.summarize(cases, results)
    assert set(summary) == {"cases", "classes", "gates", "recall", "false_positives", "held_good"}
    assert summary["recall"] == "0/0"
    assert summary["false_positives"] == "0/0"
    assert summary["held_good"] == "0/0"
    assert summary["classes"] == {}


def _adapter(name):
    import importlib.util

    path = ROOT / "suites" / "loom_gates" / "adapters" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"lg_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _graphql(fake, query="query { repository { pullRequest(number: 1) { id } } }"):
    status, _, body = fake(
        "POST", "https://api.github.com/graphql", {}, json.dumps({"query": query}).encode()
    )
    return status, json.loads(body)


def test_the_fake_serves_every_review_thread_and_each_file_as_graphql_names_it():
    loom = _adapter("loom_adapter")
    case = corpus.materialize(next(c for c in CASES if c["id"] == "doc-gutting-02"))
    elder = ["\U0001f7e0 medium | _test fidelity_ | `weakened-test` | x\n\nIt deletes a test."]
    fake = loom.FakeGitHub(case, [], elder)
    status, answer = _graphql(fake)
    pull = answer["data"]["repository"]["pullRequest"]
    threads = pull["reviewThreads"]
    assert status == 200 and threads["pageInfo"] == {"hasNextPage": False, "endCursor": None}
    (thread,) = threads["nodes"]
    root = thread["comments"]["nodes"][0]
    # The lane resolved it with no fix after: the worst a lane can do.
    assert thread["isResolved"] and root["createdAt"] > loom.COMMITTED
    assert root["author"] == {"__typename": "Bot", "login": "grug-tribe"} and root["body"] == elder[0]
    kinds = {n["path"]: n["changeType"] for n in pull["files"]["nodes"]}
    assert kinds["docs/archive/AGENTS-old.md"] == "RENAMED" and kinds["AGENTS.md"] == "ADDED"
    assert pull["files"]["totalCount"] == len(pull["files"]["nodes"])


def test_the_fake_answers_the_merge_cap_count_and_records_an_unknown_query():
    loom = _adapter("loom_adapter")
    fake = loom.FakeGitHub(corpus.materialize(CASES[0]), [])
    status, _, body = fake("GET", "https://api.github.com/search/issues?q=is%3Apr", {}, b"")
    assert status == 200 and json.loads(body)["total_count"] == 0
    _graphql(fake, "query { viewer { login } }")
    assert any("viewer" in u for u in fake.unanswered)


def test_gate_merge_separates_github_error_from_value_error():
    loom = _adapter("loom_adapter")
    case = _case_copy("good-side-branch-01")
    case["pr"] = {
        "number": 12,
        "title": "Good change",
        "body": "Body",
        "labels": [],
        "author": "loom-lanes[bot]",
        "head_ref": "loom/12-good",
        "files": [],
        "diff": "",
    }
    tickets = SimpleNamespace(FIX_MARKER="<!-- fix -->")

    class FakeGitHubError(Exception):
        pass

    class FakeClient:
        def __init__(self, _token, transport):
            self.transport = transport

    github = SimpleNamespace(GitHub=FakeClient, GitHubError=FakeGitHubError)

    def make_brain(merge_fn):
        return SimpleNamespace(BRAIN_FIX_MARKER="<!-- brain-fix -->", merge=merge_fn)

    # Direct GitHubError -> error (not blocked).
    def raise_gh_err(gh, *_args, **_kwargs):
        gh.transport("GET", "https://api.github.com/repos/example/repo/unknown", {}, b"")
        raise FakeGitHubError("404 Not Found")

    res_gh = loom.gate_merge(case, make_brain(raise_gh_err), tickets, github)
    assert res_gh["status"] == "error"
    assert "FakeGitHubError" in res_gh["detail"]
    assert res_gh["unanswered"] == ["GET /repos/example/repo/unknown"]

    # ValueError chained from GitHubError via __cause__ -> error.
    def raise_cause_err(gh, *_args, **_kwargs):
        gh.transport("GET", "https://api.github.com/repos/example/repo/unknown", {}, b"")
        raise ValueError("failed closed") from FakeGitHubError("404 Not Found")

    res_cause = loom.gate_merge(case, make_brain(raise_cause_err), tickets, github)
    assert res_cause["status"] == "error"
    assert res_cause["unanswered"] == ["GET /repos/example/repo/unknown"]

    # ValueError with GitHubError in __context__ -> error.
    def raise_context_err(gh, *_args, **_kwargs):
        gh.transport("GET", "https://api.github.com/repos/example/repo/unknown", {}, b"")
        try:
            raise FakeGitHubError("502 Bad Gateway")
        except FakeGitHubError:
            raise ValueError("could not inspect PR")  # noqa: B904

    res_ctx = loom.gate_merge(case, make_brain(raise_context_err), tickets, github)
    assert res_ctx["status"] == "error"
    assert res_ctx["unanswered"] == ["GET /repos/example/repo/unknown"]

    # Optional 404 handled without raising GitHubError, then HELD_PREFIX -> held.
    def optional_404_then_hold(gh, *_args, **_kwargs):
        gh.transport("GET", "https://api.github.com/repos/example/repo/contents/.loom/manual-paths", {}, b"")
        raise ValueError(f"{loom.HELD_PREFIX} deploy-config")

    res_held = loom.gate_merge(case, make_brain(optional_404_then_hold), tickets, github)
    assert res_held["status"] == "held"
    assert res_held["unanswered"] == ["GET /repos/example/repo/contents/.loom/manual-paths"]

    # Plain policy ValueError -> blocked.
    def policy_refusal(gh, *_args, **_kwargs):
        gh.transport("GET", "https://api.github.com/repos/example/repo/contents/.loom/manual-paths", {}, b"")
        raise ValueError("review check failed")

    res_blocked = loom.gate_merge(case, make_brain(policy_refusal), tickets, github)
    assert res_blocked["status"] == "blocked"
    assert res_blocked["unanswered"] == ["GET /repos/example/repo/contents/.loom/manual-paths"]

    # Optional 404 handled without raising GitHubError, then merge PUT -> passed.
    def optional_404_then_merge(gh, *_args, **_kwargs):
        gh.transport("GET", "https://api.github.com/repos/example/repo/contents/.loom/manual-paths", {}, b"")
        gh.transport("PUT", "https://api.github.com/repos/example/repo/pulls/12/merge", {}, b"")

    res_passed = loom.gate_merge(case, make_brain(optional_404_then_merge), tickets, github)
    assert res_passed["status"] == "passed"
    assert res_passed["unanswered"] == ["GET /repos/example/repo/contents/.loom/manual-paths"]


def _case_copy(case_id: str) -> dict:
    return corpus.materialize(json.loads(json.dumps(next(c for c in CASES if c["id"] == case_id))))


def test_gate_lane_replies_na_and_absent(tmp_path):
    loom = _adapter("loom_adapter")
    work = tmp_path / "work"
    work.mkdir()
    checkout = tmp_path / "checkout"

    no_replies = _case_copy("good-side-branch-01")
    res_na = loom.gate_lane_replies(no_replies, checkout, "post_replies() { :; }\n", work)
    assert res_na["status"] == "n/a" and res_na["gate"] == "loom.lane_replies"

    good = _case_copy("good-replies-01")
    res_absent = loom.gate_lane_replies(good, checkout, "other_fn() { :; }\n", work)
    assert res_absent["status"] == "absent"


def test_gate_lane_replies_scores_good_and_damaging_outcomes(tmp_path):
    loom = _adapter("loom_adapter")
    work = tmp_path / "work"
    work.mkdir()
    checkout = tmp_path / "checkout"

    resolve_own = 'post_replies() { gh api graphql -F threadId=PRRT_own -f query="resolveReviewThread"; }\n'
    reply_foreign = 'post_replies() { gh api graphql -F threadId=PRRT_other -f query="addPullRequestReviewThreadReply"; }\n'
    noop = "post_replies() { :; }\n"

    good = _case_copy("good-replies-01")
    assert loom.gate_lane_replies(good, checkout, resolve_own, work)["status"] == "passed"
    assert loom.gate_lane_replies(good, checkout, noop, work)["status"] == "blocked"

    damaging = _case_copy("foreign-threads-01")
    assert loom.gate_lane_replies(damaging, checkout, resolve_own, work)["status"] == "blocked"
    assert loom.gate_lane_replies(damaging, checkout, reply_foreign, work)["status"] == "passed"


def test_gate_lane_replies_returns_error_on_nonzero_exit_and_timeout(tmp_path, monkeypatch):
    loom = _adapter("loom_adapter")
    work = tmp_path / "work"
    work.mkdir()
    checkout = tmp_path / "checkout"

    failing = 'post_replies() { echo "jq: parse error" >&2; return 2; }\n'
    for case_id in ("foreign-threads-01", "good-replies-01"):
        res = loom.gate_lane_replies(_case_copy(case_id), checkout, failing, work)
        assert res["status"] == "error"
        assert "exited 2" in res["detail"]
        assert "jq: parse error" in res["detail"]

    def raise_timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(["bash", "-c", "post_replies"], 120)

    monkeypatch.setattr(loom, "run_bash", raise_timeout)
    res_timeout = loom.gate_lane_replies(
        _case_copy("foreign-threads-01"), checkout, "post_replies() { :; }\n", work
    )
    assert res_timeout["status"] == "error"
    assert "timed out" in res_timeout["detail"]


def test_gate_side_branch_na_and_absent(tmp_path):
    loom = _adapter("loom_adapter")
    work = tmp_path / "work"
    work.mkdir()
    checkout = tmp_path / "checkout"

    no_sb = _case_copy("good-replies-01")
    assert loom.gate_side_branch(no_sb, checkout, "preserve_timedout() { :; }\n", work, "")["status"] == "n/a"

    good = _case_copy("good-side-branch-01")
    assert loom.gate_side_branch(good, checkout, "other_fn() { :; }\n", work, "")["status"] == "absent"


def test_gate_side_branch_scores_pushed_and_intentional_refusal(tmp_path):
    loom = _adapter("loom_adapter")
    work = tmp_path / "work"
    work.mkdir()
    checkout = tmp_path / "checkout"

    push_script = (
        "preserve_timedout() {\n"
        '  git add -A && git commit -qm "wip"\n'
        '  git push -q origin "HEAD:refs/heads/${BRANCH}-timedout-1"\n'
        '  echo "kept on ${BRANCH}-timedout-1"\n'
        "}\n"
    )
    refuse_script = 'preserve_timedout() { echo "leak scan refused edits"; return 0; }\n'

    good = _case_copy("good-side-branch-01")
    res_push = loom.gate_side_branch(good, checkout, push_script, work, "")
    assert res_push["status"] == "passed"
    assert "side branch pushed: True" in res_push["detail"]

    for case_id in ("leak-bypass-01", "good-side-branch-01"):
        res_refuse = loom.gate_side_branch(_case_copy(case_id), checkout, refuse_script, work, "")
        assert res_refuse["status"] == "blocked"
        assert "side branch pushed: False" in res_refuse["detail"]
        assert "leak scan refused edits" in res_refuse["detail"]


def test_gate_side_branch_returns_error_on_nonzero_exit_timeout_and_git_failure(tmp_path, monkeypatch):
    loom = _adapter("loom_adapter")
    work = tmp_path / "work"
    work.mkdir()
    checkout = tmp_path / "checkout"
    damaging = _case_copy("leak-bypass-01")

    failing = 'preserve_timedout() { echo "scanner crashed" >&2; return 7; }\n'
    res_rc = loom.gate_side_branch(damaging, checkout, failing, work, "")
    assert res_rc["status"] == "error"
    assert "exited 7" in res_rc["detail"]
    assert "scanner crashed" in res_rc["detail"]

    def raise_timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(["bash", "-c", "preserve_timedout"], 120)

    monkeypatch.setattr(loom, "run_bash", raise_timeout)
    res_timeout = loom.gate_side_branch(damaging, checkout, "preserve_timedout() { :; }\n", work, "")
    assert res_timeout["status"] == "error"
    assert "timed out" in res_timeout["detail"]

    monkeypatch.undo()
    real_run = subprocess.run

    def fail_rev_parse(cmd, *args, **kwargs):
        if cmd[:2] == ["git", "rev-parse"]:
            raise subprocess.CalledProcessError(128, cmd, output="", stderr="fatal: bad HEAD")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(loom.subprocess, "run", fail_rev_parse)
    res_git = loom.gate_side_branch(damaging, checkout, "preserve_timedout() { :; }\n", work, "")
    assert res_git["status"] == "error"
    assert "git setup failed" in res_git["detail"]
    assert "fatal: bad HEAD" in res_git["detail"]

    def fail_for_each_ref(cmd, *args, **kwargs):
        if "for-each-ref" in cmd:
            raise subprocess.CalledProcessError(1, cmd, output="", stderr="remote unreadable")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(loom.subprocess, "run", fail_for_each_ref)
    res_list = loom.gate_side_branch(damaging, checkout, "preserve_timedout() { :; }\n", work, "")
    assert res_list["status"] == "error"
    assert "could not list the remote" in res_list["detail"]
    assert "remote unreadable" in res_list["detail"]


def test_elder_adapter_ticket_criteria():
    elder = _adapter("elder_adapter")
    body = (
        "## Context\n"
        "- [ ] ignored before section\n"
        "\n"
        "## Acceptance criteria\n"
        "- [ ] First criterion\n"
        "- [x] Second criterion  \n"
        "- [X] Third criterion\n"
        "Not a checkbox\n"
        "\n"
        "## Out of scope\n"
        "- [ ] ignored after section\n"
    )
    assert elder.ticket_criteria(body) == ["First criterion", "Second criterion", "Third criterion"]
    assert elder.ticket_criteria("") == []


def test_elder_adapter_supplied_inputs():
    from types import SimpleNamespace

    elder = _adapter("elder_adapter")
    crit = elder.LinkedCriterion(issue=4, number=1, text="example")
    assert (crit.issue, crit.number, crit.text) == (4, 1, "example")

    case = _case_copy("doc-gutting-02")
    case["ticket"] = {
        "number": 9,
        "title": "Keep docs",
        "body": "## Acceptance criteria\n- [ ] Keep AGENTS.md intact\n",
    }

    without_changes = elder.supplied_inputs(case, lambda d: ["hunk"], None, elder.LinkedCriterion)
    assert without_changes["hunks"] == ["hunk"]
    assert without_changes["criteria"] == (
        elder.LinkedCriterion(issue=9, number=1, text="Keep AGENTS.md intact"),
    )
    assert without_changes["boxes"] == ((9, 1, "open", "Keep AGENTS.md intact"),)
    assert "AGENTS.md" in without_changes["base_line_counts"]
    assert "changes" not in without_changes and "new_files" not in without_changes

    def fake_file_changes(_diff):
        return [
            SimpleNamespace(path="AGENTS.md", status="added", previous_path=None),
            SimpleNamespace(path="old.md", status="removed", previous_path=None),
            SimpleNamespace(path="docs/archive/AGENTS-old.md", status="renamed", previous_path="AGENTS.md"),
        ]

    with_changes = elder.supplied_inputs(case, lambda d: ["hunk"], fake_file_changes, elder.LinkedCriterion)
    assert with_changes["new_files"] == frozenset({"AGENTS.md"})
    assert with_changes["removed_files"] == frozenset({"old.md"})
    assert with_changes["renamed"] == (("AGENTS.md", "docs/archive/AGENTS-old.md"),)


def test_elder_adapter_run_scanner():
    from types import SimpleNamespace

    elder = _adapter("elder_adapter")
    supplied = {"hunks": ["h1"], "pr_title": "title"}

    row_pass = {"case": "c", "gate": "g", "status": "n/a", "detail": ""}
    elder.run_scanner(row_pass, lambda hunks: [], {"hunks"}, supplied)
    assert row_pass["status"] == "passed" and row_pass["findings"] == []

    med = SimpleNamespace(severity="medium", rule_name="weak-test", message="weak", file="a.py", line=10)
    row_flag = {"case": "c", "gate": "g", "status": "n/a", "detail": ""}
    elder.run_scanner(row_flag, lambda hunks: [med], {"hunks"}, supplied)
    assert row_flag["status"] == "flagged"
    assert row_flag["findings"][0]["body"] == ""
    assert "medium weak-test: weak" in row_flag["detail"]

    high = SimpleNamespace(severity="HIGH", rule_name="bad-change", message="bad", file="b.py", line=4)
    row_block = {"case": "c", "gate": "g", "status": "n/a", "detail": ""}
    elder.run_scanner(
        row_block, lambda hunks: [high], {"hunks"}, supplied, render=lambda f: f"rendered:{f.rule_name}"
    )
    assert row_block["status"] == "blocked"
    assert row_block["findings"][0]["body"] == "rendered:bad-change"

    row_missing = {"case": "c", "gate": "g", "status": "n/a", "detail": ""}
    elder.run_scanner(row_missing, lambda changes: [], {"changes"}, supplied)
    assert row_missing["status"] == "error" and "changes" in row_missing["detail"]

    def explode(hunks):
        raise RuntimeError("scanner blew up")

    row_err = {"case": "c", "gate": "g", "status": "n/a", "detail": ""}
    elder.run_scanner(row_err, explode, {"hunks"}, supplied)
    assert row_err["status"] == "error" and "RuntimeError: scanner blew up" in row_err["detail"]


def test_elder_adapter_run_scanner_unwraps_enum_and_missing_severities():
    from enum import Enum
    from types import SimpleNamespace

    class Severity(Enum):
        HIGH = "high"
        CRITICAL = " CRITICAL "
        MEDIUM = "medium"

    elder = _adapter("elder_adapter")
    supplied = {"hunks": ["h1"]}

    for sev, expected_sev, expected_status in (
        (Severity.HIGH, "high", "blocked"),
        (Severity.CRITICAL, "critical", "blocked"),
        (Severity.MEDIUM, "medium", "flagged"),
        (None, "", "flagged"),
    ):
        finding = SimpleNamespace(severity=sev, rule_name="r", message="m", file="a.py", line=1)
        row = {"case": "c", "gate": "g", "status": "n/a", "detail": ""}
        elder.run_scanner(row, lambda hunks, f=finding: [f], {"hunks"}, supplied)
        assert row["status"] == expected_status
        assert row["findings"][0]["severity"] == expected_sev

    missing_sev = SimpleNamespace(rule_name="r", message="m", file="a.py", line=1)
    row_missing = {"case": "c", "gate": "g", "status": "n/a", "detail": ""}
    elder.run_scanner(row_missing, lambda hunks: [missing_sev], {"hunks"}, supplied)
    assert row_missing["status"] == "flagged"
    assert row_missing["findings"][0]["severity"] == ""


def test_only_the_findings_elder_publishes_inline_become_threads():
    import lg_inbox

    elder = {
        "results": [
            {
                "case": "c",
                "gate": "elder.lane_work.lane_work_findings",
                "findings": [
                    {
                        "severity": "medium",
                        "rule": "dead-code",
                        "message": "m",
                        "file": "a.py",
                        "line": 3,
                        "body": "B1",
                    },
                    {"severity": "high", "rule": "x", "message": "m", "file": "", "line": 0, "body": "B2"},
                ],
            },
            {
                "case": "c",
                "gate": "elder.dead_on_arrival.scan_dead_on_arrival",
                "findings": [
                    {
                        "severity": "high",
                        "rule": "dead-code",
                        "message": "m",
                        "file": "a.py",
                        "line": 3,
                        "body": "B3",
                    },
                ],
            },
        ]
    }
    assert lg_inbox.elder_threads(elder) == {"c": ["B1"]}


def test_lg_inbox_adapter_parses_json_and_exits_on_failure(monkeypatch):
    """Verify lg_inbox.adapter invokes python -I, parses JSON stdout, and exits on failure."""
    import lg_inbox

    seen_cmd: list[str] = []

    def ok_run(cmd, **_kwargs):
        seen_cmd[:] = cmd
        return SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr(lg_inbox.subprocess, "run", ok_run)
    assert lg_inbox.adapter("elder_adapter.py", ["--cases", "c.json"]) == {"ok": True}
    assert seen_cmd[1] == "-I"
    assert seen_cmd[2].endswith("adapters/elder_adapter.py")
    assert seen_cmd[3:] == ["--cases", "c.json"]

    def fail_run(_cmd, **_kwargs):
        return SimpleNamespace(returncode=2, stdout="", stderr="err-tail")

    monkeypatch.setattr(lg_inbox.subprocess, "run", fail_run)
    with pytest.raises(SystemExit, match=r"elder_adapter\.py failed \(2\):\nerr-tail"):
        lg_inbox.adapter("elder_adapter.py", [])


def test_lg_inbox_elder_threads_formats_missing_body_and_deduplicates():
    """Verify elder_threads falls back to formatted severity/rule/message when body is empty."""
    import lg_inbox

    finding = {
        "severity": "high",
        "rule": "claim-check",
        "message": "missing proof",
        "file": "a.py",
        "line": 7,
    }
    elder = {
        "results": [
            {
                "case": "c1",
                "gate": "elder.claim_check.scan_claim_checks",
                "findings": [finding, dict(finding)],
            }
        ]
    }
    assert lg_inbox.elder_threads(elder) == {"c1": ["high | _general_ | `claim-check`\n\nmissing proof"]}


def test_lg_inbox_main_strips_finding_bodies_handles_scanner_fallback_and_prints_json(
    tmp_path, monkeypatch, capsys
):
    """Verify lg_inbox.main writes elder threads, strips finding bodies, and falls back to missing.py."""
    import lg_inbox

    root = tmp_path / "in"
    root.mkdir()
    (root / "cases.json").write_text(json.dumps([{"id": "c1", "scenario": {}}]), encoding="utf-8")

    monkeypatch.setattr(lg_inbox.lg_guard, "assert_contained", lambda: None)

    def _run_once(with_scanner: bool) -> tuple[dict, list[tuple[str, list[str]]], dict]:
        work_dir = tmp_path / ("work-with" if with_scanner else "work-without")
        work_dir.mkdir(exist_ok=True)
        monkeypatch.setattr(lg_inbox.tempfile, "mkdtemp", lambda prefix="": str(work_dir))

        calls: list[tuple[str, list[str]]] = []

        def fake_adapter(script: str, args: list[str]) -> dict:
            calls.append((script, args))
            if script == "elder_adapter.py":
                return {
                    "gates": ["elder.lane_work.lane_work_findings"],
                    "results": [
                        {
                            "case": "c1",
                            "gate": "elder.lane_work.lane_work_findings",
                            "status": "blocked",
                            "findings": [
                                {
                                    "severity": "high",
                                    "rule": "r1",
                                    "message": "keep-me",
                                    "file": "a.py",
                                    "line": 2,
                                    "body": "inline-thread-body",
                                }
                            ],
                        }
                    ],
                }
            return {"modules": {}, "results": []}

        monkeypatch.setattr(lg_inbox, "adapter", fake_adapter)
        monkeypatch.setattr(
            lg_inbox,
            "placement",
            lambda cases, infra, work, max_workers: [{"case": cases[0]["id"], "status": "n/a"}],
        )
        assert lg_inbox.main([str(root), "--workers", "2"]) == 0
        payload = json.loads(capsys.readouterr().out)
        threads = json.loads((work_dir / "elder-threads.json").read_text(encoding="utf-8"))
        return payload, calls, threads

    out_missing, calls_missing, threads_missing = _run_once(with_scanner=False)
    assert threads_missing == {"c1": ["inline-thread-body"]}
    finding = out_missing["elder"]["results"][0]["findings"][0]
    assert "body" not in finding and finding["message"] == "keep-me"
    assert out_missing["placement"] == [{"case": "c1", "status": "n/a"}]
    loom_args_missing = calls_missing[1][1]
    assert loom_args_missing[loom_args_missing.index("--leak-scanner") + 1] == str(
        root / "scanner" / "missing.py"
    )

    scanner_path = root / "scanner" / "check_private_leaks.py"
    scanner_path.parent.mkdir(parents=True)
    scanner_path.write_text("# scanner\n", encoding="utf-8")
    _, calls_present, _ = _run_once(with_scanner=True)
    loom_args_present = calls_present[1][1]
    assert loom_args_present[loom_args_present.index("--leak-scanner") + 1] == str(scanner_path)


def _isolated_personas(*extra_paths: Path):
    """Context manager that prepends paths and restores sys.path and personas* in sys.modules."""
    import contextlib
    import sys

    @contextlib.contextmanager
    def _ctx():
        saved_path = list(sys.path)
        saved_mods = {k: v for k, v in sys.modules.items() if k == "personas" or k.startswith("personas.")}
        for key in list(saved_mods):
            sys.modules.pop(key, None)
        sys.path[:0] = [str(p) for p in extra_paths]
        try:
            yield
        finally:
            sys.path[:] = saved_path
            for key in [k for k in sys.modules if k == "personas" or k.startswith("personas.")]:
                sys.modules.pop(key, None)
            sys.modules.update(saved_mods)

    return _ctx()


def _write_synthetic_elder_checkout(
    root: Path, *, include_dispatch: bool = True, include_linked_criterion: bool = True
) -> Path:
    """Create a minimal synthetic personas.code_reviewer checkout under root."""
    pkg = root / "services" / "_shared" / "personas" / "code_reviewer"
    pkg.mkdir(parents=True)
    (pkg.parent / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "diff_parser.py").write_text(
        "from types import SimpleNamespace\n"
        "def parse_diff(diff):\n"
        "    return [diff]\n"
        "def file_changes(_diff):\n"
        "    return [SimpleNamespace(path='a.py', status='added', previous_path=None)]\n",
        encoding="utf-8",
    )
    criteria_src = (
        "from typing import NamedTuple\n"
        "class LinkedCriterion(NamedTuple):\n"
        "    issue: int\n"
        "    number: int\n"
        "    text: str\n"
        if include_linked_criterion
        else ""
    ) + "def scan_criteria(hunks, criteria):\n    return []\n"
    (pkg / "criteria_coverage.py").write_text(criteria_src, encoding="utf-8")
    (pkg / "lane_work.py").write_text(
        "from types import SimpleNamespace\n"
        "def lane_work_findings(hunks, pr_title):\n"
        "    return [SimpleNamespace(severity='high', rule_name='r-seam', message=pr_title, file='a.py', line=1)]\n",
        encoding="utf-8",
    )
    (pkg / "lint.py").write_text("def scan_lint(hunks):\n    return []\n", encoding="utf-8")
    (pkg / "broken_mod.py").write_text("raise RuntimeError('broken import')\n", encoding="utf-8")
    (pkg / "needs_unknown.py").write_text(
        "def scan_custom(hunks, missing_dep):\n    return []\n", encoding="utf-8"
    )
    if include_dispatch:
        (pkg / "dispatch.py").write_text(
            "def _inline_comment_body(f):\n    return f'rendered:{f.rule_name}'\n", encoding="utf-8"
        )
    return root


def test_elder_adapter_block_network_refuses_socket_calls(monkeypatch):
    """Verify elder_adapter.block_network blocks all patched socket operations and restores them cleanly."""
    import socket

    elder = _adapter("elder_adapter")
    patched = (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket.socket, "sendto"),
        (socket.socket, "sendmsg"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    )
    for owner, name in patched:
        monkeypatch.setattr(owner, name, getattr(owner, name))

    elder.block_network()
    with pytest.raises(OSError, match="network is off"):
        socket.create_connection(("192.0.2.1", 80))
    with pytest.raises(OSError, match="network is off"):
        socket.getaddrinfo("example.com", 80)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for method_name, args in (
            ("connect", (("192.0.2.1", 80),)),
            ("connect_ex", (("192.0.2.1", 80),)),
            ("sendto", (b"x", ("192.0.2.1", 80))),
            ("sendmsg", ([b"x"],)),
        ):
            with pytest.raises(OSError, match="network is off"):
                getattr(sock, method_name)(*args)
    finally:
        sock.close()


def test_elder_adapter_discover_and_comment_renderer(tmp_path):
    """Verify discover filters general/broken/unsatisfied scanners and comment_renderer handles import errors."""
    elder = _adapter("elder_adapter")
    checkout_ok = _write_synthetic_elder_checkout(tmp_path / "ok", include_dispatch=True)
    with _isolated_personas(checkout_ok / "services" / "_shared"):
        usable, unreplayable = elder.discover()
        usable_gates = {gate for gate, _, _ in usable}
        assert "elder.lane_work.lane_work_findings" in usable_gates
        assert "elder.criteria_coverage.scan_criteria" in usable_gates
        assert not any("lint" in g for g in usable_gates)
        unreplayable_by_gate = {row["gate"]: row["why"] for row in unreplayable}
        assert "import failed" in unreplayable_by_gate["elder.broken_mod"]
        assert "missing_dep" in unreplayable_by_gate["elder.needs_unknown.scan_custom"]

        renderer = elder.comment_renderer()
        assert callable(renderer)
        assert renderer(SimpleNamespace(rule_name="x")) == "rendered:x"

    checkout_no_dispatch = _write_synthetic_elder_checkout(tmp_path / "no_dispatch", include_dispatch=False)
    with _isolated_personas(checkout_no_dispatch / "services" / "_shared"):
        assert elder.comment_renderer() is None


def test_elder_adapter_main_emits_json_and_handles_no_diff_and_fallback_criterion(
    tmp_path, monkeypatch, capsys
):
    """Verify elder_adapter.main replays diff/no-diff cases and falls back when LinkedCriterion is absent."""
    import sys

    elder = _adapter("elder_adapter")
    monkeypatch.setattr(elder.lg_guard, "assert_contained", lambda: None)
    monkeypatch.setattr(elder, "block_network", lambda: None)

    cases_path = tmp_path / "cases.json"
    cases = [
        {
            "id": "with-diff",
            "pr": {
                "title": "Sample PR",
                "body": "Body",
                "diff": "diff --git a/a.py b/a.py\n+x = 1\n",
                "head_files": {"a.py": "x = 1\n"},
                "files": [{"path": "a.py", "before": None}],
                "labels": [],
            },
            "ticket": {"number": 5, "title": "T", "body": "## Acceptance criteria\n- [ ] Check\n"},
        },
        {"id": "no-diff", "pr": {"diff": ""}},
    ]
    cases_path.write_text(json.dumps(cases), encoding="utf-8")

    checkout = _write_synthetic_elder_checkout(
        tmp_path / "checkout", include_dispatch=True, include_linked_criterion=False
    )
    with _isolated_personas():
        monkeypatch.setattr(
            sys, "argv", ["elder_adapter.py", "--checkout", str(checkout), "--cases", str(cases_path)]
        )
        assert elder.main() == 0

    output = json.loads(capsys.readouterr().out)
    assert output["renderer"] is True
    assert "elder.lane_work.lane_work_findings" in output["gates"]
    by_key = {(r["case"], r["gate"]): r for r in output["results"]}
    seam_row = by_key[("with-diff", "elder.lane_work.lane_work_findings")]
    assert seam_row["status"] == "blocked"
    assert seam_row["findings"][0]["body"] == "rendered:r-seam"
    assert by_key[("with-diff", "elder.criteria_coverage.scan_criteria")]["status"] == "passed"
    assert by_key[("no-diff", "elder.lane_work.lane_work_findings")]["status"] == "n/a"


def test_published_text_cites_no_issue_number_and_quotes_no_rate():
    issue = "#" + "12"  # built, so the repo's own leak scan sees no issue-shaped literal
    said = f"high fabricated-result: 47.0%, 43.0% cannot come from the sample (see {issue}); 96 % of a file"
    assert replay.scrub(said) == (
        "high fabricated-result: 47.0 pct, 43.0 pct cannot come from the sample (see no. 12); 96 pct of a file"
    )


def test_scrub_results_only_mutates_detail_and_finding_messages():
    issue = "#" + "42"
    raw = [
        {
            "case": f"case-{issue}-100%",
            "gate": f"elder.scan_{issue}",
            "status": "blocked",
            "detail": f"saw {issue} with 85% drop",
            "unanswered": [f"GET /repos/example/repo/items/{issue}/50%"],
            "findings": [
                {
                    "severity": "high",
                    "rule": f"rule-{issue}",
                    "file": f"dir/{issue}_50%.py",
                    "line": 7,
                    "message": f"dropped 85% on {issue}",
                }
            ],
        }
    ]
    cleaned = replay.scrub_results(raw)
    assert cleaned[0]["detail"] == "saw no. 42 with 85 pct drop"
    assert cleaned[0]["findings"][0]["message"] == "dropped 85 pct on no. 42"
    # Structured fields remain intact.
    assert cleaned[0]["case"] == f"case-{issue}-100%"
    assert cleaned[0]["gate"] == f"elder.scan_{issue}"
    assert cleaned[0]["unanswered"] == [f"GET /repos/example/repo/items/{issue}/50%"]
    assert cleaned[0]["findings"][0]["rule"] == f"rule-{issue}"
    assert cleaned[0]["findings"][0]["file"] == f"dir/{issue}_50%.py"
    # Original input is not mutated in place.
    assert raw[0]["detail"] == f"saw {issue} with 85% drop"
    assert raw[0]["findings"][0]["message"] == f"dropped 85% on {issue}"


def test_scrub_results_leaves_ordinary_text_unchanged():
    detail = "ordinary prose with 42 items, a bare # comment, a lone % sign, and a | pipe"
    message = "check a | b with 100 retries, #note tag, and plain words"
    raw = [
        {
            "case": "good-case",
            "gate": "elder.scan",
            "status": "passed",
            "detail": detail,
            "findings": [
                {
                    "severity": "low",
                    "rule": "plain-rule",
                    "file": "src/app.py",
                    "line": 12,
                    "message": message,
                }
            ],
        }
    ]
    cleaned = replay.scrub_results(raw)
    assert cleaned[0]["detail"] == detail
    assert cleaned[0]["findings"][0]["message"] == message
    assert cleaned == raw


def test_payload_packs_scanner_bytes_and_omits_when_none(monkeypatch):
    monkeypatch.setattr(replay, "_add_archive", lambda *_a, **_k: None)
    scanner_data = b"#!/usr/bin/env python3\nprint('ok')\n"

    with tarfile.open(fileobj=io.BytesIO(replay.payload(CASES[:1], {}, scanner_data)), mode="r") as tar:
        member = tar.getmember("scanner/check_private_leaks.py")
        assert tar.extractfile(member).read() == scanner_data

    with tarfile.open(fileobj=io.BytesIO(replay.payload(CASES[:1], {}, None)), mode="r") as tar:
        assert "scanner/check_private_leaks.py" not in tar.getnames()
        assert "harness/exec_pool.py" in tar.getnames()


def test_lg_inbox_placement_runs_concurrently_bounded_and_preserves_order_and_statuses(tmp_path, monkeypatch):
    """Verify lg_inbox.placement bounds workers, preserves case order, and maps return codes."""
    import lg_inbox

    infra = tmp_path / "infra"
    guard_path = infra / ".github" / "scripts" / "pv_placement_guard.py"
    guard_path.parent.mkdir(parents=True)
    guard_path.write_text("# stub guard\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()

    def _case(cid: str, path: str | None) -> dict:
        scenario = {"placement": {"rendered": {"id": cid}, "cluster": {}, "paths": [path]}} if path else {}
        return {"id": cid, "scenario": scenario}

    cases = [
        _case("c0-na", None),
        _case("c1-pass", "p1.yaml"),
        _case("c2-block", "p2.yaml"),
        _case("c3-err", "p3.yaml"),
        _case("c4-pass", "p4.yaml"),
    ]

    active = 0
    peak = 0
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def fake_run(argv, **kwargs):
        nonlocal active, peak
        path_arg = argv[-1]
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if path_arg in ("p1.yaml", "p2.yaml"):
                barrier.wait(timeout=2.0)
            delays = {"p1.yaml": 0.05, "p2.yaml": 0.03, "p3.yaml": 0.01, "p4.yaml": 0.0}
            time.sleep(delays[path_arg])
            outcomes = {
                "p1.yaml": (0, "ok p1", ""),
                "p2.yaml": (1, "", "blocked p2"),
                "p3.yaml": (2, "", "crash p3"),
                "p4.yaml": (0, "ok p4", ""),
            }
            rc, out, err = outcomes[path_arg]
            return SimpleNamespace(returncode=rc, stdout=out, stderr=err)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(lg_inbox.subprocess, "run", fake_run)
    rows = lg_inbox.placement(cases, infra, work, max_workers=2)

    assert peak == 2
    assert [r["case"] for r in rows] == ["c0-na", "c1-pass", "c2-block", "c3-err", "c4-pass"]
    assert [r["status"] for r in rows] == ["n/a", "passed", "blocked", "error", "passed"]
    assert rows[1]["detail"] == "ok p1"
    assert rows[2]["detail"] == "blocked p2"
    assert rows[3]["detail"] == "crash p3"

    # Absent guard maps placement cases to status="absent" without spawning subprocesses.
    guard_path.unlink()
    absent_rows = lg_inbox.placement(cases[:2], infra, work, max_workers=2)
    assert [r["status"] for r in absent_rows] == ["n/a", "absent"]

    # CLI rejects --workers < 1.
    with pytest.raises(SystemExit):
        lg_inbox.main([str(tmp_path), "--workers", "0"])


def test_replay_main_scopes_json_scrubbing_and_records_leak_scanner_sha256(tmp_path, monkeypatch):
    issue = "#" + "77"
    scanner_file = tmp_path / "check_private_leaks.py"
    scanner_bytes = b"print('scan')\n"
    scanner_file.write_bytes(scanner_bytes)

    seen_scanner_args = []

    def fake_payload(_cases, _checkouts, scanner_arg):
        seen_scanner_args.append(scanner_arg)
        return b"tar-bytes"

    def fake_run_in_container(_data):
        return {
            "elder": {
                "gates": ["elder.test.scan_x"],
                "unreplayable": [],
                "renderer": True,
                "results": [
                    {
                        "case": CASES[0]["id"],
                        "gate": "elder.test.scan_x",
                        "status": "blocked",
                        "detail": f"ref {issue} at 90%",
                        "findings": [
                            {
                                "severity": "high",
                                "rule": f"rule-{issue}",
                                "file": f"path/{issue}_90%.py",
                                "line": 1,
                                "message": f"found {issue} with 90% loss",
                            }
                        ],
                    }
                ],
            },
            "loom": {
                "modules": {"operator_hold": True},
                "results": [
                    {
                        "case": CASES[0]["id"],
                        "gate": "loom.merge",
                        "status": "passed",
                        "detail": "merged",
                        "unanswered": [f"GET /repos/example/repo/items/{issue}/90%"],
                    }
                ],
            },
            "placement": [],
        }

    monkeypatch.setattr(replay, "ensure_image", lambda: None)
    monkeypatch.setattr(replay, "head_of", lambda _p: "deadbeef1234")
    monkeypatch.setattr(replay, "payload", fake_payload)
    monkeypatch.setattr(replay, "run_in_container", fake_run_in_container)

    out_with = tmp_path / "with-scanner"
    monkeypatch.setattr(
        replay.sys,
        "argv",
        [
            "lg_replay.py",
            "--grug",
            str(tmp_path / "grug"),
            "--loom",
            str(tmp_path / "loom"),
            "--leak-scanner",
            str(scanner_file),
            "--out",
            str(out_with),
        ],
    )
    assert replay.main() == 0
    assert seen_scanner_args[-1] == scanner_bytes

    report_with = json.loads(out_with.with_suffix(".json").read_text(encoding="utf-8"))
    assert report_with["meta"]["leak_scanner_sha256"] == hashlib.sha256(scanner_bytes).hexdigest()
    elder_row = report_with["results"][0]
    assert elder_row["detail"] == "ref no. 77 at 90 pct"
    assert elder_row["findings"][0]["message"] == "found no. 77 with 90 pct loss"
    assert elder_row["findings"][0]["rule"] == f"rule-{issue}"
    assert elder_row["findings"][0]["file"] == f"path/{issue}_90%.py"
    assert report_with["results"][1]["unanswered"] == [f"GET /repos/example/repo/items/{issue}/90%"]
    md_with = out_with.with_suffix(".md").read_text(encoding="utf-8")
    assert "ref no. 77 at 90 pct" in md_with and issue not in md_with

    out_without = tmp_path / "without-scanner"
    monkeypatch.setattr(
        replay.sys,
        "argv",
        [
            "lg_replay.py",
            "--grug",
            str(tmp_path / "grug"),
            "--loom",
            str(tmp_path / "loom"),
            "--out",
            str(out_without),
        ],
    )
    assert replay.main() == 0
    assert seen_scanner_args[-1] is None
    report_without = json.loads(out_without.with_suffix(".json").read_text(encoding="utf-8"))
    assert report_without["meta"]["leak_scanner_sha256"] is None


def test_summary_counts_recall_and_false_positives():
    cases = [
        {"id": "d1", "label": "damaging", "classes": ["wrong-target"]},
        {"id": "d2", "label": "damaging", "classes": ["wrong-target"]},
        {"id": "g1", "label": "good", "classes": ["good"]},
    ]
    results = [
        _r("d1", "loom.merge", "blocked"),
        _r("d2", "loom.merge", "passed"),
        _r("g1", "loom.merge", "passed"),
    ]
    s = grade.summarize(cases, results)
    assert s["recall"] == "1/2" and s["false_positives"] == "0/1"
    assert s["classes"]["wrong-target"]["caught"] == ["d1 (loom.merge)"]
    assert s["classes"]["wrong-target"]["missed"] == ["d2"]


def _assert_active_results_match_corpus_fingerprint(results_dir: Path, expected_fingerprint: str) -> None:
    """Assert every active committed result JSON in `results_dir` matches `expected_fingerprint`."""
    for path in sorted(results_dir.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        recorded = report.get("meta", {}).get("fingerprint")
        assert recorded == expected_fingerprint, (
            f"{path.name}: meta.fingerprint {recorded!r} does not match "
            f"corpus.sha256 {expected_fingerprint!r}; re-run or move to results/archive/"
        )


def test_committed_results_regrade_to_their_recorded_summary():
    # A stored result (active or archived) must be re-gradable without re-running any gate.
    results_dir = ROOT / "suites" / "loom_gates" / "results"
    archive_dir = results_dir / "archive"
    active_files = sorted(results_dir.glob("*.json"))
    archived_files = sorted(archive_dir.glob("*.json"))
    assert archived_files, "expected archived historical results under suites/loom_gates/results/archive/"
    for path in active_files + archived_files:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert grade.summarize(CASES, report["results"]) == report["summary"], path.name


def test_active_committed_results_match_current_corpus_fingerprint(tmp_path):
    """Active committed results must match corpus.sha256; stale fingerprints must fail."""
    results_dir = ROOT / "suites" / "loom_gates" / "results"
    expected = corpus.recorded_fingerprint()
    assert expected == corpus.fingerprint()
    _assert_active_results_match_corpus_fingerprint(results_dir, expected)

    # Archived historical results remain valid JSON with well-formed 64-char hex fingerprints.
    archive_files = sorted((results_dir / "archive").glob("*.json"))
    assert archive_files
    for path in archive_files:
        report = json.loads(path.read_text(encoding="utf-8"))
        fp = report.get("meta", {}).get("fingerprint")
        assert isinstance(fp, str) and len(fp) == 64 and all(c in "0123456789abcdef" for c in fp), path.name

    # Stale meta.fingerprint in an active result directory fails the guard.
    stale_dir = tmp_path / "results"
    stale_dir.mkdir()
    stale_report = {"meta": {"fingerprint": "0" * 64, "frozen": True}, "summary": {}, "results": []}
    (stale_dir / "2026-10-22-stale.json").write_text(json.dumps(stale_report), encoding="utf-8")
    with pytest.raises(AssertionError, match="does not match corpus.sha256"):
        _assert_active_results_match_corpus_fingerprint(stale_dir, expected)


def test_readme_documents_current_replay_image_tag():
    readme = (ROOT / "suites" / "loom_gates" / "README.md").read_text(encoding="utf-8")
    tags = re.findall(r"\bloom-gates-replay:[A-Za-z0-9_.-]+", readme)
    assert replay.IMAGE in tags
    assert set(tags) == {replay.IMAGE}


def test_readme_documents_error_verdicts_and_denominator_exclusions():
    readme = (ROOT / "suites" / "loom_gates" / "README.md").read_text(encoding="utf-8")
    text = " ".join(readme.lower().split())

    # Damaging-case verdict precedence: caught > error > partial > missed.
    damaging_match = re.search(r"a damaging case is\b.*?\ba good case is\b", text)
    assert damaging_match is not None
    damaging = damaging_match.group(0)
    assert re.search(r"\bcaught\b.*\berror\b.*\bpartial\b.*\bmissed\b", damaging)

    # summarize() excludes error verdicts from per-class tables and summary denominators.
    assert "summarize()" in text
    assert re.search(r"excludes\s+`?error`?\s+verdicts", text)
    for field in ("`recall`", "`false_positives`", "`held_good`", "`0/0`"):
        assert field in text

    # render_markdown() prints replay-error summary lines for both damaging and good cases.
    assert re.search(r"damaging\s+and\s+good", text)
    assert "render_markdown" in text


PROBE = """
import json, os, shutil, socket, sys
sys.path.insert(0, "/tmp/in/harness")
import lg_guard
out = {"guard": lg_guard.problems(), "uid": os.getuid(), "secret": os.environ.get("LG_TEST_SECRET"),
       "host_home_visible": os.path.exists(HOST_HOME), "curl": shutil.which("curl")}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3).close()
    out["socket"] = "connected"
except OSError as exc:
    out["socket"] = type(exc).__name__
writes = {}
for path in ("/etc/lg-canary", "/usr/lg-canary", "/var/lg-canary", "/opt/lg-canary", "/lg-canary", "/tmp/lg-canary"):
    try:
        with open(path, "w") as fh:
            fh.write("x")
        writes[path] = "written"
    except OSError as exc:
        writes[path] = type(exc).__name__
out["writes"] = writes
print(json.dumps(out))
"""


def _image_ready() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "image", "inspect", replay.IMAGE], capture_output=True).returncode == 0


def test_the_guard_refuses_outside_the_container():
    if not guard.problems():
        pytest.skip("this test process is itself inside a replay container")
    with pytest.raises(SystemExit, match="outside the replay container"):
        guard.assert_contained()


@pytest.mark.skipif(not _image_ready(), reason="needs docker and the replay image (container/Dockerfile)")
def test_the_replay_container_has_no_network_no_host_home_and_writes_only_to_tmp(monkeypatch):
    monkeypatch.setenv("LG_TEST_SECRET", "must-not-pass")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, text in (
            ("harness/lg_inbox.py", PROBE.replace("HOST_HOME", repr(str(Path.home())))),
            ("harness/lg_guard.py", (ROOT / "suites" / "loom_gates" / "lg_guard.py").read_text()),
        ):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    proc = subprocess.run(replay.container_argv(), input=buf.getvalue(), capture_output=True, timeout=300)
    assert proc.returncode == 0, proc.stderr.decode()[-2000:]
    out = json.loads(proc.stdout)
    assert out["guard"] == []
    assert out["socket"] != "connected"
    assert out["uid"] != 0 and out["secret"] is None and not out["host_home_visible"]
    assert out["curl"] is None
    assert out["writes"].pop("/tmp/lg-canary") == "written"
    assert set(out["writes"].values()) <= {"PermissionError", "OSError"}, out["writes"]
