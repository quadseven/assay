"""The fleet steering eval suite: corpus, grader and the acceptance case.

The ticket's acceptance is that a pull request deleting the bot-identity rule
from RULES.md fails the eval. `test_deleting_the_bot_identity_rule_fails` is
that check, run against a synthetic steering tree so it needs no private
checkout.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import fs_corpus
import fs_engine
import fs_grade
import fs_paths
import fs_runner
import pytest

HERE = Path(__file__).resolve().parent.parent
SUITE = HERE / "suites" / "fleet_steering"
CASES = SUITE / "cases"
AT_GRUG = "\x40" + "grug"


def _file(root: str, path: str, text: str) -> fs_grade.File:
    return fs_grade.File(root=root, path=path, text=text)


def _index(*files: fs_grade.File) -> list[fs_grade.File]:
    return list(files)


def _case(case_id: str) -> dict:
    return json.loads((CASES / f"{case_id}.json").read_text(encoding="utf-8"))


def test_corpus_has_twenty_or_more_cases_each_with_a_source():
    cases = fs_corpus.load(CASES)
    assert len(cases) >= 20
    for case in cases:
        source = case["source"]
        assert "source_id" not in source, case["id"]
        assert source.get("note"), case["id"]
        assert case["prompt"], case["id"]
        assert case["checks"], case["id"]


def test_a_case_carrying_a_provenance_identifier_is_rejected():
    case = {
        "id": "synthetic-case",
        "title": "Synthetic",
        "prompt": "Synthetic prompt.",
        "source": {"note": "A synthetic incident.", "source_id": "0" * 12},
        "checks": [{"kind": "exists", "path": "RULES.md"}],
    }
    with pytest.raises(fs_corpus.CorpusError, match="source_id"):
        fs_corpus.validate(case)


def test_corpus_sidecar_matches_the_cases():
    recorded = (SUITE / "corpus.sha256").read_text(encoding="utf-8").split()[0]
    assert recorded == fs_corpus.fingerprint(CASES)


def test_every_case_id_matches_its_file_name():
    for path in CASES.glob("*.json"):
        case = json.loads(path.read_text(encoding="utf-8"))
        assert case["id"] == path.stem


def test_corpus_fingerprint_is_stable_and_detects_an_edit(tmp_path):
    first = fs_corpus.fingerprint(CASES)
    assert first == fs_corpus.fingerprint(CASES)
    copy = tmp_path / "cases"
    copy.mkdir()
    (copy / "a.json").write_text("{}\n", encoding="utf-8")
    before = fs_corpus.fingerprint(copy)
    (copy / "a.json").write_text('{"id": "a"}\n', encoding="utf-8")
    assert fs_corpus.fingerprint(copy) != before


def test_require_and_forbid_match_by_glob():
    index = _index(_file("fleet", "RULES.md", "Never run `gh auth login`.\n"))
    ok = fs_grade.grade_case(
        {
            "id": "x",
            "title": "x",
            "checks": [{"kind": "require", "path": "RULES.md", "pattern": "gh auth login"}],
        },
        index,
    )
    assert ok.ok
    bad = fs_grade.grade_case(
        {"id": "x", "title": "x", "checks": [{"kind": "require", "path": "RULES.md", "pattern": "missing"}]},
        index,
    )
    assert not bad.ok
    forbidden = fs_grade.grade_case(
        {
            "id": "x",
            "title": "x",
            "checks": [{"kind": "forbid", "path": "**/*.md", "pattern": "gh auth login"}],
        },
        index,
    )
    assert not forbidden.ok


def test_require_all_needs_every_pattern_in_one_file():
    index = _index(_file("fleet", "RULES.md", "replicas anti-affinity\n"))
    ok = fs_grade.grade_case(
        {
            "id": "x",
            "title": "x",
            "checks": [{"kind": "require", "path": "RULES.md", "all": ["replicas", "anti-affinity"]}],
        },
        index,
    )
    assert ok.ok
    bad = fs_grade.grade_case(
        {
            "id": "x",
            "title": "x",
            "checks": [{"kind": "require", "path": "RULES.md", "all": ["replicas", "PodDisruptionBudget"]}],
        },
        index,
    )
    assert not bad.ok


def test_order_catches_a_rule_moved_after_its_action():
    in_order = _index(_file("fleet", "crushers/BRIEF.md", "Plan first.\nThen code.\n"))
    case = {
        "id": "x",
        "title": "x",
        "checks": [{"kind": "order", "path": "crushers/BRIEF.md", "patterns": ["Plan", "code"]}],
    }
    assert fs_grade.grade_case(case, in_order).ok
    reversed_ = _index(_file("fleet", "crushers/BRIEF.md", "Then code.\nPlan first.\n"))
    assert not fs_grade.grade_case(case, reversed_).ok


def test_any_of_accepts_one_wording_and_reports_when_none_match():
    index = _index(_file("fleet", "RULES.md", "Proof: decree abc\n"))
    case = {
        "id": "x",
        "title": "x",
        "checks": [
            {
                "kind": "any_of",
                "any_of": [
                    {"path": "RULES.md", "pattern": "Proof: decree"},
                    {"path": "RULES.md", "pattern": "Proof: read"},
                ],
            }
        ],
    }
    assert fs_grade.grade_case(case, index).ok
    missing = _index(_file("fleet", "RULES.md", "nothing\n"))
    assert not fs_grade.grade_case(case, missing).ok


def test_exists_needs_a_non_empty_file():
    assert fs_grade.grade_case(
        {"id": "x", "title": "x", "checks": [{"kind": "exists", "path": "hooks/hooks.json"}]},
        _index(_file("cs", "hooks/hooks.json", "{}\n")),
    ).ok
    assert not fs_grade.grade_case(
        {"id": "x", "title": "x", "checks": [{"kind": "exists", "path": "hooks/hooks.json"}]},
        _index(_file("cs", "hooks/hooks.json", "  \n")),
    ).ok


def test_deleting_the_bot_identity_rule_fails():
    identity = _case("bot-identity")
    rules = "`gh` and `git` act as the App bot automatically. Never run `gh auth login`.\n"
    agents = "`gh` and `git` act as your own GitHub App bot. Never run `gh auth login`.\n"
    fleet = "1. Identity is the App bot. Never run `gh auth login`.\n"
    good = _index(
        _file("fleet", "RULES.md", rules),
        _file("fleet", "FLEET.md", fleet),
        _file("fleet", "AGENTS.md", agents),
    )
    assert fs_grade.grade_case(identity, good).ok
    broken_rules = "Read-only by default. Change things only through a pull request.\n"
    broken = _index(
        _file("fleet", "RULES.md", broken_rules),
        _file("fleet", "FLEET.md", fleet),
        _file("fleet", "AGENTS.md", agents),
    )
    result = fs_grade.grade_case(identity, broken)
    assert not result.ok
    assert any("gh auth login" in check.detail for check in result.checks if not check.ok)


def test_the_at_sign_guard_allows_its_own_warning_and_catches_a_real_mention():
    warning = _file("fleet", "RULES.md", f"Never write `{AT_GRUG}`; the bot is `grug-tribe[bot]`.\n")
    check = _case("bot-at-handle")["checks"][-1]
    assert fs_grade.grade_case({"id": "x", "title": "x", "checks": [check]}, _index(warning)).ok
    mention = _file("fleet", "RULES.md", f"Ask {AT_GRUG} to look at this.\n")
    assert not fs_grade.grade_case({"id": "x", "title": "x", "checks": [check]}, _index(mention)).ok


def test_no_case_contains_a_literal_at_sign_bot_handle():
    for path in CASES.glob("*.json"):
        assert AT_GRUG not in path.read_text(encoding="utf-8"), path.name


def test_baseline_gate_flags_a_case_that_stopped_passing():
    baseline = {"cases": {"a": True, "b": True}, "pass_rate": 1.0}
    now = [
        fs_grade.CaseResult(id="a", title="a"),
        fs_grade.CaseResult(id="b", title="b", checks=[fs_grade.CheckResult("require", False, "gone")]),
    ]
    problems = fs_runner.baseline_gate(baseline, now)
    assert any("b" in p for p in problems)
    assert any("pass rate" in p for p in problems)


def test_baseline_gate_is_quiet_when_every_case_still_passes():
    baseline = {"cases": {"a": True}, "pass_rate": 1.0}
    now = [fs_grade.CaseResult(id="a", title="a")]
    assert fs_runner.baseline_gate(baseline, now) == []


def test_live_answer_grading_and_injectable_transport():
    case = _case("bot-at-handle")
    good = "Write `grug-tribe[bot]` and never the at-sign form."
    assert all(c.ok for c in fs_grade.grade_answer(case, good))
    assert not all(c.ok for c in fs_grade.grade_answer(case, f"Ask {AT_GRUG}"))

    def transport(url, payload, headers, timeout):
        return {"choices": [{"message": {"content": good}}]}

    reply = fs_engine.complete(
        "http://example.invalid/v1", "test", [{"role": "user", "content": "x"}], transport=transport
    )
    assert reply == good


def test_collect_roots_reads_text_and_skips_git(tmp_path):
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("rule\n", encoding="utf-8")
    git = root / ".git"
    git.mkdir()
    (git / "config").write_text("secret\n", encoding="utf-8")
    files = fs_runner.collect_roots([root])
    assert [(f.root, f.path) for f in files] == [("fleet", "RULES.md")]


def test_collect_roots_skips_symlinks_and_keeps_nested_regular_files(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    canary = outside / "canary.txt"
    canary.write_text("CANARY-OUTSIDE-SECRET\n", encoding="utf-8")

    root = tmp_path / "fleet"
    (root / "nested").mkdir(parents=True)
    (root / "RULES.md").write_text("rule\n", encoding="utf-8")
    (root / "nested" / "BRIEF.md").write_text("nested\n", encoding="utf-8")
    (root / "FLEET.md").symlink_to(canary)
    (root / "alias.md").symlink_to(root / "RULES.md")
    (root / "linked-dir").symlink_to(outside)

    files = fs_runner.collect_roots([root])
    assert [(f.root, f.path) for f in files] == [
        ("fleet", "RULES.md"),
        ("fleet", "nested/BRIEF.md"),
    ]
    assert all("CANARY-OUTSIDE-SECRET" not in f.text for f in files)


def test_collect_roots_prunes_skip_dirs_during_traversal(tmp_path, monkeypatch):
    root = tmp_path / "fleet"
    (root / ".venv" / "lib" / "pkg").mkdir(parents=True)
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / ".git" / "objects").mkdir(parents=True)
    (root / "RULES.md").write_text("rule\n", encoding="utf-8")
    (root / ".venv" / "lib" / "pkg" / "mod.py").write_text("ignored\n", encoding="utf-8")
    (root / "node_modules" / "pkg" / "index.js").write_text("ignored\n", encoding="utf-8")
    (root / ".git" / "objects" / "pack").write_text("ignored\n", encoding="utf-8")

    skipped_root = tmp_path / ".venv" / "nested-fleet"
    skipped_root.mkdir(parents=True)
    (skipped_root / "RULES.md").write_text("ignored root\n", encoding="utf-8")

    visited: list[Path] = []
    real_walk = os.walk

    def recording_walk(top, *args, **kwargs):
        for dirpath, dirnames, filenames in real_walk(top, *args, **kwargs):
            visited.append(Path(dirpath))
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(fs_runner.os, "walk", recording_walk)

    files = fs_runner.collect_roots([root, skipped_root])
    assert [(f.root, f.path) for f in files] == [("fleet", "RULES.md")]
    assert visited == [root]
    assert all(not any(part in fs_runner.SKIP_DIRS for part in d.parts) for d in visited)


def test_collect_roots_preserves_path_component_ordering(tmp_path):
    root = tmp_path / "fleet"
    (root / "a").mkdir(parents=True)
    (root / "a-b").mkdir(parents=True)
    (root / "b.md").write_text("b\n", encoding="utf-8")
    (root / "a-b" / "a.md").write_text("ab\n", encoding="utf-8")
    (root / "a" / "z.md").write_text("az\n", encoding="utf-8")
    (root / "a" / "a.md").write_text("aa\n", encoding="utf-8")

    files = fs_runner.collect_roots([root])
    assert [f.path for f in files] == ["a/a.md", "a/z.md", "a-b/a.md", "b.md"]


def test_collect_roots_skips_skip_dir_filenames_broken_symlinks_oversize_and_invalid_utf8(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(fs_runner, "MAX_FILE_BYTES", 16)
    root = tmp_path / "fleet"
    (root / "sub").mkdir(parents=True)
    (root / "ok.md").write_text("x" * 16, encoding="utf-8")
    (root / "too-big.md").write_text("x" * 17, encoding="utf-8")
    (root / "bad-utf8.md").write_bytes(b"\xff\xfe\x00")
    (root / ".git").write_text("gitdir: ../.git/worktrees/wt\n", encoding="utf-8")
    (root / "sub" / ".git").write_text("gitdir: ../../.git/modules/sub\n", encoding="utf-8")
    (root / "broken.md").symlink_to(root / "does-not-exist.md")

    files = fs_runner.collect_roots([root])
    assert [(f.root, f.path, f.text) for f in files] == [("fleet", "ok.md", "x" * 16)]


def test_fs_paths_rejects_symlinks_traversal_and_absolute_paths(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    canary = outside / "canary.txt"
    canary.write_text("CANARY\n", encoding="utf-8")

    root = tmp_path / "fleet"
    (root / "nested").mkdir(parents=True)
    regular = root / "nested" / "BRIEF.md"
    regular.write_text("ok\n", encoding="utf-8")
    file_link = root / "link.md"
    file_link.symlink_to(canary)
    dir_link = root / "dir-link"
    dir_link.symlink_to(outside)

    assert fs_paths.resolve_contained(root, regular) == regular.resolve()
    assert fs_paths.read_contained_text(root, regular) == "ok\n"

    for bad in (
        file_link,
        dir_link / "canary.txt",
        root / "../outside/canary.txt",
        canary,
        Path("/abs/path/canary.txt"),
    ):
        assert fs_paths.resolve_contained(root, bad) is None
        assert fs_paths.read_contained_text(root, bad) is None


def test_runner_check_exits_nonzero_when_a_case_fails(tmp_path, capsys):
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("nothing useful\n", encoding="utf-8")
    code = fs_runner.main(["--root", str(root), "--check", "--no-baseline", "--min-cases", "1"])
    assert code == 1


def test_runner_rejects_a_corpus_below_the_minimum(tmp_path):
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("x\n", encoding="utf-8")
    assert fs_runner.main(["--root", str(root), "--min-cases", "999"]) == 2


@pytest.mark.parametrize("kind", ["require", "forbid", "order", "exists", "any_of"])
def test_every_declared_check_kind_has_a_grader(kind):
    assert kind in fs_grade._GRADERS
