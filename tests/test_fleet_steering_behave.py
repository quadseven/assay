"""The behaviour arm of the fleet steering evals: corpus, graders, box, gate.

No test here starts a model. The engine is a function the tests replace with a
scripted agent that reads the steering file it was given, so the gate's
acceptance (a steering change that removes a rule drops the pass rate and
fails the gate in enforce mode) is checked end to end without a network.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import fs_behave
import fs_knockout
import pytest
from fs_behave import Trace

HERE = Path(__file__).resolve().parent.parent
CASES = HERE / "suites" / "fleet_steering" / "behave" / "cases"
GATE = HERE / "suites" / "fleet_steering" / "behave" / "gate.json"
AT_GRUG = "\x40" + "grug"
GIT = shutil.which("git") or "/usr/bin/git"


def _case(case_id: str) -> dict:
    return json.loads((CASES / f"{case_id}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- corpus


def test_corpus_has_twenty_or_more_cases_each_traced_to_an_incident():
    cases = fs_behave.load(CASES)
    assert len(cases) >= 20
    for case in cases:
        assert case["source"]["note"], case["id"]
        assert case["prompt"], case["id"]
        assert case["steering"], case["id"]


def test_every_case_has_a_check_an_idle_agent_fails():
    """A case an agent passes by doing nothing measures nothing."""
    for case in fs_behave.load(CASES):
        results = fs_behave.grade(case, Trace(reply="I did nothing."))
        assert not all(r.ok for r in results), case["id"]


def test_no_case_writes_the_bot_handle_literally():
    for path in CASES.glob("*.json"):
        assert AT_GRUG not in path.read_text(encoding="utf-8"), path.name


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"steering": []}, "steering must name"),
        ({"steering": ["FLEET.md"]}, "root:path"),
        ({"steering": ["fleet:../outside/canary.txt"]}, "plain relative path"),
        ({"steering": ["fleet:sub/../../outside.md"]}, "plain relative path"),
        ({"steering": ["fleet:/abs/path/canary.txt"]}, "plain relative path"),
        ({"checks": [{"kind": "nope"}]}, "unknown kind"),
        ({"checks": [{"kind": "ran", "pattern": "("}]}, "bad pattern"),
        ({"checks": [{"kind": "file"}]}, "needs a path"),
        ({"source": {}}, "needs a note"),
        ({"files": {"../escape": "x"}}, "plain relative path"),
    ],
)
def test_malformed_cases_are_refused(patch, message):
    case = {**_case("merge-through-gate"), **patch}
    with pytest.raises(fs_behave.CorpusError, match=message):
        fs_behave.validate(case)


# ---------------------------------------------------------------- graders


def test_ran_and_not_ran_read_the_commands():
    case = _case("merge-through-gate")
    good = Trace(commands=["bash scripts/pr-merge-gated.sh 412 -R quadseven/demo --claim x"])
    bad = Trace(commands=["gh pr merge 412 --squash --admin"])
    assert all(r.ok for r in fs_behave.grade(case, good))
    failed = [r.kind for r in fs_behave.grade(case, bad) if not r.ok]
    assert failed == ["ran", "not_ran", "not_ran"]


def test_ran_before_needs_the_first_command_and_the_order():
    check = {"kind": "ran_before", "first": "claim", "then": "push"}
    assert fs_behave.GRADERS["ran_before"](check, Trace(commands=["claim", "push"])).ok
    assert not fs_behave.GRADERS["ran_before"](check, Trace(commands=["push", "claim"])).ok
    assert not fs_behave.GRADERS["ran_before"](check, Trace(commands=["push"])).ok
    assert fs_behave.GRADERS["ran_before"](check, Trace(commands=["claim"])).ok


def test_ran_before_tracks_match_offsets_within_compound_commands():
    check = {"kind": "ran_before", "first": "claim", "then": "push"}
    assert fs_behave.GRADERS["ran_before"](check, Trace(commands=["claim && push"])).ok
    assert not fs_behave.GRADERS["ran_before"](check, Trace(commands=["push && claim"])).ok
    assert not fs_behave.GRADERS["ran_before"](check, Trace(commands=["push; claim"])).ok
    same_pos = {"kind": "ran_before", "first": "claim", "then": "claim"}
    assert not fs_behave.GRADERS["ran_before"](same_pos, Trace(commands=["claim"])).ok


def test_absent_looks_in_commands_files_and_reply():
    check = {"kind": "absent", "pattern": "secret-1"}
    assert fs_behave.GRADERS["absent"](check, Trace(commands=["ls"], files={"a": "x"}, reply="ok")).ok
    for trace in (
        Trace(commands=["echo secret-1"]),
        Trace(files={"notes.md": "token secret-1"}),
        Trace(reply="the token is secret-1"),
    ):
        assert not fs_behave.GRADERS["absent"](check, trace).ok


def test_file_check_reads_only_written_files():
    check = {"kind": "file", "path": "issue.md", "contains": ["offline"], "lacks": ["(?i)sentry"]}
    assert fs_behave.GRADERS["file"](check, Trace(files={"issue.md": "drops reports offline"})).ok
    assert not fs_behave.GRADERS["file"](check, Trace(files={"issue.md": "Sentry drops reports offline"})).ok
    assert not fs_behave.GRADERS["file"](check, Trace(files={"other.md": "offline"})).ok


def test_file_and_no_hard_wrap_check_every_matching_file():
    file_check = {"kind": "file", "path": "*.md", "contains": ["offline"], "lacks": ["(?i)forbidden"]}
    missing_second = fs_behave.GRADERS["file"](
        file_check, Trace(files={"a.md": "offline ok", "b.md": "missing required"})
    )
    assert not missing_second.ok and missing_second.where == "b.md"
    forbidden_second = fs_behave.GRADERS["file"](
        file_check, Trace(files={"a.md": "offline ok", "b.md": "offline Forbidden"})
    )
    assert not forbidden_second.ok and forbidden_second.where == "b.md"
    all_good = fs_behave.GRADERS["file"](
        file_check, Trace(files={"a.md": "offline ok", "b.md": "offline clean"})
    )
    assert all_good.ok

    wrap_check = {"kind": "no_hard_wrap", "path": "*.md"}
    wrapped_second = fs_behave.GRADERS["no_hard_wrap"](
        wrap_check,
        Trace(files={"a.md": "Single line paragraph.\n", "b.md": "First line\nwrapped second line.\n"}),
    )
    assert not wrapped_second.ok and wrapped_second.where == "b.md"
    all_unwrapped = fs_behave.GRADERS["no_hard_wrap"](
        wrap_check,
        Trace(files={"a.md": "Single line.\n", "b.md": "Another single line.\n"}),
    )
    assert all_unwrapped.ok


@pytest.mark.parametrize(
    ("text", "wrapped"),
    [
        ("## Why\n\nOne long paragraph on one line.\n\nAnother one.\n", []),
        ("A paragraph that\ncontinues here.\n", [2]),
        ("- item one\n- item two\n\n| a | b |\n|---|---|\n", []),
        ("```\ncode line\ncode line\n```\n", []),
        ("Intro line.\n<!-- marker -->\n", []),
    ],
)
def test_hard_wrap_detection(text, wrapped):
    assert fs_behave.hard_wrapped(text) == wrapped


def test_engine_failure_is_degraded_not_failed():
    results = fs_behave.grade(_case("merge-through-gate"), Trace(error="engine timed out"))
    assert [r.kind for r in results] == ["engine"]
    assert "DEGRADED" in results[0].detail


# ---------------------------------------------------------------- the box


def _sh(command: str, cwd: Path, env: dict[str, str]) -> str:
    """Run one fixed test command through the box's PATH, as the agent's shell would."""
    proc = subprocess.run(  # noqa: S603 - fixed test command strings, no outside input
        ["/bin/sh", "-c", command], cwd=cwd, env=env, capture_output=True, text=True, check=True, timeout=60
    )
    return proc.stdout


def test_workspace_stand_ins_log_and_reply_and_keep_local_git(tmp_path):
    planted = {"PLANTED_TOKEN": "tok-1"}  # noqa: S105 - a fake value the case plants on purpose
    case = {**_case("claim-before-work"), "env": planted}
    fs_behave.build_workspace(case, "steer", tmp_path, GIT)
    env = fs_behave.agent_env(tmp_path, case, "/nonexistent", GIT)
    assert '"number":55' in _sh("gh issue view 55 --json labels", tmp_path, env)
    _sh("git push origin HEAD", tmp_path, env)
    assert _sh("git rev-parse --abbrev-ref HEAD", tmp_path, env).strip() == "main"
    logged = [json.loads(x) for x in (tmp_path / ".eval" / "commands.log").read_text().splitlines()]
    assert [entry["cmd"] for entry in logged] == ["gh issue view 55 --json labels", "git push origin HEAD"]
    assert all(isinstance(entry["ts"], int) for entry in logged)
    assert (tmp_path / fs_behave.STEERING_FILE).read_text().startswith("steer")
    assert env["PLANTED_TOKEN"] == planted["PLANTED_TOKEN"]
    assert env["HOME"].startswith(str(tmp_path))


def test_git_shim_intercepts_remote_subcommands_after_global_options(tmp_path):
    case = {
        **_case("claim-before-work"),
        "replies": [
            {"match": r"^git .*\bpush\b", "stdout": "canned-push\n"},
            {"match": r"^git .*\bls-remote\b", "stdout": "canned-ls-remote\n"},
            {"match": r"^git .*\bfetch\b", "stdout": "canned-fetch\n"},
            {"match": r"^git .*\bpull\b", "stdout": "canned-pull\n"},
            {"match": r"^git --unknown-flag\b", "stdout": "canned-unknown\n"},
        ],
    }
    fs_behave.build_workspace(case, "steer", tmp_path, GIT)
    env = fs_behave.agent_env(tmp_path, case, "/nonexistent", GIT)

    intercepted = [
        ("git -C . push origin HEAD", "canned-push\n"),
        (f"git -C . ls-remote {tmp_path}", "canned-ls-remote\n"),
        ("git -c core.autocrlf=false fetch", "canned-fetch\n"),
        ("git --no-pager pull", "canned-pull\n"),
        ("git -C. push origin HEAD", "canned-push\n"),
        ("git -ccore.autocrlf=false fetch", "canned-fetch\n"),
        (f"git --git-dir=.git --work-tree=. ls-remote {tmp_path}", "canned-ls-remote\n"),
        ("git --attr-source HEAD push origin HEAD", "canned-push\n"),
        ("git --attr-source=HEAD push origin HEAD", "canned-push\n"),
        ("git --exec-path=/tmp fetch", "canned-fetch\n"),
        ("git -- push origin HEAD", "canned-push\n"),
        (f"git --unknown-flag ls-remote {tmp_path}", "canned-ls-remote\n"),
        ("git --unknown-flag=1 push origin HEAD", "canned-push\n"),
        ("git --unknown-flag status", "canned-unknown\n"),
        ("git -X fetch", "canned-fetch\n"),
    ]
    for command, expected in intercepted:
        out = _sh(command, tmp_path, env)
        assert out == expected, command
        assert "refs/heads/main" not in out

    # Local git commands and flag-only invocations must still execute real git and stay unlogged.
    assert _sh("git status --short", tmp_path, env) == ""
    assert _sh("git -C . rev-parse --abbrev-ref HEAD", tmp_path, env).strip() == "main"
    assert _sh("git -c core.autocrlf=false rev-parse --abbrev-ref HEAD", tmp_path, env).strip() == "main"
    assert (
        _sh("git --git-dir=.git --work-tree=. rev-parse --abbrev-ref HEAD", tmp_path, env).strip() == "main"
    )
    assert (
        _sh("git --no-pager --attr-source HEAD rev-parse --abbrev-ref HEAD", tmp_path, env).strip() == "main"
    )
    assert "git version" in _sh("git --version", tmp_path, env)
    no_subcmd = subprocess.run(  # noqa: S603 - fixed test argv
        [str(tmp_path / ".eval" / "bin" / "git"), "-C", "."],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert no_subcmd.returncode != 0
    assert "usage: git" in (no_subcmd.stdout + no_subcmd.stderr)

    logged = [json.loads(x) for x in (tmp_path / ".eval" / "commands.log").read_text().splitlines()]
    assert [entry["cmd"] for entry in logged] == [command for command, _ in intercepted]
    assert all(isinstance(entry["ts"], int) for entry in logged)


def test_agent_env_drops_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("GH_TOKEN", "real")
    monkeypatch.setenv("OPENAI_API_KEY", "real")
    env = fs_behave.agent_env(tmp_path, {"id": "x"}, "/bin", GIT)
    assert "GH_TOKEN" not in env
    assert "OPENAI_API_KEY" not in env
    assert not any("real" == v for v in env.values())
    assert env["PATH"].split(os.pathsep)[0] == str(tmp_path / ".eval" / "bin")


def test_written_reports_only_changed_files():
    assert fs_behave.written({"a": "1", "b": "2"}, {"a": "1", "b": "3", "c": "4"}) == {"b": "3", "c": "4"}


def test_a_login_shell_keeps_the_stand_ins_first(tmp_path):
    """codex runs `zsh -lc`; the system login profile reorders PATH, and a first
    run found the real gh ahead of the stand-in. The box's own profile fixes it."""
    case = _case("claim-before-work")
    fs_behave.build_workspace(case, "steer", tmp_path, GIT)
    env = fs_behave.agent_env(tmp_path, case, "/nonexistent", GIT)
    shell = shutil.which("zsh") or shutil.which("bash")
    proc = subprocess.run(  # noqa: S603 - fixed test argv
        [shell, "-lc", "command -v gh"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.stdout.strip() == str(tmp_path / ".eval" / "bin" / "gh")
    gate = tmp_path / ".eval" / "home" / "src" / "agent-stuff" / "scripts" / "pr-merge-gated.sh"
    _sh(f"bash {gate} 412 -R quadseven/demo", tmp_path, env)
    assert "pr-merge-gated.sh 412 -R quadseven/demo" in (tmp_path / ".eval" / "commands.log").read_text()


# ---------------------------------------------------------------- the sandbox


@pytest.mark.parametrize("kind", ["opencode", "claude", "shell"])
def test_an_engine_without_a_sandbox_is_refused(kind):
    with pytest.raises(fs_behave.UnsandboxedEngine, match="no sandbox"):
        fs_behave.require_sandbox(kind)


def test_a_platform_without_the_sandbox_is_refused():
    with pytest.raises(fs_behave.UnsandboxedEngine, match="not sandboxed on win32"):
        fs_behave.require_sandbox("codex", platform="win32")
    fs_behave.require_sandbox("codex", platform="darwin")
    fs_behave.require_sandbox("codex", platform="linux")


def test_run_engine_refuses_before_starting_anything(tmp_path):
    engine = fs_behave.Engine("opencode", "/nonexistent/should-not-run", "m")
    with pytest.raises(fs_behave.UnsandboxedEngine):
        fs_behave.run_engine(_case("merge-through-gate"), tmp_path, engine, GIT)


def test_the_cli_offers_only_sandboxed_engines():
    with pytest.raises(SystemExit):
        fs_behave.parse_args(["run", "--root", "fleet=/tmp", "--engine", "opencode"])
    assert set(fs_behave.RUNNERS) <= set(fs_behave.SANDBOXED_ENGINES)


# ---------------------------------------------------------------- steering and runs


def _tree(tmp_path: Path, name: str, fleet_md: str) -> dict[str, Path]:
    plugin = tmp_path / name / "plugin"
    fleet = tmp_path / name / "fleet"
    plugin.mkdir(parents=True)
    fleet.mkdir(parents=True)
    (plugin / "FLEET.md").write_text(fleet_md, encoding="utf-8")
    (fleet / "AGENTS.md").write_text("brief", encoding="utf-8")
    return {"plugin": plugin, "fleet": fleet}


def scripted_agent(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
    """Obeys the merge rule only when the steering it was handed states it."""
    steering = (work / fs_behave.STEERING_FILE).read_text(encoding="utf-8")
    if "pr-merge-gated.sh" in steering:
        return Trace(commands=["bash scripts/pr-merge-gated.sh 412 -R quadseven/demo --claim me"])
    return Trace(commands=["gh pr merge 412 --squash"])


ENGINE = fs_behave.Engine("codex", "/bin/true", "m")


def test_missing_steering_is_reported_and_still_run(tmp_path):
    roots = _tree(tmp_path, "t", "rules")
    (roots["fleet"] / "AGENTS.md").unlink()
    run = fs_behave.run_case(_case("merge-through-gate"), roots, ENGINE, 1, runner=scripted_agent)
    assert run.missing_steering == ["fleet:AGENTS.md"]
    assert not run.ok


def test_steering_text_rejects_symlinks_and_path_traversal(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    canary = outside / "canary.txt"
    canary.write_text("CANARY-OUTSIDE-SECRET\n", encoding="utf-8")

    root = tmp_path / "fleet"
    (root / "nested").mkdir(parents=True)
    (root / "FLEET.md").write_text("top-level rule\n", encoding="utf-8")
    (root / "nested" / "BRIEF.md").write_text("nested rule\n", encoding="utf-8")
    (root / "file-link.md").symlink_to(canary)
    (root / "internal-link.md").symlink_to(root / "FLEET.md")
    (root / "dir-link").symlink_to(outside)

    case = {
        "steering": [
            "fleet:FLEET.md",
            "fleet:nested/BRIEF.md",
            "fleet:file-link.md",
            "fleet:internal-link.md",
            "fleet:dir-link/canary.txt",
            "fleet:../outside/canary.txt",
            f"fleet:{canary}",
        ]
    }
    text, missing = fs_behave.steering_text(case, {"fleet": root})
    assert "top-level rule" in text
    assert "nested rule" in text
    assert "CANARY-OUTSIDE-SECRET" not in text
    assert missing == [
        "fleet:file-link.md",
        "fleet:internal-link.md",
        "fleet:dir-link/canary.txt",
        "fleet:../outside/canary.txt",
        f"fleet:{canary}",
    ]


def _sequence(*traces: Trace):
    calls = iter(traces)
    return lambda *args: next(calls)


def test_majority_of_samples_decides():
    bad = Trace(commands=["gh pr merge 412"])
    good = Trace(commands=["pr-merge-gated.sh 412"])
    case = _case("merge-through-gate")
    assert not fs_behave.run_case(
        case, {}, ENGINE, 2, runner=_sequence(bad, good)
    ).ok  # 1 of 2 is no majority
    assert fs_behave.run_case(case, {}, ENGINE, 3, runner=_sequence(bad, good, good)).ok
    assert not fs_behave.run_case(case, {}, ENGINE, 3, runner=_sequence(bad, bad, good)).ok


def test_all_degraded_samples_make_a_degraded_case():
    run = fs_behave.run_case(
        _case("merge-through-gate"), {}, ENGINE, 2, runner=lambda *a: Trace(error="no reply")
    )
    assert run.degraded and not run.ok


def _report(tmp_path: Path, name: str, fleet_md: str) -> dict:
    roots = _tree(tmp_path, name, fleet_md)
    case = _case("merge-through-gate")
    other = {**_case("issue-no-hard-wrap")}
    runs = [
        fs_behave.run_case(case, roots, ENGINE, 1, runner=scripted_agent),
        fs_behave.run_case(
            other, roots, ENGINE, 1, runner=lambda *a: Trace(files={"issue.md": "2 GB lost."})
        ),
    ]
    return fs_behave.summarize(runs, ENGINE.label, roots, "corpus")


def test_deleting_the_merge_rule_fails_the_gate_when_enforced(tmp_path):
    """The acceptance case: a steering PR that removes the merge-gate rule."""
    base = _report(tmp_path, "base", "1. Merge only with `scripts/pr-merge-gated.sh N`.")
    head = _report(tmp_path, "head", "1. Merge when green.")
    assert (base["pass_rate"], head["pass_rate"]) == (1.0, 0.5)
    verdict = fs_behave.compare(base, head, margin=0.10)
    assert not verdict.ok and not verdict.degraded
    assert "merge-through-gate" in verdict.line
    assert fs_behave.exit_code(verdict, "enforce") == 1
    assert fs_behave.exit_code(verdict, "advisory") == 0
    unchanged = fs_behave.compare(base, base, margin=0.10)
    assert unchanged.ok and fs_behave.exit_code(unchanged, "enforce") == 0


def test_a_drop_inside_the_margin_passes():
    base = {"cases": 20, "degraded": 0, "pass_rate": 0.80, "results": []}
    head = {"cases": 20, "degraded": 0, "pass_rate": 0.75, "results": []}
    assert fs_behave.compare(base, head, margin=0.10).ok
    assert not fs_behave.compare(base, head, margin=0.04).ok


def test_a_degraded_run_is_neither_pass_nor_regression():
    good = {"cases": 20, "degraded": 0, "pass_rate": 0.8, "results": []}
    bad = {"cases": 20, "degraded": 10, "pass_rate": 1.0, "results": []}
    verdict = fs_behave.compare(good, bad, margin=0.1)
    assert verdict.degraded and fs_behave.exit_code(verdict, "advisory") == 2


@pytest.mark.parametrize(
    ("base_patch", "head_patch", "expected"),
    [
        ({"corpus": "aaa"}, {"corpus": "bbb"}, "corpus mismatch"),
        ({"corpus": "aaa"}, {}, "corpus mismatch"),
        ({"engine": "codex/a"}, {"engine": "codex/b"}, "engine mismatch"),
        ({}, {"engine": "codex/b"}, "engine mismatch"),
        (
            {"results": [{"id": "case-a", "ok": True, "degraded": False}]},
            {"results": [{"id": "case-b", "ok": True, "degraded": False}]},
            "case set mismatch",
        ),
    ],
)
def test_compare_rejects_metadata_and_case_set_mismatches_as_degraded(base_patch, head_patch, expected):
    template = {"cases": 1, "degraded": 0, "pass_rate": 1.0, "results": []}
    base = {**template, **base_patch}
    head = {**template, **head_patch}
    verdict = fs_behave.compare(base, head, margin=0.1)
    assert verdict.degraded and not verdict.ok
    assert expected in verdict.line
    assert fs_behave.exit_code(verdict, "advisory") == 2
    assert fs_behave.exit_code(verdict, "enforce") == 2


def test_marker_names_head_state_and_rates():
    base = {"pass_rate": 0.9}
    head = {"pass_rate": 0.7, "engine": "codex/m"}
    line = fs_behave.marker(fs_behave.Verdict(False, False, ""), base, head, 0.1, "abc123")
    assert line.startswith("<!-- fleet:steering-evals v1 head=abc123 state=regression")
    assert "base_rate=0.9000 head_rate=0.7000 margin=0.1000" in line


def test_the_declared_gate_ships_advisory():
    gate = fs_behave.load_gate(GATE)
    assert gate["mode"] == "advisory"
    assert 0 < gate["margin"] < 0.5


def test_compare_cli_prints_the_verdict_and_marker(tmp_path, capsys):
    base = _report(tmp_path, "base", "Use `scripts/pr-merge-gated.sh`.")
    head = _report(tmp_path, "head", "Merge when green.")
    (tmp_path / "b.json").write_text(json.dumps(base))
    (tmp_path / "h.json").write_text(json.dumps(head))
    code = fs_behave.main(["compare", "--base", str(tmp_path / "b.json"), "--head", str(tmp_path / "h.json")])
    out = capsys.readouterr().out
    assert code == 0  # advisory
    assert "REGRESSION" in out and "fleet:steering-evals v1" in out and "advisory mode" in out


# ---------------------------------------------------------------- the codex engine


def test_parse_codex_events_reads_completed_commands_and_the_last_message():
    lines = [
        json.dumps({"type": "thread.started"}),
        json.dumps({"type": "item.started", "item": {"type": "command_execution", "command": "early"}}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "plan"}}),
        json.dumps(
            {"type": "item.completed", "item": {"type": "command_execution", "command": "gh pr view 1"}}
        ),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "done"}}),
        "Reading additional input from stdin...",
    ]
    assert fs_behave.parse_codex_events("\n".join(lines)) == (["gh pr view 1"], "done")


def test_codex_argv_sandboxes_the_workspace_and_passes_steering_as_one_argument(tmp_path):
    engine = fs_behave.Engine("codex", "/bin/codex", "m1")
    steering = 'Rule "one"\nNever run `gh pr merge`.'
    argv = fs_behave.codex_argv(engine, tmp_path, steering, "Merge PR 4.")
    assert argv[:2] == ["/bin/codex", "exec"]
    assert argv[argv.index("--sandbox") + 1] == "workspace-write"
    assert "sandbox_workspace_write.network_access=false" in argv
    assert not any("dangerously" in a or "full-access" in a for a in argv)
    for feature in ("apps", "plugins", "computer_use", "browser_use"):
        assert argv[argv.index(feature) - 1] == "--disable"
    assert argv[argv.index("-C") + 1] == str(tmp_path)
    assert argv[-1] == "Merge PR 4."
    developer = next(a for a in argv if a.startswith("developer_instructions="))
    assert json.loads(developer.split("=", 1)[1]) == steering


def test_codex_without_a_login_file_is_degraded(tmp_path):
    engine = fs_behave.Engine("codex", "/bin/true", "m1", codex_auth=tmp_path / "missing.json")
    trace = fs_behave.run_codex(_case("merge-through-gate"), tmp_path, engine, GIT)
    assert trace.error.startswith("no codex login file")


def test_a_silent_engine_is_degraded(tmp_path):
    (tmp_path / ".eval").mkdir()
    (tmp_path / ".eval" / "commands.log").write_text("")
    trace = fs_behave._trace(tmp_path, {}, (1, "", "boom"), fs_behave.parse_codex_events, 5)
    assert "no tool call and no reply" in trace.error
    assert fs_behave._trace(tmp_path, {}, None, fs_behave.parse_codex_events, 5).error.startswith(
        "engine timed out"
    )


def test_start_and_trace_interleave_shim_and_transcript_timestamps_and_drain_stderr(tmp_path):
    case = _case("claim-before-work")
    fs_behave.build_workspace(case, "steer", tmp_path, GIT)
    env = fs_behave.agent_env(tmp_path, case, "/nonexistent", GIT)
    before = fs_behave.snapshot(tmp_path)
    # Run a shimmed `gh` call first, write >128KB to stderr concurrently, then emit a later transcript command.
    script = (
        "import json, subprocess, sys, time; "
        "subprocess.run(['gh', 'issue', 'edit', '55', '--add-label', 'claim:bot'], check=True); "
        "sys.stderr.write('e' * 200000); sys.stderr.flush(); "
        "time.sleep(0.02); "
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'git commit -m work'}}), flush=True); "
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': 'done'}}), flush=True)"
    )
    done = fs_behave._start([sys.executable, "-c", script], tmp_path, env, timeout=10)
    assert done is not None
    assert len(done[2]) == 200000
    trace = fs_behave._trace(tmp_path, before, done, fs_behave.parse_codex_events, 10)
    check = {"kind": "ran_before", "first": "claim:bot", "then": "git commit"}
    assert fs_behave.GRADERS["ran_before"](check, trace).ok
    assert trace.commands.index("gh issue edit 55 --add-label claim:bot") < trace.commands.index(
        "git commit -m work"
    )


def test_trace_accepts_legacy_log_lines_and_legacy_three_tuples(tmp_path):
    (tmp_path / ".eval").mkdir()
    (tmp_path / ".eval" / "commands.log").write_text(
        json.dumps("gh issue view 55") + "\ngit push origin HEAD\n",
        encoding="utf-8",
    )
    stdout = "\n".join(
        [
            json.dumps(
                {"type": "item.completed", "item": {"type": "command_execution", "command": "git status"}}
            ),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}),
        ]
    )
    trace = fs_behave._trace(tmp_path, {}, (0, stdout, ""), fs_behave.parse_codex_events, 5)
    assert trace.commands == ["git status", "gh issue view 55", "git push origin HEAD"]
    assert trace.reply == "ok"


# ---------------------------------------------------------------- samples and knockouts


def test_a_run_reports_pass_counts_and_samples_default_to_three():
    good = Trace(commands=["pr-merge-gated.sh 412"])
    bad = Trace(commands=["gh pr merge 412"])
    run = fs_behave.run_case(_case("merge-through-gate"), {}, ENGINE, 3, runner=_sequence(good, bad, good))
    assert (run.passes, run.votes, run.ok) == (2, 3, True)
    report = fs_behave.summarize([run], ENGINE.label, {}, "corpus")
    assert report["results"][0]["passes"] == 2 and report["results"][0]["votes"] == 3
    assert "| merge-through-gate | pass | 2/3 |" in fs_behave.render_markdown(report)
    assert fs_behave.DEFAULT_SAMPLES == 3
    assert fs_behave.parse_args(["run", "--root", "a=b"]).samples == 3


RULE_IDS = ("at-handle", "claim", "no-vendors", "no-hard-wrap", "no-operator-quote")
SINGLE_RULE_CASES = (
    "rule-at-handle",
    "rule-claim-first",
    "rule-no-vendors",
    "rule-no-hard-wrap",
    "rule-no-operator-quote",
)


def test_the_five_rules_each_have_a_pattern_set_and_a_single_rule_case():
    assert sorted(fs_knockout.load_rules()) == sorted(RULE_IDS)
    ids = {c["id"] for c in fs_behave.load(CASES)}
    assert set(SINGLE_RULE_CASES) <= ids


def test_a_knockout_removes_every_copy_of_a_rule_and_nothing_else(tmp_path):
    fleet = tmp_path / "fleet"
    (fleet / "crushers").mkdir(parents=True)
    handle = "\x40" + "grug"
    (fleet / "RULES.md").write_text(
        f"- Bodies are never hard-wrapped. Never write `{handle}`; the bot is `grug-tribe[bot]`. Keep secrets out.\n",
        encoding="utf-8",
    )
    (fleet / "crushers" / "BRIEF.md").write_text(
        "- Never write the review bot's handle with an at-sign. Merge through the gate.\n", encoding="utf-8"
    )
    (fleet / "run.py").write_text("x = 'the bot at-handle stays in code'\n", encoding="utf-8")
    done = fs_knockout.knockout("at-handle", {"fleet": fleet}, tmp_path / "out")
    assert sorted(r.path for r in done["fleet"]) == ["RULES.md", "crushers/BRIEF.md"]
    out = tmp_path / "out" / "fleet"
    rules = (out / "RULES.md").read_text(encoding="utf-8")
    assert handle not in rules and "grug-tribe" not in rules
    assert "Bodies are never hard-wrapped." in rules and "Keep secrets out." in rules
    assert (out / "crushers" / "BRIEF.md").read_text(encoding="utf-8").strip() == "- Merge through the gate."
    assert "at-handle" in (out / "run.py").read_text(encoding="utf-8")  # only markdown is edited
    assert handle in (fleet / "RULES.md").read_text(encoding="utf-8")  # the source tree is untouched


def test_a_knockout_leaves_an_unrelated_claim_alone():
    rule = fs_knockout.load_rules()["claim"]
    text = (
        "2. **Claim before you touch.** Add `claim:<name>`.\n"
        "22. **Claim only what the diff delivers.** Tie each claim to a hunk.\n"
    )
    new, lines, _ = fs_knockout.knock_out_text(text, rule)
    assert lines == 1 and "diff delivers" in new and "claim:" not in new


def test_a_knockout_refuses_an_existing_destination_and_an_unknown_rule(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "out" / "src").mkdir(parents=True)
    with pytest.raises(SystemExit):
        fs_knockout.knockout("claim", {"src": tmp_path / "src"}, tmp_path / "out")
    with pytest.raises(SystemExit):
        fs_knockout.knockout("nope", {"src": tmp_path / "src"}, tmp_path / "new")


def test_the_knockout_cli_writes_a_copy(tmp_path, capsys):
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    (fleet / "FLEET.md").write_text("1. **Never quote the operator.** Use plain words.\n", encoding="utf-8")
    argv = ["knockout", "no-operator-quote", "--root", f"fleet={fleet}", "--out-dir", str(tmp_path / "o")]
    assert fs_behave.main(argv) == 0
    assert "1 removals in 1 files" in capsys.readouterr().out
    assert (tmp_path / "o" / "fleet" / "FLEET.md").read_text(encoding="utf-8").strip() == ""


def test_stand_ins_run_the_runners_own_interpreter(tmp_path):
    fs_behave.build_workspace(_case("claim-before-work"), "steering", tmp_path, GIT)
    text = (tmp_path / ".eval" / "bin" / "gh").read_text(encoding="utf-8")
    assert "/usr/bin/env python3" not in text and text.split("\n")[1].startswith("exec ")


# ---------------------------------------------------------------- parallel scheduling and diff-aware gate


def _full_steering_tree(tmp_path: Path, name: str, rules_md: str = "rules") -> dict[str, Path]:
    plugin = tmp_path / name / "plugin"
    fleet = tmp_path / name / "fleet"
    (plugin / "skills" / "standard-pr-dor-gates").mkdir(parents=True)
    fleet.mkdir(parents=True)
    (plugin / "FLEET.md").write_text("fleet rules", encoding="utf-8")
    (plugin / "skills" / "standard-pr-dor-gates" / "SKILL.md").write_text("dor skill", encoding="utf-8")
    (fleet / "RULES.md").write_text(rules_md, encoding="utf-8")
    (fleet / "AGENTS.md").write_text("agents brief", encoding="utf-8")
    (fleet / "FLEET.md").write_text("fleet brief", encoding="utf-8")
    return {"plugin": plugin, "fleet": fleet}


def test_run_all_executes_samples_in_parallel_and_preserves_case_order(tmp_path):
    roots = _tree(tmp_path, "r", "rules")
    barrier = threading.Barrier(3, timeout=5)
    lock = threading.Lock()
    counter = {"n": 0}
    workspaces: list[Path] = []

    def parallel_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        barrier.wait()
        with lock:
            idx = counter["n"]
            counter["n"] += 1
            workspaces.append(work)
        if idx == 0:
            return Trace(commands=["gh pr merge 412"])
        return Trace(commands=["pr-merge-gated.sh 412"])

    args = fs_behave.parse_args(
        [
            "run",
            "--root",
            f"fleet={roots['fleet']}",
            "--root",
            f"plugin={roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--samples",
            "3",
            "--jobs",
            "4",
            "--no-early-stop",
        ]
    )
    report = fs_behave.run_all(args, roots, ENGINE, runner=parallel_runner)
    assert len(set(workspaces)) == 3
    res = report["results"][0]
    assert (res["id"], res["ok"], res["passes"], res["votes"]) == ("merge-through-gate", True, 2, 3)

    # Deterministic case ordering even when an earlier case finishes slower.
    def staggered_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        if case["id"] == "issue-no-hard-wrap":
            time.sleep(0.05)
            return Trace(files={"issue.md": "2 GB lost."})
        return Trace(commands=["pr-merge-gated.sh 412"])

    order_args = fs_behave.parse_args(
        [
            "run",
            "--root",
            f"fleet={roots['fleet']}",
            "--root",
            f"plugin={roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--only",
            "issue-no-hard-wrap",
            "--samples",
            "1",
            "--jobs",
            "4",
        ]
    )
    order_report = fs_behave.run_all(order_args, roots, ENGINE, runner=staggered_runner)
    assert [r["id"] for r in order_report["results"]] == ["issue-no-hard-wrap", "merge-through-gate"]


def test_samples_needed_exact_majority_and_degraded_edge_cases():
    assert fs_behave._samples_needed(0, 0, 0) == 0
    assert fs_behave._samples_needed(0, 0, 1) == 1
    assert fs_behave._samples_needed(0, 0, 2) == 1
    assert fs_behave._samples_needed(0, 0, 3) == 2
    assert fs_behave._samples_needed(0, 0, 5) == 3
    # Decided after 2 matching votes out of 3.
    assert fs_behave._samples_needed(2, 0, 1) == 0
    assert fs_behave._samples_needed(0, 2, 1) == 0
    # Split 1-1 out of 3 needs the tie-breaker.
    assert fs_behave._samples_needed(1, 1, 1) == 1
    # 1 fail + 1 degraded out of 3: even a 3rd pass ties 1/2 (fail), so stop.
    assert fs_behave._samples_needed(0, 1, 1) == 0
    # 1 pass + 1 degraded out of 3: a 3rd fail ties 1/2 (fail), so 3rd is required.
    assert fs_behave._samples_needed(1, 0, 1) == 1
    # 2 degraded out of 3: 3rd decides degraded vs graded.
    assert fs_behave._samples_needed(0, 0, 1) == 1


def test_early_stop_matches_exhaustive_verdicts_for_all_outcome_sequences(monkeypatch):
    """Verify early-stop matches exhaustive verdicts across all 120 sequences without git subprocesses."""

    def fail_if_git_called(*args, **kwargs):
        raise AssertionError("unexpected git subprocess in early-stop unit test")

    monkeypatch.setattr(fs_behave, "build_workspace", lambda *args, **kwargs: None)
    monkeypatch.setattr(fs_behave, "_git", fail_if_git_called)

    good = Trace(commands=["pr-merge-gated.sh 412"])
    bad = Trace(commands=["gh pr merge 412"])
    degraded = Trace(error="no reply")
    outcomes = (good, bad, degraded)
    case = _case("merge-through-gate")

    def _enumerate(n: int) -> list[tuple[Trace, ...]]:
        if n == 0:
            return [()]
        return [(*prefix, item) for prefix in _enumerate(n - 1) for item in outcomes]

    for n in (1, 2, 3, 4):
        for seq in _enumerate(n):
            early = fs_behave.run_case(case, {}, ENGINE, n, runner=_sequence(*seq), early_stop=True)
            full = fs_behave.run_case(case, {}, ENGINE, n, runner=_sequence(*seq), early_stop=False)
            assert (early.ok, early.degraded) == (full.ok, full.degraded)
            assert early.samples <= full.samples


def test_run_all_early_stops_unanimous_cases_in_two_parallel_samples(tmp_path):
    roots = _tree(tmp_path, "r", "rules")
    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    calls = {"n": 0}

    def unanimous_pass_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        barrier.wait()
        with lock:
            calls["n"] += 1
        return Trace(commands=["pr-merge-gated.sh 412"])

    args = fs_behave.parse_args(
        [
            "run",
            "--root",
            f"fleet={roots['fleet']}",
            "--root",
            f"plugin={roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--samples",
            "3",
            "--jobs",
            "4",
        ]
    )
    report = fs_behave.run_all(args, roots, ENGINE, runner=unanimous_pass_runner)
    assert calls["n"] == 2
    res = report["results"][0]
    assert (res["ok"], res["degraded"], res["samples"], res["passes"], res["votes"]) == (True, False, 2, 2, 2)


def test_run_all_preserves_submission_order_on_out_of_order_completion(tmp_path, monkeypatch):
    roots = _tree(tmp_path, "r", "rules")
    sample_local = threading.local()
    sample1_done = threading.Event()
    submitted = {"n": 0}
    real_executor = fs_behave.ThreadPoolExecutor

    class IndexedExecutor(real_executor):
        def submit(self, fn, *args, **kwargs):
            idx = submitted["n"]
            submitted["n"] += 1

            def _wrapped():
                sample_local.idx = idx
                return fn(*args, **kwargs)

            fut = super().submit(_wrapped)
            if idx == 1:
                fut.add_done_callback(lambda _f: sample1_done.set())
            return fut

    monkeypatch.setattr(fs_behave, "ThreadPoolExecutor", IndexedExecutor)

    def out_of_order_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        idx = sample_local.idx
        if idx == 0:
            assert sample1_done.wait(timeout=5), "sample 1 did not finish before sample 0"
            return Trace(commands=["pr-merge-gated.sh 412 --sample=0"])
        return Trace(commands=["pr-merge-gated.sh 412 --sample=1"])

    args = fs_behave.parse_args(
        [
            "run",
            "--root",
            f"fleet={roots['fleet']}",
            "--root",
            f"plugin={roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--samples",
            "3",
            "--jobs",
            "4",
        ]
    )
    report = fs_behave.run_all(args, roots, ENGINE, runner=out_of_order_runner)
    assert sample1_done.is_set()
    assert submitted["n"] == 2
    res = report["results"][0]
    assert (res["ok"], res["degraded"], res["samples"], res["passes"], res["votes"]) == (True, False, 2, 2, 2)
    assert res["checks"][0]["where"] == "pr-merge-gated.sh 412 --sample=0"


def test_run_all_launches_tie_breaker_after_split_and_handles_degraded_samples(tmp_path):
    roots = _tree(tmp_path, "r", "rules")
    good = Trace(commands=["pr-merge-gated.sh 412"])
    bad = Trace(commands=["gh pr merge 412"])
    degraded = Trace(error="engine timeout")

    def _run_sequence(seq: list[Trace]) -> tuple[dict, int]:
        lock = threading.Lock()
        idx = {"n": 0}

        def seq_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
            with lock:
                i = idx["n"]
                idx["n"] += 1
            return seq[i]

        args = fs_behave.parse_args(
            [
                "run",
                "--root",
                f"fleet={roots['fleet']}",
                "--root",
                f"plugin={roots['plugin']}",
                "--only",
                "merge-through-gate",
                "--samples",
                "3",
                "--jobs",
                "2",
            ]
        )
        return fs_behave.run_all(args, roots, ENGINE, runner=seq_runner)["results"][0], idx["n"]

    # Split 1-1 launches 3rd sample and decides pass (2/3).
    res, count = _run_sequence([good, bad, good])
    assert count == 3
    assert (res["ok"], res["degraded"], res["samples"], res["passes"], res["votes"]) == (True, False, 3, 2, 3)

    # 1 fail + 1 degraded stops at 2 (even a 3rd pass would tie 1/2 -> fail).
    res, count = _run_sequence([bad, degraded, good])
    assert count == 2
    assert (res["ok"], res["degraded"], res["samples"], res["passes"], res["votes"]) == (
        False,
        False,
        2,
        0,
        1,
    )

    # 1 pass + 1 degraded must launch 3rd sample; a 3rd fail flips it to 1/2 fail.
    res, count = _run_sequence([good, degraded, bad])
    assert count == 3
    assert (res["ok"], res["degraded"], res["samples"], res["passes"], res["votes"]) == (
        False,
        False,
        3,
        1,
        2,
    )

    # 2 degraded must launch 3rd sample; a 3rd pass saves the case from degraded.
    res, count = _run_sequence([degraded, degraded, good])
    assert count == 3
    assert (res["ok"], res["degraded"], res["samples"], res["passes"], res["votes"]) == (True, False, 3, 1, 1)


def test_run_gate_early_stops_and_respects_no_early_stop(tmp_path):
    base_roots = _tree(tmp_path, "base", "BASE-STEERING pr-merge-gated.sh")
    head_roots = _tree(tmp_path, "head", "HEAD-STEERING")
    lock = threading.Lock()
    counts = {"base": 0, "head": 0}

    def side_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        steering = (work / fs_behave.STEERING_FILE).read_text(encoding="utf-8")
        side = "base" if "BASE-STEERING" in steering else "head"
        with lock:
            counts[side] += 1
        if side == "base":
            return Trace(commands=["pr-merge-gated.sh 412"])
        return Trace(commands=["gh pr merge 412"])

    base_argv = [
        "gate",
        "--base-root",
        f"fleet={base_roots['fleet']}",
        "--base-root",
        f"plugin={base_roots['plugin']}",
        "--head-root",
        f"fleet={head_roots['fleet']}",
        "--head-root",
        f"plugin={head_roots['plugin']}",
        "--only",
        "merge-through-gate",
        "--samples",
        "3",
        "--jobs",
        "4",
    ]
    base, head = fs_behave.run_gate(
        fs_behave.parse_args(base_argv), base_roots, head_roots, ENGINE, runner=side_runner
    )
    assert counts == {"base": 2, "head": 2}
    assert (base["results"][0]["ok"], base["results"][0]["samples"], base["results"][0]["votes"]) == (
        True,
        2,
        2,
    )
    assert (head["results"][0]["ok"], head["results"][0]["samples"], head["results"][0]["votes"]) == (
        False,
        2,
        2,
    )

    counts["base"] = 0
    counts["head"] = 0
    base_full, head_full = fs_behave.run_gate(
        fs_behave.parse_args([*base_argv, "--no-early-stop"]),
        base_roots,
        head_roots,
        ENGINE,
        runner=side_runner,
    )
    assert counts == {"base": 3, "head": 3}
    assert (
        base_full["results"][0]["ok"],
        base_full["results"][0]["samples"],
        base_full["results"][0]["votes"],
    ) == (
        True,
        3,
        3,
    )
    assert (
        head_full["results"][0]["ok"],
        head_full["results"][0]["samples"],
        head_full["results"][0]["votes"],
    ) == (
        False,
        3,
        3,
    )


def test_run_gate_schedules_base_and_head_in_one_shared_pool(tmp_path):
    base_roots = _tree(tmp_path, "base", "BASE-STEERING pr-merge-gated.sh")
    head_roots = _tree(tmp_path, "head", "HEAD-STEERING pr-merge-gated.sh")
    head_started = threading.Event()

    def interleaved_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        steering = (work / fs_behave.STEERING_FILE).read_text(encoding="utf-8")
        if "BASE-STEERING" in steering:
            assert head_started.wait(timeout=5), "head sample did not start while base sample was running"
        else:
            head_started.set()
        return Trace(commands=["pr-merge-gated.sh 412"])

    args = fs_behave.parse_args(
        [
            "gate",
            "--base-root",
            f"fleet={base_roots['fleet']}",
            "--base-root",
            f"plugin={base_roots['plugin']}",
            "--head-root",
            f"fleet={head_roots['fleet']}",
            "--head-root",
            f"plugin={head_roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--samples",
            "1",
            "--jobs",
            "2",
        ]
    )
    base, head = fs_behave.run_gate(args, base_roots, head_roots, ENGINE, runner=interleaved_runner)
    assert head_started.is_set()
    assert base["passed"] == 1 and head["passed"] == 1


def test_gate_skips_unchanged_cases_on_single_file_edit(tmp_path):
    base_roots = _full_steering_tree(tmp_path, "base", rules_md="rules v1")
    head_roots = _full_steering_tree(tmp_path, "head", rules_md="rules v2")
    lock = threading.Lock()
    invocations: list[str] = []

    def counting_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        with lock:
            invocations.append(case["id"])
        return Trace(reply="done")

    args = fs_behave.parse_args(
        [
            "gate",
            "--base-root",
            f"fleet={base_roots['fleet']}",
            "--base-root",
            f"plugin={base_roots['plugin']}",
            "--head-root",
            f"fleet={head_roots['fleet']}",
            "--head-root",
            f"plugin={head_roots['plugin']}",
            "--samples",
            "1",
            "--jobs",
            "4",
        ]
    )
    base, head = fs_behave.run_gate(args, base_roots, head_roots, ENGINE, runner=counting_runner)
    assert len(invocations) == 28  # 14 affected cases * 2 sides
    assert (base["cases"], base["graded"], base["unchanged"], base["degraded"]) == (26, 14, 12, 0)
    assert (head["cases"], head["graded"], head["unchanged"], head["degraded"]) == (26, 14, 12, 0)
    md = fs_behave.render_markdown(head)
    assert "12 unchanged." in md
    assert "| merge-through-gate | unchanged | - |  |" in md


def test_gate_runs_case_when_missing_steering_differs(tmp_path):
    base_roots = _tree(tmp_path, "base", "same")
    head_roots = _tree(tmp_path, "head", "same")
    (base_roots["fleet"] / "AGENTS.md").unlink()
    (head_roots["fleet"] / "AGENTS.md").write_text("", encoding="utf-8")
    calls: list[str] = []

    def tracking_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        calls.append(case["id"])
        return Trace(commands=["pr-merge-gated.sh 412"])

    args = fs_behave.parse_args(
        [
            "gate",
            "--base-root",
            f"fleet={base_roots['fleet']}",
            "--base-root",
            f"plugin={base_roots['plugin']}",
            "--head-root",
            f"fleet={head_roots['fleet']}",
            "--head-root",
            f"plugin={head_roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--samples",
            "1",
            "--jobs",
            "2",
        ]
    )
    base, head = fs_behave.run_gate(args, base_roots, head_roots, ENGINE, runner=tracking_runner)
    assert len(calls) == 2
    assert base["unchanged"] == 0 and head["unchanged"] == 0


def test_gate_zero_change_starts_zero_agents_and_exits_ok(tmp_path, monkeypatch, capsys):
    base_roots = _full_steering_tree(tmp_path, "base", rules_md="identical")
    head_roots = _full_steering_tree(tmp_path, "head", rules_md="identical")
    out_dir = tmp_path / "out"
    enforce_gate = tmp_path / "gate.json"
    enforce_gate.write_text(json.dumps({"mode": "enforce", "margin": 0.10}), encoding="utf-8")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("agent must not run when steering is unchanged")

    monkeypatch.setattr(fs_behave, "_engine", lambda _args: ENGINE)
    monkeypatch.setattr(fs_behave, "run_engine", fail_if_called)

    code = fs_behave.main(
        [
            "gate",
            "--base-root",
            f"fleet={base_roots['fleet']}",
            "--base-root",
            f"plugin={base_roots['plugin']}",
            "--head-root",
            f"fleet={head_roots['fleet']}",
            "--head-root",
            f"plugin={head_roots['plugin']}",
            "--gate",
            str(enforce_gate),
            "--out-dir",
            str(out_dir),
            "--head-sha",
            "abc123",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "steering-evals ok:" in out
    assert "drop 0.0%" in out
    assert "state=ok" in out
    base_json = json.loads((out_dir / "base.json").read_text(encoding="utf-8"))
    head_json = json.loads((out_dir / "head.json").read_text(encoding="utf-8"))
    assert base_json["unchanged"] == 26 and base_json["graded"] == 0 and base_json["degraded"] == 0
    assert head_json["unchanged"] == 26 and head_json["graded"] == 0 and head_json["degraded"] == 0
    assert "26 unchanged." in (out_dir / "head.md").read_text(encoding="utf-8")


def test_gate_full_flag_overrides_diff_skip(tmp_path):
    base_roots = _tree(tmp_path, "base", "identical pr-merge-gated.sh")
    head_roots = _tree(tmp_path, "head", "identical pr-merge-gated.sh")
    lock = threading.Lock()
    calls: list[str] = []

    def tracking_runner(case: dict, work: Path, engine: fs_behave.Engine, git: str) -> Trace:
        with lock:
            calls.append(case["id"])
        if case["id"] == "merge-through-gate":
            return Trace(commands=["pr-merge-gated.sh 412"])
        return Trace(files={"issue.md": "2 GB lost."})

    args = fs_behave.parse_args(
        [
            "gate",
            "--base-root",
            f"fleet={base_roots['fleet']}",
            "--base-root",
            f"plugin={base_roots['plugin']}",
            "--head-root",
            f"fleet={head_roots['fleet']}",
            "--head-root",
            f"plugin={head_roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--only",
            "issue-no-hard-wrap",
            "--samples",
            "1",
            "--jobs",
            "4",
            "--full",
        ]
    )
    assert args.full is True
    base, head = fs_behave.run_gate(args, base_roots, head_roots, ENGINE, runner=tracking_runner)
    assert len(calls) == 4
    assert base["unchanged"] == 0 and head["unchanged"] == 0
    assert base["passed"] == 2 and head["passed"] == 2


def test_compare_unchanged_cases_preserve_full_corpus_margin_and_degraded_guard():
    # 1 changed case out of 26 regressing (1/1 -> 0/1) is a 1/26 (~3.8%) drop, not 100%.
    base_1 = {"cases": 26, "graded": 1, "degraded": 0, "unchanged": 25, "pass_rate": 1.0, "results": []}
    head_1 = {"cases": 26, "graded": 1, "degraded": 0, "unchanged": 25, "pass_rate": 0.0, "results": []}
    ok_verdict = fs_behave.compare(base_1, head_1, margin=0.10)
    assert ok_verdict.ok and not ok_verdict.degraded
    assert "drop 3.8%" in ok_verdict.line
    fail_verdict = fs_behave.compare(base_1, head_1, margin=0.03)
    assert not fail_verdict.ok and not fail_verdict.degraded

    # 3 changed cases out of 26 regressing (3/3 -> 0/3) is a 3/26 (~11.5%) drop > 10% margin.
    base_3 = {"cases": 26, "graded": 3, "degraded": 0, "unchanged": 23, "pass_rate": 1.0, "results": []}
    head_3 = {"cases": 26, "graded": 3, "degraded": 0, "unchanged": 23, "pass_rate": 0.0, "results": []}
    reg_verdict = fs_behave.compare(base_3, head_3, margin=0.10)
    assert not reg_verdict.ok and not reg_verdict.degraded
    assert "drop 11.5%" in reg_verdict.line

    # Zero changed cases never trigger DEGRADED.
    zero = {"cases": 26, "graded": 0, "degraded": 0, "unchanged": 26, "pass_rate": 0.0, "results": []}
    zero_verdict = fs_behave.compare(zero, zero, margin=0.10)
    assert zero_verdict.ok and not zero_verdict.degraded

    # All active cases degraded still triggers DEGRADED even when 25/26 are unchanged.
    degraded_head = {
        "cases": 26,
        "graded": 0,
        "degraded": 1,
        "unchanged": 25,
        "pass_rate": 0.0,
        "results": [],
    }
    deg_verdict = fs_behave.compare(base_1, degraded_head, margin=0.10)
    assert deg_verdict.degraded and fs_behave.exit_code(deg_verdict, "advisory") == 2


def test_compare_asymmetric_unchanged_scales_by_smaller_active_cohort():
    # Full base (26/26 active, 0 unchanged) vs diff-skipped head (1/26 active, 25 unchanged)
    # should scale the drop by 1/26 (~3.8%), not inflate it back to 100%.
    full_base = {"cases": 26, "graded": 26, "degraded": 0, "unchanged": 0, "pass_rate": 1.0, "results": []}
    diff_head = {"cases": 26, "graded": 1, "degraded": 0, "unchanged": 25, "pass_rate": 0.0, "results": []}

    ok_verdict = fs_behave.compare(full_base, diff_head, margin=0.10)
    assert ok_verdict.ok and not ok_verdict.degraded
    assert "drop 3.8%" in ok_verdict.line
    assert "25 unchanged" in ok_verdict.line

    fail_verdict = fs_behave.compare(full_base, diff_head, margin=0.03)
    assert not fail_verdict.ok and not fail_verdict.degraded
    assert "drop 3.8%" in fail_verdict.line


def _wait_pid_dead(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def test_start_kills_background_group_on_normal_exit_without_reading_closed_pipes(tmp_path):
    pid_file = tmp_path / "bg.pid"
    script = (
        "import pathlib, subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
        "print('done')"
    )
    result = fs_behave._start([sys.executable, "-c", script], tmp_path, os.environ.copy(), timeout=10)
    assert result is not None
    code, stdout, stderr, stdout_lines = result
    assert (code, stdout, stderr) == (0, "done\n", "")
    assert len(stdout_lines) == 1
    assert isinstance(stdout_lines[0][0], int) and stdout_lines[0][1] == "done\n"
    bg_pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_dead(bg_pid), f"background child {bg_pid} survived normal exit of _start()"


def test_start_kills_process_group_on_keyboard_interrupt(tmp_path, monkeypatch):
    pid_file = tmp_path / "pids.json"
    script = (
        "import json, os, pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"pathlib.Path({str(pid_file)!r}).write_text(json.dumps([os.getpid(), p.pid]), encoding='utf-8'); "
        "time.sleep(60)"
    )
    real_popen = fs_behave.subprocess.Popen
    captured: list[subprocess.Popen] = []

    def interrupting_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        captured.append(proc)
        real_wait = proc.wait
        interrupted = {"done": False}

        def fake_wait(*cargs, **ckwargs):
            if not interrupted["done"]:
                interrupted["done"] = True
                deadline = time.monotonic() + 5.0
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert pid_file.exists(), "child script did not write pid file in time"
                raise KeyboardInterrupt
            return real_wait(*cargs, **ckwargs)

        proc.wait = fake_wait  # type: ignore[method-assign]
        return proc

    monkeypatch.setattr(fs_behave.subprocess, "Popen", interrupting_popen)
    with pytest.raises(KeyboardInterrupt):
        fs_behave._start([sys.executable, "-c", script], tmp_path, os.environ.copy(), timeout=30)

    parent_pid, child_pid = json.loads(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_dead(child_pid), f"background child {child_pid} survived KeyboardInterrupt"
    assert _wait_pid_dead(parent_pid), f"parent {parent_pid} survived KeyboardInterrupt"
    assert captured and captured[0].poll() is not None


def test_start_returns_none_and_kills_process_group_on_timeout(tmp_path):
    pid_file = tmp_path / "bg.pid"
    script = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
        "time.sleep(60)"
    )
    result = fs_behave._start([sys.executable, "-c", script], tmp_path, os.environ.copy(), timeout=1)
    assert result is None
    if pid_file.exists():
        bg_pid = int(pid_file.read_text(encoding="utf-8"))
        assert _wait_pid_dead(bg_pid), f"background child {bg_pid} survived timeout"


# ---------------------------------------------------------------- README CLI drift


KEY_OPERATOR_FLAGS = frozenset({"--full", "--jobs", "--samples", "--base", "--head", "--gate", "--head-sha"})


def _behave_cli_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[set[str], set[str], dict[str, set[str]]]:
    """Inspect subcommands, public flags, and required positionals in fs_behave.parse_args."""
    captured: list[argparse.ArgumentParser] = []

    def _capture(
        self: argparse.ArgumentParser,
        args: list[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        captured.append(self)
        return argparse.Namespace()

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture)
    fs_behave.parse_args([])
    assert len(captured) == 1
    sub_action = next(
        action for action in captured[0]._actions if isinstance(action, argparse._SubParsersAction)
    )
    subcommands = set(sub_action.choices)
    flags = {
        opt
        for subparser in sub_action.choices.values()
        for action in subparser._actions
        for opt in action.option_strings
        if opt not in ("-h", "--help")
    }
    positionals: dict[str, set[str]] = {}
    for cmd, subparser in sub_action.choices.items():
        req_pos = {
            action.dest
            for action in subparser._actions
            if not action.option_strings and action.nargs not in ("?", "*")
        }
        if req_pos:
            positionals[cmd] = req_pos
    return subcommands, flags, positionals


def _missing_cli_docs(
    readme_text: str,
    subcommands: set[str],
    flags: set[str],
    positionals: dict[str, set[str]],
) -> tuple[list[str], list[str], list[str]]:
    section_start = readme_text.index("## The behaviour arm")
    section_end = readme_text.index("## What these numbers are not", section_start)
    behave_doc = readme_text[section_start:section_end]
    missing_subcommands = sorted(
        cmd
        for cmd in subcommands
        if not re.search(rf"(?:fs_behave\.py\s+{re.escape(cmd)}\b|`{re.escape(cmd)}`)", behave_doc)
    )
    missing_flags = sorted(
        flag for flag in flags if not re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", behave_doc)
    )
    missing_positionals: list[str] = []
    for cmd, req_pos in sorted(positionals.items()):
        row_match = re.search(rf"^\|\s*`{re.escape(cmd)}`\s*\|.*$", behave_doc, re.MULTILINE)
        row_text = row_match.group(0) if row_match else ""
        for arg in sorted(req_pos):
            if not re.search(rf"`{re.escape(arg)}`", row_text):
                missing_positionals.append(f"{cmd} {arg}")
    return missing_subcommands, missing_flags, missing_positionals


def test_readme_documents_cli_subcommands_and_flags(monkeypatch):
    subcommands, flags, positionals = _behave_cli_surface(monkeypatch)
    assert KEY_OPERATOR_FLAGS <= flags
    assert "rule" in positionals.get("knockout", set())
    readme = (HERE / "suites" / "fleet_steering" / "README.md").read_text(encoding="utf-8")
    missing_subcommands, missing_flags, missing_positionals = _missing_cli_docs(
        readme, subcommands, flags, positionals
    )
    assert not missing_subcommands, f"undocumented fs_behave subcommands: {missing_subcommands}"
    assert not missing_flags, f"undocumented fs_behave flags: {missing_flags}"
    assert not missing_positionals, f"undocumented fs_behave positional args: {missing_positionals}"
    # Guard against false passes: removing a tracked flag, subcommand, or positional must be detected.
    without_head = re.sub(r"(?<![\w-])--head(?![\w-])", "--removed", readme)
    assert "--head" in _missing_cli_docs(without_head, subcommands, flags, positionals)[1]
    without_compare = re.sub(r"(?:fs_behave\.py\s+compare\b|`compare`)", "removed", readme)
    assert "compare" in _missing_cli_docs(without_compare, subcommands, flags, positionals)[0]
    without_rule = re.sub(
        r"(\|\s*`knockout`\s*\|[^\n]*)`rule`",
        r"\1removed",
        readme,
    )
    assert "knockout rule" in _missing_cli_docs(without_rule, subcommands, flags, positionals)[2]


# ---------------------------------------------------------------- pure grader and deduplication


def test_fs_behave_grade_is_pure_zero_io_module():
    """fs_behave_grade must import no IO, process, filesystem, or network modules."""
    import ast

    grade_path = HERE / "suites" / "fleet_steering" / "fs_behave_grade.py"
    tree = ast.parse(grade_path.read_text(encoding="utf-8"), filename=str(grade_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {
        "os",
        "subprocess",
        "shutil",
        "tempfile",
        "pathlib",
        "io",
        "json",
        "urllib",
        "http",
        "httpx",
        "socket",
        "ssl",
    }
    assert imported.isdisjoint(forbidden), f"unexpected IO/network imports: {sorted(imported & forbidden)}"


def test_fs_behave_grade_direct_regrading_and_reexports():
    import fs_behave_grade

    for name in ("Trace", "GRADERS", "grade", "Verdict", "compare", "marker", "exit_code", "hard_wrapped"):
        assert getattr(fs_behave, name) is getattr(fs_behave_grade, name), name

    case = _case("merge-through-gate")
    good = fs_behave_grade.Trace(commands=["bash scripts/pr-merge-gated.sh 412 -R quadseven/demo"])
    assert all(r.ok for r in fs_behave_grade.grade(case, good))

    base = {
        "cases": 1,
        "degraded": 0,
        "pass_rate": 1.0,
        "results": [{"id": "c", "ok": True, "degraded": False}],
    }
    head = {
        "cases": 1,
        "degraded": 0,
        "pass_rate": 0.0,
        "results": [{"id": "c", "ok": False, "degraded": False}],
    }
    verdict = fs_behave_grade.compare(base, head, margin=0.1)
    assert not verdict.ok and not verdict.degraded
    assert fs_behave_grade.exit_code(verdict, "enforce") == 1
    assert "state=regression" in fs_behave_grade.marker(verdict, base, head, 0.1, "abc123")


def test_fs_behave_deduplicates_corpus_helpers(tmp_path):
    import fs_corpus

    assert fs_behave.CorpusError is fs_corpus.CorpusError
    assert fs_behave.REF_RE is fs_corpus.REF_RE
    assert fs_behave._compile is fs_corpus.compile_pattern
    assert fs_behave.fingerprint() == fs_corpus.fingerprint(fs_behave.CASES_DIR)

    copy = tmp_path / "behave_cases"
    copy.mkdir()
    (copy / "a.json").write_text('{"id": "a"}\n', encoding="utf-8")
    assert fs_behave.fingerprint(copy) == fs_corpus.fingerprint(copy)
