"""The fleet steering eval suite: corpus, grader and the acceptance case.

The ticket's acceptance is that a pull request deleting the bot-identity rule
from RULES.md fails the eval. `test_deleting_the_bot_identity_rule_fails` is
that check, run against a synthetic steering tree so it needs no private
checkout.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import fs_corpus
import fs_engine
import fs_grade
import fs_paths
import fs_runner
import http_client
import pytest

HERE = Path(__file__).resolve().parent.parent
SUITE = HERE / "suites" / "fleet_steering"
CASES = SUITE / "cases"
AT_GRUG = "\x40" + "grug"


def test_static_runner_without_site_packages(tmp_path):
    runner = [sys.executable, "-E", "-S", str(SUITE / "fs_runner.py")]
    fingerprint = subprocess.run([*runner, "--fingerprint"], capture_output=True, text=True)
    assert fingerprint.returncode == 0, fingerprint.stderr
    assert fingerprint.stdout.strip() == fs_corpus.fingerprint(CASES)

    # An empty root must reach the grader and fail the selected case.
    check = subprocess.run(
        [
            *runner,
            "--root",
            str(tmp_path),
            "--check",
            "--only",
            "owner-write-hook",
            "--min-cases",
            "1",
            "--no-baseline",
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 1
    assert "0/1 cases pass" in check.stdout
    assert "FAIL owner-write-hook" in check.stderr


def test_live_timeout_matches_engine_default():
    assert fs_runner.parse_args([]).engine_timeout == fs_engine.DEFAULT_TIMEOUT == 120
    assert fs_runner.parse_args(["--engine-timeout", "9"]).engine_timeout == 9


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


def test_order_scans_all_candidates_across_reversed_root_orders(tmp_path):
    root_a = tmp_path / "alpha"
    root_b = tmp_path / "beta"
    root_a.mkdir()
    root_b.mkdir()
    (root_a / "BRIEF.md").write_text("Then code.\nPlan first.\n", encoding="utf-8")
    (root_b / "BRIEF.md").write_text("Plan first.\nThen code.\n", encoding="utf-8")
    case = {
        "id": "x",
        "title": "x",
        "checks": [{"kind": "order", "path": "BRIEF.md", "patterns": ["Plan", "code"]}],
    }
    forward = fs_grade.grade_case(case, fs_runner.collect_roots([root_a, root_b]))
    backward = fs_grade.grade_case(case, fs_runner.collect_roots([root_b, root_a]))
    assert forward.ok and forward.checks[0].where == "beta/BRIEF.md"
    assert backward.ok and backward.checks[0].where == "beta/BRIEF.md"

    # When no candidate is in order, report the first out-of-order file over missing-pattern candidates.
    out_of_order = _file("alpha", "BRIEF.md", "Then code.\nPlan first.\n")
    missing_one = _file("beta", "BRIEF.md", "Plan first.\n")
    res_first = fs_grade.grade_case(case, _index(out_of_order, missing_one))
    res_second = fs_grade.grade_case(case, _index(missing_one, out_of_order))
    assert not res_first.ok and res_first.checks[0].where == "alpha/BRIEF.md"
    assert "out of order" in res_first.checks[0].detail
    assert not res_second.ok and res_second.checks[0].where == "alpha/BRIEF.md"
    assert "out of order" in res_second.checks[0].detail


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

    opened: list[tuple[object, int | None]] = []
    scanned_count = 0
    real_open = os.open
    real_scandir = os.scandir

    def recording_open(path, flags, *args, **kwargs):
        opened.append((path, kwargs.get("dir_fd")))
        return real_open(path, flags, *args, **kwargs)

    def recording_scandir(path="."):
        nonlocal scanned_count
        scanned_count += 1
        return real_scandir(path)

    _patch_os_open(monkeypatch, recording_open)
    _patch_os_scandir(monkeypatch, recording_scandir)

    files = fs_runner.collect_roots([root, skipped_root])
    assert [(f.root, f.path) for f in files] == [("fleet", "RULES.md")]
    assert scanned_count == 1
    assert all(str(skipped_root) not in str(path) for path, _ in opened)
    assert all(str(path) not in fs_runner.SKIP_DIRS for path, _ in opened)
    assert all(str(path) not in {"lib", "pkg", "objects"} for path, _ in opened)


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


class _KeepAliveMockServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, handler_fn: Callable[[str, int], tuple[int, dict, bool, bool]]):
        self.handler_fn = handler_fn
        self.lock = threading.Lock()
        self.accepted_connections = 0
        self.requests_handled = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.closed_connection_event = threading.Event()
        super().__init__(("127.0.0.1", 0), _KeepAliveHandler)

    def get_request(self):
        sock, addr = super().get_request()
        with self.lock:
            self.accepted_connections += 1
        return sock, addr

    def shutdown_request(self, request):
        super().shutdown_request(request)
        self.closed_connection_event.set()


class _KeepAliveHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        server: _KeepAliveMockServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = payload.get("messages", [{}])[-1].get("content", "")

        with server.lock:
            server.requests_handled += 1
            req_num = server.requests_handled
            server.in_flight += 1
            server.max_in_flight = max(server.max_in_flight, server.in_flight)
        try:
            status, body_obj, send_close, drop_after = server.handler_fn(prompt, req_num)
        finally:
            with server.lock:
                server.in_flight -= 1

        raw = body_obj if isinstance(body_obj, bytes) else json.dumps(body_obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if send_close:
            self.send_header("Connection", "close")
            self.close_connection = True
        elif drop_after:
            # Close the socket after responding without telling the client.
            self.close_connection = True
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()


@contextmanager
def _mock_keepalive_server(handler_fn: Callable[[str, int], tuple[int, dict | bytes, bool, bool]]):
    server = _KeepAliveMockServer(handler_fn)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield server, f"http://{host}:{port}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _synthetic_live_cases(count: int) -> list[dict]:
    return [
        {
            "id": f"case-{i:02d}",
            "title": f"Case {i:02d}",
            "prompt": f"prompt-{i:02d}",
            "checks": [{"kind": "exists", "path": "RULES.md"}],
            "answer": {"require": [f"answer-{i:02d}"], "forbid": ["forbidden-token"]},
        }
        for i in range(count)
    ]


def _reply_body(text: str) -> dict:
    return {"choices": [{"message": {"content": text}}]}


def test_parse_args_jobs_default_and_clamping():
    default_args = fs_runner.parse_args([])
    assert default_args.jobs == 4

    def handler(prompt: str, _req_num: int):
        return 200, _reply_body(prompt.replace("prompt-", "answer-")), False, False

    cases = _synthetic_live_cases(3)
    index = _index(_file("fleet", "RULES.md", "rule\n"))
    with _mock_keepalive_server(handler) as (server, url):
        args = fs_runner.parse_args(["--engine-url", url, "--engine-model", "m", "--jobs", "0"])
        live = fs_runner.run_live(cases, index, args)
        assert list(live.keys()) == [c["id"] for c in cases]
        assert all(c.ok for checks in live.values() for c in checks)
        assert server.accepted_connections == 1
        assert server.max_in_flight == 1


def test_run_live_concurrent_speedup_and_connection_reuse():
    delay = 0.04
    cases = _synthetic_live_cases(18)
    index = _index(_file("fleet", "RULES.md", "rule\n"))

    def handler(prompt: str, _req_num: int):
        time.sleep(delay)
        return 200, _reply_body(prompt.replace("prompt-", "answer-")), False, False

    with _mock_keepalive_server(handler) as (serial_srv, serial_url):
        serial_args = fs_runner.parse_args(["--engine-url", serial_url, "--engine-model", "m", "--jobs", "1"])
        t0 = time.perf_counter()
        serial_live = fs_runner.run_live(cases, index, serial_args)
        serial_elapsed = time.perf_counter() - t0
        serial_conns = serial_srv.accepted_connections

    with _mock_keepalive_server(handler) as (par_srv, par_url):
        par_args = fs_runner.parse_args(["--engine-url", par_url, "--engine-model", "m", "--jobs", "6"])
        t0 = time.perf_counter()
        par_live = fs_runner.run_live(cases, index, par_args)
        par_elapsed = time.perf_counter() - t0
        par_conns = par_srv.accepted_connections
        max_in_flight = par_srv.max_in_flight

    assert serial_conns == 1
    assert 1 <= par_conns <= 6
    assert par_conns < len(cases)
    assert max_in_flight >= 2
    assert serial_elapsed / par_elapsed >= 2.5
    assert list(par_live.keys()) == [c["id"] for c in cases]
    assert par_live == serial_live


def _assert_partial_http_error_results(
    res: dict[str, list], expected_ids: list[str], failed_ids: set[str]
) -> None:
    assert list(res.keys()) == expected_ids
    for case_id in expected_ids:
        checks = res[case_id]
        if case_id in failed_ids:
            assert len(checks) == 1
            assert checks[0].kind == "engine"
            assert checks[0].ok is False
            assert "HTTP 503" in checks[0].detail
        else:
            assert all(check.ok for check in checks)


def test_run_live_deterministic_parity_with_partial_http_errors():
    cases = _synthetic_live_cases(10)
    index = _index(_file("fleet", "RULES.md", "rule\n"))
    failing_prompts = {"prompt-02", "prompt-07"}

    def handler(prompt: str, _req_num: int):
        # Vary latency so out-of-order completion happens under concurrency.
        case_num = int(prompt.split("-")[1])
        time.sleep(0.005 * ((10 - case_num) % 4))
        if prompt in failing_prompts:
            return 503, {"error": "overloaded"}, False, False
        return 200, _reply_body(prompt.replace("prompt-", "answer-")), False, False

    with _mock_keepalive_server(handler) as (_srv, url):
        args_1 = fs_runner.parse_args(["--engine-url", url, "--engine-model", "m", "--jobs", "1"])
        args_4 = fs_runner.parse_args(["--engine-url", url, "--engine-model", "m", "--jobs", "4"])
        res_1 = fs_runner.run_live(cases, index, args_1)
        res_4 = fs_runner.run_live(cases, index, args_4)

    assert res_4 == res_1
    _assert_partial_http_error_results(res_4, [c["id"] for c in cases], {"case-02", "case-07"})


def test_http_connection_pool_recovers_once_from_stale_keepalive_socket():
    def handler(_prompt: str, req_num: int):
        # First reply drops the TCP socket silently; second stays open.
        return 200, _reply_body(f"ok-{req_num}"), False, req_num == 1

    with _mock_keepalive_server(handler) as (server, url):
        with fs_engine.HttpConnectionPool() as pool:
            first = fs_engine.complete(url, "m", [{"role": "user", "content": "1"}], transport=pool.post)
            assert first == "ok-1"
            assert server.closed_connection_event.wait(timeout=2.0)
            second = fs_engine.complete(url, "m", [{"role": "user", "content": "2"}], transport=pool.post)
            assert second == "ok-2"
        assert server.accepted_connections == 2


def test_http_connection_pool_validates_urls():
    with fs_engine.HttpConnectionPool() as pool:
        with pytest.raises(ValueError, match="got scheme 'file'"):
            pool.post("file:///tmp/canary.json", {}, {}, timeout=5)
        with pytest.raises(ValueError, match="must include a hostname"):
            pool.post("http:///v1/chat/completions", {}, {}, timeout=5)
        assert pool.is_closed is False


def test_http_connection_pool_evicts_on_connection_close():
    def handler(prompt: str, _req_num: int):
        closing = prompt == "close-me"
        return 200, _reply_body("closing" if closing else "ok"), closing, False

    with _mock_keepalive_server(handler) as (server, url):
        with fs_engine.HttpConnectionPool() as pool:
            first = fs_engine.complete(
                url, "m", [{"role": "user", "content": "close-me"}], transport=pool.post
            )
            assert first == "closing"
            assert server.accepted_connections == 1
            second = fs_engine.complete(url, "m", [{"role": "user", "content": "ok"}], transport=pool.post)
            assert second == "ok"
            assert server.accepted_connections == 2


def test_http_connection_pool_handles_non_2xx_and_stays_usable():
    def handler(prompt: str, _req_num: int):
        if prompt == "fail-me":
            return 502, {"error": "bad gateway"}, False, False
        return 200, _reply_body("ok"), False, False

    with _mock_keepalive_server(handler) as (_server, url):
        with fs_engine.HttpConnectionPool() as pool:
            with pytest.raises(http_client.HTTPStatusError, match="HTTP 502"):
                fs_engine.complete(url, "m", [{"role": "user", "content": "fail-me"}], transport=pool.post)
            reply = fs_engine.complete(url, "m", [{"role": "user", "content": "ok"}], transport=pool.post)
            assert reply == "ok"


def test_http_connection_pool_handles_malformed_json_and_stays_usable():
    def handler(prompt: str, _req_num: int):
        if prompt == "bad-json":
            return 200, b"{not-json", False, False
        return 200, _reply_body("ok"), False, False

    with _mock_keepalive_server(handler) as (_server, url):
        with fs_engine.HttpConnectionPool() as pool:
            with pytest.raises(json.JSONDecodeError):
                fs_engine.complete(url, "m", [{"role": "user", "content": "bad-json"}], transport=pool.post)
            reply = fs_engine.complete(url, "m", [{"role": "user", "content": "ok"}], transport=pool.post)
            assert reply == "ok"


def test_http_connection_pool_closes_all_connections_cleanly_on_exit():
    def handler(_prompt: str, _req_num: int):
        return 200, _reply_body("ok"), False, False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        with _mock_keepalive_server(handler) as (_server, url):
            cases = _synthetic_live_cases(8)
            index = _index(_file("fleet", "RULES.md", "rule\n"))
            args = fs_runner.parse_args(["--engine-url", url, "--engine-model", "m", "--jobs", "4"])
            fs_runner.run_live(cases, index, args)

            # Also verify cleanup when an exception exits the pool context.
            pool = fs_engine.HttpConnectionPool()
            with pytest.raises(RuntimeError, match="boom"):
                with pool:
                    pool.post(url, {"messages": [{"role": "user", "content": "x"}]}, {}, timeout=5)
                    assert pool.is_closed is False
                    raise RuntimeError("boom")
            assert pool.is_closed is True
        gc.collect()

    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert resource_warnings == []


def test_http_connection_pool_logs_close_errors_at_debug(caplog):
    closed: list[str] = []

    class _FlakyClient:
        is_closed = False

        def close(self) -> None:
            closed.append("client")
            raise OSError("socket already closed")

    pool = fs_engine.HttpConnectionPool()
    pool.close()
    pool._client = _FlakyClient()  # type: ignore[assignment]

    with caplog.at_level(logging.DEBUG, logger=http_client.__name__):
        pool.close()

    assert closed == ["client"]
    assert len(caplog.records) == 1
    assert "ignoring error closing pooled HTTP client" in caplog.records[0].message


def _unique_globs(cases: list[dict]) -> set[str]:
    globs: set[str] = set()
    for case in cases:
        for check in case["checks"]:
            if "any_of" in check:
                globs.update(option["path"] for option in check["any_of"])
            else:
                globs.add(check["path"])
    return globs


def _count_matches(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    counts = [0]
    lock = threading.Lock()
    real_matches = fs_grade._matches

    def counting_matches(glob: str, file: fs_grade.File) -> bool:
        with lock:
            counts[0] += 1
        return real_matches(glob, file)

    monkeypatch.setattr(fs_grade, "_matches", counting_matches)
    return counts


def test_file_names_precomputed_frozen_hashable_and_compatible():
    file_pos = fs_grade.File("fleet", "nested/RULES.md", "rule\n")
    file_kw = fs_grade.File(root="fleet", path="nested/RULES.md", text="rule\n")

    assert file_pos == file_kw
    assert hash(file_pos) == hash(file_kw)
    assert len({file_pos, file_kw}) == 1
    assert file_pos.names == ("nested/RULES.md", "fleet/nested/RULES.md", "RULES.md")
    assert file_pos.names is file_pos.names
    assert "names=" not in repr(file_pos)

    for attr, value in (("names", ("other",)), ("path", "other.md")):
        with pytest.raises(FrozenInstanceError):
            setattr(file_pos, attr, value)


def test_file_index_returns_defensive_copies_and_snapshots_input():
    source = [
        _file("fleet", "RULES.md", "rule\n"),
        _file("fleet", "AGENTS.md", "agent\n"),
    ]
    index = fs_grade.FileIndex(source)
    source.append(_file("fleet", "EXTRA.md", "extra\n"))

    assert len(index) == 2
    first = index.files_for("*.md")
    assert [f.path for f in first] == ["RULES.md", "AGENTS.md"]

    first.clear()
    second = fs_grade.files_for(index, "*.md")
    assert [f.path for f in second] == ["RULES.md", "AGENTS.md"]
    assert first is not second


def test_file_index_matches_plain_list_in_grade_cases_and_context_for():
    cases = fs_corpus.load(CASES)
    files = fs_runner.collect_roots([HERE])
    index = fs_grade.FileIndex(files)

    expected_results = [fs_grade.grade_case(case, files) for case in cases]
    assert fs_grade.grade_cases(cases, files) == expected_results
    assert fs_grade.grade_cases(cases, index) == expected_results

    expected_contexts = [fs_runner.context_for(case, files) for case in cases]
    cached_contexts = [fs_runner.context_for(case, index) for case in cases]
    assert cached_contexts == expected_contexts


def test_file_index_concurrent_access_is_thread_safe_and_scans_once(monkeypatch):
    files = [
        _file("fleet", "RULES.md", "rule\n"),
        _file("fleet", "AGENTS.md", "agent\n"),
        _file("fleet", "hooks/hooks.json", "{}\n"),
    ]
    index = fs_grade.FileIndex(files)
    globs = ("RULES.md", "**/*.md", "hooks/hooks.json", "missing/*.txt")
    expected = {g: fs_grade.files_for(files, g) for g in globs}
    counts = _count_matches(monkeypatch)

    workers = 8
    barrier = threading.Barrier(workers)

    def worker() -> dict[str, list[fs_grade.File]]:
        barrier.wait()
        return {g: index.files_for(g) for g in globs}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = [future.result() for future in [executor.submit(worker) for _ in range(workers)]]

    assert all(result == expected for result in results)
    assert counts[0] == len(globs) * len(files)


def test_grade_cases_scans_once_per_unique_glob(monkeypatch):
    cases = fs_corpus.load(CASES)
    files = [
        _file("fleet", "RULES.md", "rule\n"),
        _file("fleet", "AGENTS.md", "agent\n"),
        _file("fleet", "FLEET.md", "fleet\n"),
    ]
    unique_globs = _unique_globs(cases)
    counts = _count_matches(monkeypatch)

    results = fs_grade.grade_cases(cases, files)
    assert len(results) == len(cases)
    assert counts[0] == len(unique_globs) * len(files)


def test_run_live_scans_once_per_unique_glob(monkeypatch):
    cases = _synthetic_live_cases(8)
    files = [
        _file("fleet", "RULES.md", "rule\n"),
        _file("fleet", "AGENTS.md", "agent\n"),
    ]
    unique_globs = _unique_globs(cases)
    counts = _count_matches(monkeypatch)

    def handler(prompt: str, _req_num: int):
        return 200, _reply_body(prompt.replace("prompt-", "answer-")), False, False

    with _mock_keepalive_server(handler) as (_srv, url):
        args = fs_runner.parse_args(["--engine-url", url, "--engine-model", "m", "--jobs", "4"])
        live = fs_runner.run_live(cases, files, args)

    assert len(live) == len(cases)
    assert counts[0] == len(unique_globs) * len(files)


def test_main_shares_file_index_across_grade_cases_and_run_live(tmp_path, monkeypatch):
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("rule\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("agent\n", encoding="utf-8")
    cases = fs_corpus.load(CASES)
    unique_globs = _unique_globs(cases)
    counts = _count_matches(monkeypatch)

    def handler(_prompt: str, _req_num: int):
        return 200, _reply_body("ok"), False, False

    with _mock_keepalive_server(handler) as (_srv, url):
        code = fs_runner.main(
            [
                "--root",
                str(root),
                "--no-baseline",
                "--min-cases",
                "1",
                "--engine-url",
                url,
                "--engine-model",
                "m",
                "--jobs",
                "4",
            ]
        )

    assert code == 0
    assert counts[0] == len(unique_globs) * 2


def _patch_os_open(monkeypatch: pytest.MonkeyPatch, wrapper: Callable[..., int]) -> None:
    real_open = os.open
    monkeypatch.setattr(fs_paths.os, "open", wrapper)
    if real_open in os.supports_dir_fd:
        monkeypatch.setattr(fs_paths.os, "supports_dir_fd", (os.supports_dir_fd - {real_open}) | {wrapper})


def _patch_os_scandir(monkeypatch: pytest.MonkeyPatch, wrapper: Callable[..., object]) -> None:
    real_scandir = os.scandir
    monkeypatch.setattr(fs_paths.os, "scandir", wrapper)
    if real_scandir in os.supports_fd:
        monkeypatch.setattr(fs_paths.os, "supports_fd", (os.supports_fd - {real_scandir}) | {wrapper})


def test_matches_globs_and_case_globs_helpers():
    case = {
        "id": "c1",
        "title": "c1",
        "checks": [
            {"kind": "require", "path": "RULES.md", "pattern": "a"},
            {
                "kind": "any_of",
                "any_of": [
                    {"path": "fleet/nested/*.md", "pattern": "b"},
                    {"path": "RULES.md", "pattern": "c"},
                ],
            },
            {"kind": "exists", "path": "hooks/hooks.json"},
        ],
    }
    assert fs_grade.case_globs(case) == ("RULES.md", "fleet/nested/*.md", "hooks/hooks.json")
    assert fs_grade.cases_globs([case, case]) == ("RULES.md", "fleet/nested/*.md", "hooks/hooks.json")
    assert fs_grade.matches_globs("fleet", "sub/RULES.md", ("RULES.md",))
    assert fs_grade.matches_globs("fleet", "nested/BRIEF.md", ("fleet/nested/*.md",))
    assert fs_grade.matches_globs("fleet", "hooks/hooks.json", ("hooks/hooks.json",))
    assert not fs_grade.matches_globs("fleet", "other.txt", ("RULES.md", "hooks/hooks.json"))
    assert not fs_grade.matches_globs("fleet", "RULES.md", ())


def test_collect_roots_globs_filtering_parity_with_grade_cases_and_context_for():
    cases = fs_corpus.load(CASES)
    globs = fs_grade.cases_globs(cases)

    full_files = fs_runner.collect_roots([HERE])
    filtered_files = fs_runner.collect_roots([HERE], globs=globs)

    assert len(filtered_files) < len(full_files)
    assert filtered_files == [f for f in full_files if fs_grade.matches_globs(f.root, f.path, globs)]
    assert fs_grade.grade_cases(cases, filtered_files) == fs_grade.grade_cases(cases, full_files)
    assert [fs_runner.context_for(c, filtered_files) for c in cases] == [
        fs_runner.context_for(c, full_files) for c in cases
    ]
    assert fs_runner.collect_roots([HERE], globs=()) == []


def test_main_only_subset_opens_only_matching_files(tmp_path, monkeypatch):
    root = tmp_path / "fleet"
    (root / "noise").mkdir(parents=True)
    (root / "RULES.md").write_text(
        "`gh` and `git` act as the App bot automatically. Never run `gh auth login`.\n", encoding="utf-8"
    )
    (root / "FLEET.md").write_text(
        "1. Identity is the App bot. Never run `gh auth login`.\n", encoding="utf-8"
    )
    (root / "AGENTS.md").write_text(
        "`gh` and `git` act as your own GitHub App bot. Never run `gh auth login`.\n", encoding="utf-8"
    )
    for i in range(25):
        (root / "noise" / f"ignored_{i}.txt").write_text(f"noise {i}\n", encoding="utf-8")

    opened_files: list[str] = []
    real_open = os.open
    o_dir = getattr(os, "O_DIRECTORY", 0)

    def tracking_open(path, flags, *args, **kwargs):
        if not (flags & o_dir):
            opened_files.append(Path(str(path)).name)
        return real_open(path, flags, *args, **kwargs)

    _patch_os_open(monkeypatch, tracking_open)

    code = fs_runner.main(
        [
            "--root",
            str(root),
            "--only",
            "bot-identity",
            "--no-baseline",
            "--min-cases",
            "1",
            "--check",
        ]
    )
    assert code == 0
    assert set(opened_files) == {"RULES.md", "FLEET.md", "AGENTS.md"}


def test_walk_contained_texts_dir_fd_containment_and_fd_cleanup(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    canary = outside / "secret.md"
    canary.write_text("SECRET\n", encoding="utf-8")

    root = tmp_path / "fleet"
    (root / "a" / "b" / "c").mkdir(parents=True)
    (root / "a" / "b" / "c" / "RULES.md").write_text("deep\n", encoding="utf-8")
    (root / "a" / "link.md").symlink_to(canary)
    (root / "a" / "dir-link").symlink_to(outside)

    opened_fds: list[int] = []
    dir_fd_opens = 0
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    real_open = os.open

    def tracking_open(path, flags, *args, **kwargs):
        nonlocal dir_fd_opens
        if "dir_fd" in kwargs and kwargs["dir_fd"] is not None:
            dir_fd_opens += 1
            if nofollow_flag:
                assert flags & nofollow_flag
        fd = real_open(path, flags, *args, **kwargs)
        opened_fds.append(fd)
        return fd

    _patch_os_open(monkeypatch, tracking_open)

    entries = list(fs_paths.walk_contained_texts(root, skip_dirs=fs_runner.SKIP_DIRS))
    assert entries == [(("a", "b", "c", "RULES.md"), "deep\n")]
    if fs_paths.os.open in fs_paths.os.supports_dir_fd and fs_paths.os.scandir in fs_paths.os.supports_fd:
        assert dir_fd_opens == 4  # a, b, c, RULES.md
    for fd in set(opened_fds):
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("disabled_attr", ["supports_dir_fd", "supports_fd"])
def test_walk_contained_texts_platform_fallback(tmp_path, monkeypatch, disabled_attr):
    outside = tmp_path / "outside"
    outside.mkdir()
    canary = outside / "canary.md"
    canary.write_text("CANARY\n", encoding="utf-8")

    root = tmp_path / "fleet"
    (root / "a").mkdir(parents=True)
    (root / "a-b").mkdir(parents=True)
    (root / ".git").mkdir(parents=True)
    (root / "a" / "RULES.md").write_text("a\n", encoding="utf-8")
    (root / "a-b" / "RULES.md").write_text("ab\n", encoding="utf-8")
    (root / "ignore.txt").write_text("nope\n", encoding="utf-8")
    (root / ".git" / "RULES.md").write_text("git\n", encoding="utf-8")
    (root / "link.md").symlink_to(canary)
    (root / "linked-dir").symlink_to(outside)

    monkeypatch.setattr(fs_paths.os, disabled_attr, set())

    resolve_calls = 0
    real_resolve = Path.resolve

    def counting_resolve(self, *args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counting_resolve)

    files = fs_runner.collect_roots([root], globs=("RULES.md",))
    assert [(f.root, f.path, f.text) for f in files] == [
        ("fleet", "a/RULES.md", "a\n"),
        ("fleet", "a-b/RULES.md", "ab\n"),
    ]
    assert resolve_calls == 1


def test_collect_roots_and_read_contained_text_minimize_open_and_resolve_calls(tmp_path, monkeypatch):
    root = tmp_path / "fleet"
    deep = root / "d1" / "d2" / "d3"
    deep.mkdir(parents=True)
    for i in range(20):
        (deep / f"file_{i:02d}.txt").write_text(f"text {i}\n", encoding="utf-8")
    target = deep / "RULES.md"
    target.write_text("rule\n", encoding="utf-8")

    open_calls = 0
    resolve_calls = 0
    real_open = os.open
    real_resolve = Path.resolve

    def counting_open(path, flags, *args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_open(path, flags, *args, **kwargs)

    def counting_resolve(self, *args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(self, *args, **kwargs)

    _patch_os_open(monkeypatch, counting_open)
    monkeypatch.setattr(Path, "resolve", counting_resolve)

    # Full-tree collect: 4 dir opens (root, d1, d2, d3) + 21 file opens = 25 (vs 21 * 5 = 105 before), 1 resolve.
    full_files = fs_runner.collect_roots([root])
    assert len(full_files) == 21
    assert resolve_calls == 1
    if fs_paths.os.open in fs_paths.os.supports_dir_fd and fs_paths.os.scandir in fs_paths.os.supports_fd:
        assert open_calls == 25

    # Glob-filtered collect: 4 dir opens + 1 matching file open = 5, 1 resolve.
    open_calls = 0
    resolve_calls = 0
    filtered = fs_runner.collect_roots([root], globs=("RULES.md",))
    assert [(f.root, f.path) for f in filtered] == [("fleet", "d1/d2/d3/RULES.md")]
    assert resolve_calls == 1
    if fs_paths.os.open in fs_paths.os.supports_dir_fd and fs_paths.os.scandir in fs_paths.os.supports_fd:
        assert open_calls == 5

    # Standalone read_contained_text resolves root once + candidate once (2 total, down from 3).
    resolve_calls = 0
    assert fs_paths.read_contained_text(root, target) == "rule\n"
    assert resolve_calls == 2


def test_forbid_fails_when_zero_files_match():
    index = _index(_file("fleet", "RULES.md", "No forbidden text here.\n"))
    result = fs_grade.grade_case(
        {
            "id": "x",
            "title": "x",
            "checks": [{"kind": "forbid", "path": "MISSING.md", "pattern": "forbidden"}],
        },
        index,
    )
    assert not result.ok
    assert result.checks[0].kind == "forbid"
    assert "no file matches" in result.checks[0].detail


def test_baseline_regression_exits_zero_without_check_and_one_with_check(tmp_path, capsys):
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("nothing useful\n", encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps({"version": 1, "min_cases": 1, "pass_rate": 1.0, "cases": {"bot-identity": True}}) + "\n",
        encoding="utf-8",
    )
    argv = [
        "--root",
        str(root),
        "--only",
        "bot-identity",
        "--baseline",
        str(baseline),
        "--min-cases",
        "1",
    ]
    assert fs_runner.main(argv) == 0
    assert "REGRESSION" in capsys.readouterr().err

    assert fs_runner.main([*argv, "--check"]) == 1
    assert "REGRESSION" in capsys.readouterr().err


def test_journal_cmd_skips_jsonl_on_success_and_falls_back_when_unset_or_failed(
    tmp_path, monkeypatch, capsys
):
    results_dir = tmp_path / "results"
    jsonl = results_dir / "fleet_scorecard.jsonl"
    monkeypatch.setattr(fs_runner, "RESULTS", results_dir)
    case_results = [fs_grade.CaseResult(id="a", title="a")]

    calls: list[list[str]] = []

    def fake_run(argv, check=False):
        calls.append(list(argv))
        if argv[0] == "fail-journal":
            raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(fs_runner.subprocess, "run", fake_run)

    # Succeeding --journal-cmd returns early without writing fleet_scorecard.jsonl.
    fs_runner.journal(fs_runner.parse_args(["--journal", "--journal-cmd", "wow-journal"]), case_results)
    assert len(calls) == 1 and calls[0][:2] == ["wow-journal", "Fleet Scorecard"]
    assert not jsonl.exists()

    # Failing --journal-cmd falls back to appending to fleet_scorecard.jsonl.
    fs_runner.journal(fs_runner.parse_args(["--journal", "--journal-cmd", "fail-journal"]), case_results)
    assert "journal command failed" in capsys.readouterr().err
    assert len(jsonl.read_text(encoding="utf-8").splitlines()) == 1

    # Unset --journal-cmd writes directly to fleet_scorecard.jsonl.
    fs_runner.journal(fs_runner.parse_args(["--journal"]), case_results)
    assert len(jsonl.read_text(encoding="utf-8").splitlines()) == 2


def _runner_cli_flags(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Inspect public CLI flags registered in fs_runner.parse_args."""
    captured: list[argparse.ArgumentParser] = []

    def _capture(
        self: argparse.ArgumentParser,
        args: list[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        captured.append(self)
        return argparse.Namespace()

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture)
    fs_runner.parse_args([])
    assert len(captured) == 1
    return {
        opt for action in captured[0]._actions for opt in action.option_strings if opt not in ("-h", "--help")
    }


def _missing_runner_cli_docs(readme_text: str, flags: set[str]) -> list[str]:
    static_doc = readme_text.split("## The behaviour arm", 1)[0]
    return sorted(
        flag for flag in flags if not re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", static_doc)
    )


def test_readme_documents_fs_runner_cli_flags(monkeypatch):
    flags = _runner_cli_flags(monkeypatch)
    assert {"--root", "--check", "--min-cases", "--only", "--journal-cmd", "--engine-timeout"} <= flags
    readme = (SUITE / "README.md").read_text(encoding="utf-8")
    missing = _missing_runner_cli_docs(readme, flags)
    assert not missing, f"undocumented fs_runner flags: {missing}"
    # Guard against false passes: removing a tracked flag must be detected.
    without_min_cases = re.sub(r"(?<![\w-])--min-cases(?![\w-])", "--removed", readme)
    assert "--min-cases" in _missing_runner_cli_docs(without_min_cases, flags)


def test_run_live_checkpoint_writes_resumes_and_preserves_order_and_verdicts(tmp_path):
    """Verify --checkpoint persists completed live cases, skips them on resume, and retries engine errors."""
    cases = _synthetic_live_cases(4)
    index = _index(_file("fleet", "RULES.md", "rule\n"))
    ckpt_path = tmp_path / "fleet.checkpoint.jsonl"
    seen_first: list[str] = []

    def handler_first(prompt: str, _req_num: int):
        seen_first.append(prompt)
        if prompt == "prompt-02":
            return 503, {"error": "overloaded"}, False, False
        return 200, _reply_body(prompt.replace("prompt-", "answer-")), False, False

    with _mock_keepalive_server(handler_first) as (_srv, url):
        args = fs_runner.parse_args(
            ["--engine-url", url, "--engine-model", "m", "--jobs", "2", "--checkpoint", str(ckpt_path)]
        )
        first_live = fs_runner.run_live(cases, index, args)

    assert len(seen_first) == 4
    assert first_live["case-02"][0].kind == "engine"
    assert first_live["case-02"][0].ok is False
    assert ckpt_path.exists()

    seen_resume: list[str] = []

    def handler_resume(prompt: str, _req_num: int):
        seen_resume.append(prompt)
        return 200, _reply_body(prompt.replace("prompt-", "answer-")), False, False

    with _mock_keepalive_server(handler_resume) as (_srv, resume_url):
        # Reuse the exact URL recorded in checkpoint metadata via a direct transport patch.
        resume_args = fs_runner.parse_args(
            ["--engine-url", url, "--engine-model", "m", "--jobs", "2", "--checkpoint", str(ckpt_path)]
        )
        with fs_engine.HttpConnectionPool() as pool:
            orig_complete = fs_engine.complete

            def redirected_complete(_u, model, messages, *, key=None, timeout=120, transport=None):
                return orig_complete(
                    resume_url, model, messages, key=key, timeout=timeout, transport=pool.post
                )

            mp = pytest.MonkeyPatch()
            mp.setattr(fs_engine, "complete", redirected_complete)
            try:
                resumed_live = fs_runner.run_live(cases, index, resume_args)
            finally:
                mp.undo()

    assert seen_resume == ["prompt-02"]
    assert list(resumed_live.keys()) == [c["id"] for c in cases]
    assert all(check.ok for checks in resumed_live.values() for check in checks)


def test_run_live_checkpoint_metadata_mismatch_and_truncated_tail(tmp_path):
    """Verify CheckpointError on metadata mismatch and crash-safe truncated-tail recovery."""
    import checkpoint as checkpoint_mod

    cases = _synthetic_live_cases(3)
    index = _index(_file("fleet", "RULES.md", "rule\n"))
    ckpt_path = tmp_path / "fleet.checkpoint.jsonl"
    calls: list[str] = []

    def handler(prompt: str, _req_num: int):
        calls.append(prompt)
        return 200, _reply_body(prompt.replace("prompt-", "answer-")), False, False

    with _mock_keepalive_server(handler) as (_srv, url):
        args = fs_runner.parse_args(
            ["--engine-url", url, "--engine-model", "model-a", "--jobs", "1", "--checkpoint", str(ckpt_path)]
        )
        fs_runner.run_live(cases, index, args)
        assert len(calls) == 3

        bad_args = fs_runner.parse_args(
            ["--engine-url", url, "--engine-model", "model-b", "--jobs", "1", "--checkpoint", str(ckpt_path)]
        )
        with pytest.raises(checkpoint_mod.CheckpointError, match="metadata mismatch"):
            fs_runner.run_live(cases, index, bad_args)

        # Drop the final item and append a truncated JSON tail to simulate a mid-write crash.
        lines = ckpt_path.read_text(encoding="utf-8").splitlines()
        ckpt_path.write_text("\n".join(lines[:-1]) + '\n{"type":"item","key":"case-02"', encoding="utf-8")

        calls.clear()
        resumed = fs_runner.run_live(cases, index, args)
        assert calls == ["prompt-02"]
        assert list(resumed.keys()) == [c["id"] for c in cases]
        assert all(check.ok for checks in resumed.values() for check in checks)


def _valid_static_case() -> dict:
    return {
        "id": "synthetic-case",
        "title": "Synthetic case",
        "prompt": "Synthetic prompt.",
        "source": {"note": "A synthetic incident.", "ref": "quadseven/assay#1"},
        "checks": [{"kind": "exists", "path": "RULES.md"}],
    }


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"id": "Bad_ID"}, "lowercase kebab-case"),
        ({"id": 123}, "lowercase kebab-case"),
        ({"checks": []}, "non-empty list"),
        ({"checks": [{"kind": "bogus"}]}, "unknown kind"),
        ({"checks": [{"kind": "any_of", "any_of": []}]}, "non-empty list"),
        ({"checks": [{"kind": "exists"}]}, "exists needs a path"),
        ({"checks": [{"kind": "order", "path": "RULES.md", "patterns": ["only-one"]}]}, "two or more"),
        ({"checks": [{"kind": "order", "path": "RULES.md", "patterns": ["ok", "("]}]}, "bad pattern"),
        ({"checks": [{"kind": "require", "path": "RULES.md", "pattern": ""}]}, "needs a pattern"),
        ({"checks": [{"kind": "require", "path": "RULES.md", "pattern": "["}]}, "bad pattern"),
        ({"source": "not-a-dict"}, "must be an object"),
        ({"source": {"note": "x", "ref": "not-a-ref"}}, "source.ref"),
        ({"source": {"ref": "quadseven/assay#1"}}, "needs a note"),
        ({"answer": {"require": ["("]}}, "bad pattern"),
        ({"answer": {"forbid": [""]}}, "non-empty regex"),
    ],
)
def test_fs_corpus_validate_helpers_reject_malformed_cases(patch, message):
    case = {**_valid_static_case(), **patch}
    with pytest.raises(fs_corpus.CorpusError, match=message):
        fs_corpus.validate(case)


def test_fs_corpus_shared_case_id_and_pattern_helpers():
    assert fs_corpus.validate_case_id("bot-identity") == "bot-identity"
    fs_corpus.compile_pattern("bot-identity", r"gh\s+auth")
    with pytest.raises(fs_corpus.CorpusError, match="non-empty regex"):
        fs_corpus.compile_pattern("bot-identity", None)


def test_fs_runner_main_helpers_cover_fingerprint_list_only_unfrozen_and_outputs(tmp_path, capsys):
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    case = _valid_static_case()
    (cases_dir / f"{case['id']}.json").write_text(json.dumps(case), encoding="utf-8")
    sidecar = tmp_path / "corpus.sha256"

    # --fingerprint prints the digest and exits 0.
    assert fs_runner.main(["--cases", str(cases_dir), "--fingerprint"]) == 0
    digest = capsys.readouterr().out.strip()
    assert digest == fs_corpus.fingerprint(cases_dir)

    # Mismatched sidecar fails with exit 2 unless --allow-unfrozen or --update-corpus.
    sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
    assert fs_runner.main(["--cases", str(cases_dir), "--min-cases", "1"]) == 2
    assert "corpus.sha256 does not match" in capsys.readouterr().err

    # --update-corpus without --root records the fingerprint and exits 0.
    assert fs_runner.main(["--cases", str(cases_dir), "--min-cases", "1", "--update-corpus"]) == 0
    assert sidecar.read_text(encoding="utf-8").strip() == digest
    assert "recorded corpus fingerprint" in capsys.readouterr().out

    # --list prints matching cases and exits 0; unknown --only exits 2.
    assert fs_runner.main(["--cases", str(cases_dir), "--list"]) == 0
    assert "synthetic-case: Synthetic case" in capsys.readouterr().out
    assert fs_runner.main(["--cases", str(cases_dir), "--only", "missing-id"]) == 2
    assert "unknown case ids" in capsys.readouterr().err

    # Missing --root without --update-corpus exits 2.
    assert fs_runner.main(["--cases", str(cases_dir), "--min-cases", "1"]) == 2
    assert "at least one --root is required" in capsys.readouterr().err

    # Full run with --out and --md writes both artifacts and exits 0.
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("rule\n", encoding="utf-8")
    out_json = tmp_path / "artifacts" / "out.json"
    out_md = tmp_path / "artifacts" / "out.md"
    code = fs_runner.main(
        [
            "--cases",
            str(cases_dir),
            "--root",
            str(root),
            "--no-baseline",
            "--min-cases",
            "1",
            "--check",
            "--out",
            str(out_json),
            "--md",
            str(out_md),
        ]
    )
    assert code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["pass_rate"] == 1.0
    assert payload["frozen"] is True
    assert payload["provenance"]["runner_params"]["frozen"] is True
    assert payload["cases"][0]["id"] == "synthetic-case"
    assert "1/1 cases pass" in out_md.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("sidecar_mode", "expected_err"),
    [
        ("missing", "cannot read corpus sidecar"),
        ("empty", "empty file"),
        ("whitespace", "empty file"),
        ("malformed", "expected 64-char lowercase hex digest"),
        ("unreadable", "cannot read corpus sidecar"),
        ("mismatched", "corpus.sha256 does not match"),
    ],
)
def test_fs_runner_fails_closed_on_bad_sidecar_and_records_unfrozen_opt_out(
    tmp_path, capsys, sidecar_mode, expected_err
):
    """Missing, empty, unreadable, malformed, or mismatched corpus.sha256 fails closed unless --allow-unfrozen."""
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    case = _valid_static_case()
    (cases_dir / f"{case['id']}.json").write_text(json.dumps(case), encoding="utf-8")
    sidecar = tmp_path / "corpus.sha256"

    if sidecar_mode == "empty":
        sidecar.write_text("", encoding="utf-8")
    elif sidecar_mode == "whitespace":
        sidecar.write_text("   \n\t\n", encoding="utf-8")
    elif sidecar_mode == "malformed":
        sidecar.write_text("not-a-valid-sha256\n", encoding="utf-8")
    elif sidecar_mode == "unreadable":
        sidecar.mkdir()
    elif sidecar_mode == "mismatched":
        sidecar.write_text("0" * 64 + "\n", encoding="utf-8")

    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("rule\n", encoding="utf-8")
    out_json = tmp_path / "out.json"
    base_argv = [
        "--cases",
        str(cases_dir),
        "--root",
        str(root),
        "--no-baseline",
        "--min-cases",
        "1",
        "--out",
        str(out_json),
    ]

    assert fs_runner.main(base_argv) == 2
    err = capsys.readouterr().err
    assert expected_err in err
    assert "corpus.sha256" in err
    assert "--allow-unfrozen" in err
    assert not out_json.exists()

    assert fs_runner.main([*base_argv, "--allow-unfrozen"]) == 0
    capsys.readouterr()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["frozen"] is False
    assert payload["provenance"]["runner_params"]["frozen"] is False
    assert payload["provenance"]["corpus_sha256"] == fs_corpus.fingerprint(cases_dir)
