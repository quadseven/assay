"""Pure unit tests for the extracted agentic_coding suite modules and decomposed helpers."""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

_SUITE_DIR = str(Path(__file__).resolve().parent.parent / "suites" / "agentic_coding")
if _SUITE_DIR not in sys.path:
    sys.path.insert(0, _SUITE_DIR)

import ac_corpus  # noqa: E402
import ac_grading  # noqa: E402
import ac_proxy  # noqa: E402
import ac_reaper  # noqa: E402
import ac_sandbox  # noqa: E402
import ac_sweep  # noqa: E402
import grade as ac_grade  # noqa: E402
import runner  # noqa: E402


class TestRunnerReexports(unittest.TestCase):
    """runner.py re-exports every extracted subsystem symbol and stays thin."""

    def test_public_symbols_resolve_to_owning_modules(self):
        self.assertIs(runner.ModelProxy, ac_proxy.ModelProxy)
        self.assertIs(runner.ProxyBusy, ac_proxy.ProxyBusy)
        self.assertIs(runner.check_request, ac_proxy.check_request)
        self.assertIs(runner.check_model, ac_proxy.check_model)
        self.assertIs(runner.containment, ac_sandbox.containment)
        self.assertIs(runner.contain, ac_sandbox.contain)
        self.assertIs(runner.darwin_profile, ac_sandbox.darwin_profile)
        self.assertIs(runner.bwrap_argv, ac_sandbox.bwrap_argv)
        self.assertIs(runner.toolchain_files, ac_sandbox.toolchain_files)
        self.assertIs(runner.corpus_fingerprint, ac_corpus.corpus_fingerprint)
        self.assertIs(runner.load_tasks, ac_corpus.load_tasks)
        self.assertIs(runner.snapshot, ac_corpus.snapshot)
        self.assertIs(runner.harvest, ac_corpus.harvest)
        self.assertIs(runner.reap_orphans, ac_reaper.reap_orphans)
        self.assertIs(runner.enumerate_test_nodes, ac_grading.enumerate_test_nodes)
        self.assertIs(runner.run_pytest, ac_grading.run_pytest)
        self.assertIs(runner.attempt, ac_grading.attempt)
        self.assertIs(runner._SweepCoordinator, ac_sweep._SweepCoordinator)

    def test_runner_patch_syncs_and_restores_owning_module(self):
        orig = ac_sandbox.contain
        sentinel = lambda box, argv, **kw: argv  # noqa: E731
        with mock.patch.object(runner, "contain", sentinel):
            self.assertIs(runner.contain, sentinel)
            self.assertIs(ac_sandbox.contain, sentinel)
        self.assertIs(runner.contain, orig)
        self.assertIs(ac_sandbox.contain, orig)


class TestAcProxyHelpers(unittest.TestCase):
    def test_validate_request_line_accepts_allowed_and_rejects_disallowed(self):
        self.assertEqual(
            ac_proxy._validate_request_line(b"POST /v1/messages?beta=true HTTP/1.1"),
            ("POST", "/v1/messages"),
        )
        self.assertEqual(
            ac_proxy._validate_request_line(b"HEAD /api/hello HTTP/1.0"),
            ("HEAD", "/api/hello"),
        )
        bad_proto = ac_proxy._validate_request_line(b"POST /v1/messages HTTP/2.0")
        self.assertIsInstance(bad_proto, str)
        self.assertIn("not an HTTP/1 request line", bad_proto)

        bad_path = ac_proxy._validate_request_line(b"DELETE /api/delete HTTP/1.1")
        self.assertIsInstance(bad_path, str)
        self.assertIn("not an inference request", bad_path)

    def test_parse_header_line_handles_hop_by_hop_forbidden_and_content_length(self):
        self.assertEqual(
            ac_proxy._parse_header_line(b"Connection: keep-alive", method="POST", seen_content_length=False),
            (None, None),
        )
        self.assertEqual(
            ac_proxy._parse_header_line(b"Host: \tlocalhost ", method="POST", seen_content_length=False),
            ((b"Host", b"localhost"), None),
        )
        self.assertEqual(
            ac_proxy._parse_header_line(b"Content-Length: 42", method="POST", seen_content_length=False),
            ((b"Content-Length", b"42"), 42),
        )
        dup = ac_proxy._parse_header_line(b"Content-Length: 42", method="POST", seen_content_length=True)
        self.assertEqual(dup, "duplicate Content-Length header")

        head_nonzero = ac_proxy._parse_header_line(
            b"Content-Length: 1", method="HEAD", seen_content_length=False
        )
        self.assertIsInstance(head_nonzero, str)
        self.assertIn("not allowed on HEAD", head_nonzero)

        te = ac_proxy._parse_header_line(
            b"Transfer-Encoding: chunked", method="POST", seen_content_length=False
        )
        self.assertIsInstance(te, str)
        self.assertIn("transfer-encoding", te)

    def test_replace_content_length_updates_or_appends(self):
        updated = ac_proxy._replace_content_length(b"Host: x\r\ncontent-length: 10\r\nConnection: close", 25)
        self.assertEqual(updated, b"Host: x\r\ncontent-length: 25\r\nConnection: close")

        appended = ac_proxy._replace_content_length(b"Host: x\r\nConnection: close", 7)
        self.assertEqual(appended, b"Host: x\r\nConnection: close\r\nContent-Length: 7")


class TestAcReaper(unittest.TestCase):
    def test_reap_orphans_is_noop_off_darwin(self):
        with mock.patch.object(ac_reaper.sys, "platform", "linux"):
            self.assertEqual(ac_reaper.reap_orphans(Path("/tmp/box")), 0)

    def test_reap_orphans_kills_only_pids_confined_to_box_on_darwin(self):
        killed: list[tuple[int, int]] = []
        my_pid = os.getpid()

        def fake_allows(pid: int, directory: str) -> bool:
            # pid 101: can write box, not parent -> orphan in this box
            # pid 102: can write both -> unsandboxed host process
            # pid 103: can write neither -> other box
            if pid == 101:
                return directory.endswith("/box")
            if pid == 102:
                return True
            return False

        def fake_kill(pid: int, sig: int) -> None:
            killed.append((pid, sig))

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(ac_reaper.sys, "platform", "darwin"),
            mock.patch.object(ac_reaper, "_darwin_pids", return_value=[my_pid, 101, 102, 103]),
            mock.patch.object(ac_reaper, "_sandbox_allows", side_effect=fake_allows),
            mock.patch.object(ac_reaper.os, "kill", side_effect=fake_kill),
        ):
            box = Path(tmp) / "box"
            box.mkdir()
            count = ac_reaper.reap_orphans(box)

        self.assertEqual(count, 1)
        self.assertEqual(killed, [(101, signal.SIGKILL)])


class TestAcGradingJunitHelpers(unittest.TestCase):
    def test_read_junit_bytes_rejects_missing_empty_dtd_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(ac_grading._read_junit_bytes(root / "missing.xml"))

            empty = root / "empty.xml"
            empty.write_bytes(b"")
            self.assertIsNone(ac_grading._read_junit_bytes(empty))

            dtd = root / "dtd.xml"
            dtd.write_bytes(b"<!DOCTYPE foo><testsuite/>")
            self.assertIsNone(ac_grading._read_junit_bytes(dtd))

            real = root / "real.xml"
            real.write_bytes(b"<testsuite><testcase name='test_ok'/></testsuite>")
            link = root / "link.xml"
            link.symlink_to(real)
            self.assertIsNone(ac_grading._read_junit_bytes(link))
            self.assertEqual(
                ac_grading._read_junit_bytes(real), b"<testsuite><testcase name='test_ok'/></testsuite>"
            )

    def test_tally_junit_testcases_validates_names_and_returncode(self):
        passed_root = ET.fromstring(
            b"<testsuite><testcase name='test_a[1]'/><testcase name='test_a[2]'/></testsuite>"
        )
        self.assertEqual(
            ac_grading._tally_junit_testcases(passed_root.findall(".//testcase"), "test_a", 0),
            (2, 2, 0, 0),
        )
        self.assertIsNone(ac_grading._tally_junit_testcases(passed_root.findall(".//testcase"), "test_a", 1))
        self.assertIsNone(ac_grading._tally_junit_testcases(passed_root.findall(".//testcase"), "test_b", 0))

        mixed_root = ET.fromstring(
            b"<testsuite><testcase name='test_a'><failure/></testcase><testcase name='test_a'><skipped/></testcase></testsuite>"
        )
        self.assertEqual(
            ac_grading._tally_junit_testcases(mixed_root.findall(".//testcase"), "test_a", 1),
            (2, 0, 1, 1),
        )


class TestGradeDetailHelpers(unittest.TestCase):
    def test_format_void_detail_combines_all_reasons(self):
        detail = ac_grade._format_void_detail(
            refused=["DELETE /api/delete"],
            tampered=["x: symlink"],
            harness=["1 handler alive"],
            upstream=["connection refused"],
        )
        self.assertTrue(detail.startswith("attempt void: "))
        self.assertIn("1 request(s) refused at the proxy, first: DELETE /api/delete", detail)
        self.assertIn("tree holds entries that are not files: ['x: symlink']", detail)
        self.assertIn("harness: 1 handler alive", detail)
        self.assertIn("1 upstream error(s), first: connection refused", detail)

    def test_format_unsolved_and_regression_detail(self):
        self.assertIn(
            "no summary",
            ac_grade._format_unsolved_detail(ac_grade.PytestRun(passed=0, failed=0, parsed=False)),
        )
        self.assertEqual(
            ac_grade._format_unsolved_detail(ac_grade.PytestRun(passed=1, failed=0, parsed=True, skipped=2)),
            "hidden test did not run in full (1 passed, 2 skipped)",
        )
        self.assertEqual(
            ac_grade._format_unsolved_detail(ac_grade.PytestRun(passed=1, failed=2, parsed=True)),
            "hidden test still failing (2 failed, 1 passed)",
        )
        self.assertEqual(
            ac_grade._format_regression_detail(ac_grade.PytestRun(passed=2, failed=1, parsed=True), None),
            "broke existing tests (1 failed)",
        )
        self.assertEqual(
            ac_grade._format_regression_detail(
                ac_grade.PytestRun(passed=2, failed=0, parsed=True),
                ac_grade.PytestRun(passed=4, failed=0, parsed=True),
            ),
            "existing tests no longer pass: 2 of 4 passed, the rest skipped or not run",
        )


if __name__ == "__main__":
    unittest.main()
