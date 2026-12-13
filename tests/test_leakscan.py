"""The leak scanner must not report a tree clean that it did not read.

A file it skips is a file it vouches for. Corpus rows are copied verbatim from
third parties, so a tracked file can hold bytes that are not UTF-8, and a
scanner that drops such a file prints CLEAN over whatever else the file holds.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import leakscan

# The scanner reads this file too, so the private-address sample comes from
# the scanner's own synthetic control instead of being written out here.
CONTROL = {name: control for name, _, control in leakscan.PATTERNS}["rfc1918-ip"]


class ScanTreeReadsEveryFile(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.root = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def test_a_file_that_is_not_utf8_is_still_scanned(self):
        # One Latin-1 byte (cafe with an acute e) used to make the whole file
        # unreadable to the scanner, so the address below it went unreported.
        (self.root / "rows.csv").write_bytes(b"caf\xe9\n" + f"host {CONTROL}\n".encode())

        findings = leakscan.scan_tree(self.root, leakscan.PATTERNS)

        self.assertIn(("rfc1918-ip", "rows.csv", 2), [f[:3] for f in findings])

    def test_a_file_that_cannot_be_read_is_a_finding(self):
        (self.root / "notes.txt").write_text("nothing here\n", encoding="utf-8")

        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
            findings = leakscan.scan_tree(self.root, leakscan.PATTERNS)

        self.assertEqual([("unreadable-file", "notes.txt", 0, "PermissionError")], findings)

    def test_a_utf8_file_reports_the_line_as_before(self):
        (self.root / "notes.md").write_text(f"ok\nsee {CONTROL} here\n", encoding="utf-8")

        findings = leakscan.scan_tree(self.root, leakscan.PATTERNS)

        self.assertEqual([("rfc1918-ip", "notes.md", 2, f"see {CONTROL} here")], findings)

    def test_a_listed_binary_extension_is_still_skipped(self):
        (self.root / "data.parquet").write_bytes(b"\x00\xff" + CONTROL.encode())

        self.assertEqual([], leakscan.scan_tree(self.root, leakscan.PATTERNS))


class OnlyNamesRealClasses(unittest.TestCase):
    """`--only` that matches no class leaves zero patterns, and zero patterns
    report CLEAN over anything. A typo there must stop the run instead."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.root = Path(self._dir.name)
        (self.root / "notes.md").write_text(f"see {CONTROL} here\n", encoding="utf-8")

    def tearDown(self):
        self._dir.cleanup()

    def _main(self, *argv):
        out = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["leakscan.py", *argv]),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            try:
                code = leakscan.main()
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue()

    def test_scan_tree_refuses_a_class_no_pattern_has(self):
        with self.assertRaisesRegex(ValueError, "rfc1918-iq"):
            leakscan.scan_tree(self.root, leakscan.PATTERNS, {"rfc1918-ip", "rfc1918-iq"})

    def test_an_unknown_only_class_is_a_usage_error_not_clean(self):
        code, out = self._main("--only", "rfc1918-iq", str(self.root))

        self.assertNotEqual(0, code)
        self.assertNotIn("CLEAN", out)

    def test_a_space_after_the_comma_is_not_silently_dropped(self):
        code, out = self._main("--only", "email, rfc1918-ip", str(self.root))

        self.assertNotEqual(0, code)
        self.assertNotIn("CLEAN", out)

    def test_known_only_classes_scan_as_before(self):
        code, out = self._main("--only", "email,rfc1918-ip", str(self.root))

        self.assertEqual(1, code)
        self.assertIn("rfc1918-ip", out)


class LoadTermsFailsClosed(unittest.TestCase):
    """Explicit --terms or LEAKSCAN_TERMS paths must fail closed when missing
    or not a file, while the implicit default stays optional for CI."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.root = Path(self._dir.name)
        (self.root / "clean.txt").write_text("example.com 192.0.2.1\n", encoding="utf-8")

    def tearDown(self):
        self._dir.cleanup()

    def _main(self, *argv, env_override: dict[str, str] | None = None):
        out = io.StringIO()
        err = io.StringIO()
        env = {k: v for k, v in os.environ.items() if k != "LEAKSCAN_TERMS"}
        if env_override:
            env.update(env_override)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(sys, "argv", ["leakscan.py", *argv]),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            try:
                code = leakscan.main()
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def test_missing_explicit_terms_arg_raises_file_not_found(self):
        missing = self.root / "missing.txt"
        with self.assertRaises(FileNotFoundError):
            leakscan.load_terms(missing)

    def test_directory_explicit_terms_arg_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            leakscan.load_terms(self.root)

    def test_missing_env_terms_raises_file_not_found(self):
        missing = self.root / "missing-env.txt"
        with mock.patch.dict(os.environ, {"LEAKSCAN_TERMS": str(missing)}, clear=False):
            with self.assertRaises(FileNotFoundError):
                leakscan.load_terms(None)

    def test_missing_implicit_default_terms_returns_empty_list(self):
        missing_default = self.root / "leakscan.local.txt"
        env = {k: v for k, v in os.environ.items() if k != "LEAKSCAN_TERMS"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(leakscan, "TERMS_DEFAULT", missing_default),
        ):
            self.assertEqual([], leakscan.load_terms(None))

    def test_cli_missing_terms_flag_exits_nonzero_without_clean(self):
        missing = self.root / "missing.txt"
        code, out, err = self._main("--terms", str(missing), str(self.root))

        self.assertNotEqual(0, code)
        self.assertNotIn("CLEAN", out)
        self.assertIn("terms file not found", err)

    def test_cli_missing_env_terms_exits_nonzero_without_clean(self):
        missing = self.root / "missing-env.txt"
        code, out, err = self._main(str(self.root), env_override={"LEAKSCAN_TERMS": str(missing)})

        self.assertNotEqual(0, code)
        self.assertNotIn("CLEAN", out)
        self.assertIn("terms file not found", err)


class ScopedSelfExemption(unittest.TestCase):
    """Self-exemption applies only to built-in patterns inside PATTERNS in
    tools/leakscan.py, resolved by real path rather than relative string."""

    def test_scanning_tools_dir_and_self_directly_reports_no_false_positives(self):
        self.assertEqual([], leakscan.scan_tree(leakscan.SELF_PATH.parent, leakscan.PATTERNS))
        self.assertEqual([], leakscan.scan_tree(leakscan.SELF_PATH, leakscan.PATTERNS))

    def test_builtin_suppression_is_limited_to_patterns_span(self):
        start, end = leakscan._PATTERNS_SPAN
        self.assertTrue(leakscan._is_own_control_table("rfc1918-ip", leakscan.SELF_PATH, start))
        self.assertTrue(leakscan._is_own_control_table("rfc1918-ip", leakscan.SELF_PATH, end))
        self.assertFalse(leakscan._is_own_control_table("rfc1918-ip", leakscan.SELF_PATH, start - 1))
        self.assertFalse(leakscan._is_own_control_table("rfc1918-ip", leakscan.SELF_PATH, end + 1))

        original_bytes = leakscan.SELF_PATH.read_bytes()
        appended = original_bytes + f"\n# leaked {CONTROL}\n".encode()
        expected_line = len(appended.decode("utf-8").splitlines())
        with mock.patch.object(Path, "read_bytes", return_value=appended):
            findings = leakscan.scan_tree(leakscan.SELF_PATH, leakscan.PATTERNS)

        self.assertIn(("rfc1918-ip", leakscan.SELF_PATH.name, expected_line), [f[:3] for f in findings])

    def test_local_term_inside_patterns_span_is_not_exempt(self):
        start, _ = leakscan._PATTERNS_SPAN
        self.assertFalse(leakscan._is_own_control_table(f"local-term[{CONTROL}]", leakscan.SELF_PATH, start))

        local_patterns = [(f"local-term[{CONTROL}]", r"(?i)" + re.escape(CONTROL), CONTROL)]
        findings = leakscan.scan_tree(leakscan.SELF_PATH, local_patterns)

        self.assertEqual(1, len(findings))
        self.assertEqual(f"local-term[{CONTROL}]", findings[0][0])
        self.assertGreaterEqual(findings[0][2], start)


class SingleFileAndUntrackedDiscovery(unittest.TestCase):
    """Single-file targets and untracked non-ignored files in git repos must
    be scanned, while gitignored files remain excluded."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.root = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def test_single_file_scan_reports_findings_with_filename(self):
        target = self.root / "single.txt"
        target.write_text(f"ok\nsee {CONTROL}\n", encoding="utf-8")

        findings = leakscan.scan_tree(target, leakscan.PATTERNS)

        self.assertEqual([("rfc1918-ip", "single.txt", 2, f"see {CONTROL}")], findings)

    def test_cli_single_file_scan_detects_leak(self):
        target = self.root / "single.txt"
        target.write_text(f"see {CONTROL}\n", encoding="utf-8")
        out = io.StringIO()
        env = {k: v for k, v in os.environ.items() if k != "LEAKSCAN_TERMS"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(leakscan, "TERMS_DEFAULT", self.root / "absent.txt"),
            mock.patch.object(sys, "argv", ["leakscan.py", str(target)]),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            code = leakscan.main()

        self.assertEqual(1, code)
        self.assertIn("single.txt:1:", out.getvalue())

    def test_git_repo_scans_untracked_files_and_excludes_gitignored_files(self):
        subprocess.run(["git", "-C", str(self.root), "init", "-q"], check=True)
        (self.root / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
        (self.root / "tracked.txt").write_text("example.com 192.0.2.1\n", encoding="utf-8")
        (self.root / "untracked.txt").write_text(f"leak {CONTROL}\n", encoding="utf-8")
        (self.root / "ignored.txt").write_text(f"secret {CONTROL}\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.root), "add", ".gitignore", "tracked.txt"], check=True)

        findings = leakscan.scan_tree(self.root, leakscan.PATTERNS)
        found_files = {f[1] for f in findings}

        self.assertIn("untracked.txt", found_files)
        self.assertNotIn("ignored.txt", found_files)


if __name__ == "__main__":
    unittest.main()
