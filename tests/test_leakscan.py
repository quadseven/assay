"""The leak scanner must not report a tree clean that it did not read.

A file it skips is a file it vouches for. Corpus rows are copied verbatim from
third parties, so a tracked file can hold bytes that are not UTF-8, and a
scanner that drops such a file prints CLEAN over whatever else the file holds.
"""

from __future__ import annotations

import io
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


if __name__ == "__main__":
    unittest.main()
