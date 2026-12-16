"""The leak scanner must not report a tree clean that it did not read.

A file it skips is a file it vouches for. Corpus rows are copied verbatim from
third parties, so a tracked file can hold bytes that are not UTF-8, and a
scanner that drops such a file prints CLEAN over whatever else the file holds.
"""

from __future__ import annotations

import errno
import io
import os
import re
import stat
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

        with mock.patch.object(leakscan, "_read_contained_bytes", side_effect=PermissionError("denied")):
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
        with mock.patch.object(leakscan, "_read_contained_bytes", return_value=appended):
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


CONTROLS = {name: control for name, _, control in leakscan.PATTERNS}


def _reference_scan_tree(root: Path, patterns, only: set[str] | None = None):
    """Reference per-line rx.search implementation for parity testing."""
    compiled = [(n, re.compile(p)) for n, p, _ in patterns if only is None or n in only]
    single_file = root.is_file()
    findings = []
    for path in leakscan._candidate_files(root):
        if not path.is_file() or any(part in leakscan.SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in leakscan.BINARY_EXT:
            continue
        rel = path.name if single_file else str(path.relative_to(root))
        text = path.read_bytes().decode("utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, rx in compiled:
                if rx.search(line) and not leakscan._is_own_control_table(name, path, lineno):
                    findings.append((name, rel, lineno, line.strip()[:160]))
    return findings


class PatternAnchorsAndParity(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.root = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def test_pattern_anchors_cover_every_builtin_pattern_exactly(self):
        builtin_keys = {(name, regex) for name, regex, _ in leakscan.PATTERNS}
        self.assertEqual(builtin_keys, set(leakscan.PATTERN_ANCHORS.keys()))
        for key, spec in leakscan.PATTERN_ANCHORS.items():
            self.assertIn(spec.mode, {"prefix", "email", "filter"}, msg=f"unexpected mode for {key[0]}")
            self.assertTrue(spec.anchors, msg=f"empty anchors for {key[0]}")
            if spec.case_insensitive:
                for anchor in spec.anchors:
                    self.assertEqual(
                        anchor.lower(), anchor, msg=f"non-lowercase anchor {anchor!r} for {key[0]}"
                    )

    def test_exact_parity_against_per_line_regex_across_all_builtins_and_local_terms(self):
        lines = ["clean example.com 192.0.2.1"]
        for name, _, control in leakscan.PATTERNS:
            lines.append(f"sample {name}: {control}")
        # Mixed-case hits for case-insensitive built-ins and tailnet filter mode
        lines.append(f"upper url: {CONTROLS['private-hostname-url'].upper()}")
        lines.append(f"upper tailnet: {CONTROLS['tailnet-domain'].upper()}")
        # Multiple distinct patterns on the same line (checks (lineno, pattern_index) ordering)
        lines.append(f"{CONTROLS['email']} {CONTROLS['rfc1918-ip']} {CONTROLS['bare-issue-ref']}")
        # Local term hits (ASCII and non-ASCII)
        lines.append("contains SYNTHETIC-ASCII-NEEDLE twice: synthetic-ascii-needle")
        lines.append("contains caf\u00c9 non-ascii term")
        (self.root / "mixed.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.root / "empty.txt").write_text("", encoding="utf-8")

        local_patterns = [
            (
                "local-term[synthetic-ascii-needle]",
                r"(?i)" + re.escape("synthetic-ascii-needle"),
                "synthetic-ascii-needle",
            ),
            ("local-term[caf\u00e9]", r"(?i)" + re.escape("caf\u00e9"), "caf\u00e9"),
        ]
        patterns = leakscan.PATTERNS + local_patterns

        expected = _reference_scan_tree(self.root, patterns)
        actual = leakscan.scan_tree(self.root, patterns)
        self.assertEqual(expected, actual)
        self.assertGreaterEqual(len(actual), len(leakscan.PATTERNS) + 2)

    def _control(self, rule_id: str) -> str:
        return next(control for name, _, control in leakscan.PATTERNS if name == rule_id)

    def test_multi_hit_lines_and_false_positive_anchors_before_real_matches(self):
        email = CONTROLS["email"]
        issue_ref = CONTROLS["bare-issue-ref"]
        fixture_line = self._control("secret-literal")
        content = "\n".join(
            [
                f"{CONTROL} and {CONTROL}",
                f"@leading-at foo@bar {email} and {email}",
                f"#heading #1 {issue_ref} and {issue_ref}",
                f"token = short {fixture_line}",
            ]
        )
        (self.root / "multi.txt").write_text(content + "\n", encoding="utf-8")

        expected = _reference_scan_tree(self.root, leakscan.PATTERNS)
        actual = leakscan.scan_tree(self.root, leakscan.PATTERNS)
        self.assertEqual(expected, actual)
        self.assertEqual(4, len(actual))

    def test_cross_newline_whitespace_does_not_produce_false_positives(self):
        split_fixture = self._control("secret-literal").replace(" = ", "\n= ")
        split_kubectl = CONTROLS["cluster-topology"].replace(" ", "\n", 1)
        content = f"{split_kubectl}\n{split_fixture}\n{CONTROLS['cluster-topology']}\n"
        (self.root / "newlines.txt").write_text(content, encoding="utf-8")

        expected = _reference_scan_tree(self.root, leakscan.PATTERNS)
        actual = leakscan.scan_tree(self.root, leakscan.PATTERNS)
        self.assertEqual(expected, actual)
        self.assertEqual([("cluster-topology", "newlines.txt", 5)], [f[:3] for f in actual])

    def test_length_changing_unicode_case_folding_preserves_line_numbers(self):
        # U+0130 ('İ') expands from 1 char to 2 chars under str.lower().
        url = CONTROLS["private-hostname-url"].upper()
        content = "\n".join(
            [
                "\u0130\u0130\u0130 header",
                f"url: {url}",
                f"ip: {CONTROL}",
                "term: SYNTHETIC-UNICODE-NEEDLE",
            ]
        )
        (self.root / "unicode.txt").write_text(content + "\n", encoding="utf-8")

        patterns = leakscan.PATTERNS + [
            (
                "local-term[synthetic-unicode-needle]",
                r"(?i)" + re.escape("synthetic-unicode-needle"),
                "synthetic-unicode-needle",
            ),
        ]
        expected = _reference_scan_tree(self.root, patterns)
        actual = leakscan.scan_tree(self.root, patterns)
        self.assertEqual(expected, actual)
        self.assertEqual(
            [
                ("private-hostname-url", "unicode.txt", 2),
                ("rfc1918-ip", "unicode.txt", 3),
                ("local-term[synthetic-unicode-needle]", "unicode.txt", 4),
            ],
            [f[:3] for f in actual],
        )

    def test_local_term_hits_on_leakscan_itself_including_anchor_table(self):
        term = "PATTERN_ANCHORS"
        local_patterns = [(f"local-term[{term}]", r"(?i)" + re.escape(term), term)]
        expected = _reference_scan_tree(leakscan.SELF_PATH, local_patterns)
        actual = leakscan.scan_tree(leakscan.SELF_PATH, local_patterns)
        self.assertEqual(expected, actual)
        self.assertTrue(actual)

    def test_custom_unanchored_pattern_uses_per_line_fallback(self):
        (self.root / "custom.txt").write_text("ok\ncustom-needle-42\n", encoding="utf-8")
        custom_patterns = [("custom-rule", r"custom-needle-\d+", "custom-needle-42")]
        findings = leakscan.scan_tree(self.root, custom_patterns)
        self.assertEqual([("custom-rule", "custom.txt", 2, "custom-needle-42")], findings)

    def test_duplicate_hits_on_same_line_emit_single_finding(self):
        email = CONTROLS["email"]
        term = "synthetic-dup-needle"
        local_patterns = [(f"local-term[{term}]", r"(?i)" + re.escape(term), term)]
        (self.root / "dup_local.txt").write_text(f"{term.upper()} and {term}\n", encoding="utf-8")
        (self.root / "dup_anchored.txt").write_text(
            f"{email} and {email}\n@not-an-email {email}\n",
            encoding="utf-8",
        )

        local_expected = _reference_scan_tree(self.root / "dup_local.txt", local_patterns)
        local_actual = leakscan.scan_tree(self.root / "dup_local.txt", local_patterns)
        self.assertEqual(local_expected, local_actual)
        self.assertEqual(1, len(local_actual))

        anchored_expected = _reference_scan_tree(self.root / "dup_anchored.txt", leakscan.PATTERNS)
        anchored_actual = leakscan.scan_tree(self.root / "dup_anchored.txt", leakscan.PATTERNS)
        self.assertEqual(anchored_expected, anchored_actual)
        self.assertEqual(
            [("email", "dup_anchored.txt", 1), ("email", "dup_anchored.txt", 2)],
            [f[:3] for f in anchored_actual],
        )

    def test_tailnet_filter_mode_parity_across_anchors_case_and_multi_hits(self):
        ts_hit = CONTROLS["tailnet-domain"]
        ts_anchor, tailnet_anchor = next(
            spec.anchors for (name, _), spec in leakscan.PATTERN_ANCHORS.items() if name == "tailnet-domain"
        )
        content = "\n".join(
            [
                "clean example.com 192.0.2.1",
                f"bare {ts_anchor} and {tailnet_anchor} and {ts_anchor}",
                f"upper: {ts_hit.upper()}",
                f"bare {ts_anchor} before {ts_hit} and {ts_hit}",
                f"subdomain: demo{tailnet_anchor}example",
                f"bare {tailnet_anchor} then DEMO{tailnet_anchor.upper()}EXAMPLE",
                f"bare {ts_anchor} then node{tailnet_anchor}org",
            ]
        )
        (self.root / "tailnet.txt").write_text(content + "\n", encoding="utf-8")

        expected = _reference_scan_tree(self.root, leakscan.PATTERNS)
        actual = leakscan.scan_tree(self.root, leakscan.PATTERNS)
        self.assertEqual(expected, actual)
        self.assertEqual(
            [
                ("tailnet-domain", "tailnet.txt", 3),
                ("tailnet-domain", "tailnet.txt", 4),
                ("tailnet-domain", "tailnet.txt", 5),
                ("tailnet-domain", "tailnet.txt", 6),
                ("tailnet-domain", "tailnet.txt", 7),
            ],
            [f[:3] for f in actual],
        )

    def test_filter_mode_confirms_only_anchor_hit_lines_without_full_file_rescan(self):
        ts_hit = CONTROLS["tailnet-domain"]
        lines = (
            ["clean example.com 192.0.2.1"] * 50 + [f"hit {ts_hit}"] + ["clean example.com 192.0.2.1"] * 50
        )
        (self.root / "multiline.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        with mock.patch.object(
            leakscan,
            "_scan_lines_with_regex",
            side_effect=AssertionError("filter mode must not rescan the full file"),
        ):
            findings = leakscan.scan_tree(self.root, leakscan.PATTERNS)

        self.assertEqual([("tailnet-domain", "multiline.txt", 51)], [f[:3] for f in findings])

    def test_filter_mode_checks_repeated_false_positive_anchors_once_per_line(self):
        ts_anchor, tailnet_anchor = next(
            spec.anchors for (name, _), spec in leakscan.PATTERN_ANCHORS.items() if name == "tailnet-domain"
        )
        (self.root / "repeated.txt").write_text(
            f"{ts_anchor} {ts_anchor} {ts_anchor} {tailnet_anchor} {tailnet_anchor}\n",
            encoding="utf-8",
        )

        with mock.patch.object(
            leakscan,
            "_confirm_anchored_hit",
            wraps=leakscan._confirm_anchored_hit,
        ) as confirm_spy:
            findings = leakscan.scan_tree(self.root, leakscan.PATTERNS, {"tailnet-domain"})

        self.assertEqual([], findings)
        self.assertEqual(1, confirm_spy.call_count)


class SymlinkRejectionAndContainment(unittest.TestCase):
    """Symlinks must never be followed or read; scan_tree fails closed instead."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.base = Path(self._dir.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.canary_value = "inert_canary_value_123456"
        self.canary_line = "api_" + f"key = '{self.canary_value}'\n"
        self.outside = self.base / "outside_canary.txt"
        self.outside.write_text(self.canary_line, encoding="utf-8")

    def tearDown(self):
        self._dir.cleanup()

    def _run_cli(self, *argv: str) -> tuple[int | str | None, str]:
        out = io.StringIO()
        env = {k: v for k, v in os.environ.items() if k != "LEAKSCAN_TERMS"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(leakscan, "TERMS_DEFAULT", self.base / "absent.txt"),
            mock.patch.object(sys, "argv", ["leakscan.py", *argv]),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            try:
                code = leakscan.main()
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue()

    def test_tracked_symlink_outside_root_is_rejected_without_reading_target(self):
        subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=True)
        link = self.repo / "canary-link.txt"
        link.symlink_to("../outside_canary.txt")
        subprocess.run(["git", "-C", str(self.repo), "add", "canary-link.txt"], check=True)

        findings = leakscan.scan_tree(self.repo, leakscan.PATTERNS)
        self.assertEqual(
            [(leakscan.SYMLINK_NOT_SCANNED, "canary-link.txt", 0, "symlink not followed")], findings
        )

        code, out = self._run_cli(str(self.repo))
        self.assertEqual(1, code)
        self.assertIn(leakscan.SYMLINK_NOT_SCANNED, out)
        self.assertNotIn(self.canary_value, out)
        self.assertNotIn("CLEAN", out)

    def test_untracked_symlink_outside_root_is_rejected_without_reading_target(self):
        subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=True)
        (self.repo / "untracked-link.txt").symlink_to(self.outside)

        findings = leakscan.scan_tree(self.repo, leakscan.PATTERNS)
        self.assertEqual(
            [(leakscan.SYMLINK_NOT_SCANNED, "untracked-link.txt", 0, "symlink not followed")],
            findings,
        )

        code, out = self._run_cli(str(self.repo))
        self.assertEqual(1, code)
        self.assertNotIn(self.canary_value, out)

    def test_symlink_to_git_config_is_rejected_without_reading_target(self):
        subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=True)
        git_cfg = self.repo / ".git" / "config"
        git_cfg.write_text(git_cfg.read_text(encoding="utf-8") + f"\n# {self.canary_line}", encoding="utf-8")
        (self.repo / "git-cfg-link.txt").symlink_to(".git/config")
        subprocess.run(["git", "-C", str(self.repo), "add", "git-cfg-link.txt"], check=True)

        findings = leakscan.scan_tree(self.repo, leakscan.PATTERNS)
        self.assertEqual(
            [(leakscan.SYMLINK_NOT_SCANNED, "git-cfg-link.txt", 0, "symlink not followed")],
            findings,
        )

        code, out = self._run_cli(str(self.repo))
        self.assertEqual(1, code)
        self.assertNotIn(self.canary_value, out)

    def test_intermediate_directory_symlink_is_rejected(self):
        outside_dir = self.base / "outside_dir"
        outside_dir.mkdir()
        (outside_dir / "nested.txt").write_text(self.canary_line, encoding="utf-8")
        (self.repo / "dir-link").symlink_to(outside_dir)

        findings = leakscan.scan_tree(self.repo, leakscan.PATTERNS)
        self.assertEqual([(leakscan.SYMLINK_NOT_SCANNED, "dir-link", 0, "symlink not followed")], findings)

        nested_candidate = self.repo / "dir-link" / "nested.txt"
        with mock.patch.object(leakscan, "_candidate_files", return_value=[nested_candidate]):
            nested_findings = leakscan.scan_tree(self.repo, leakscan.PATTERNS)
        self.assertEqual(
            [(leakscan.SYMLINK_NOT_SCANNED, str(Path("dir-link") / "nested.txt"), 0, "symlink not followed")],
            nested_findings,
        )

    def test_symlink_passed_directly_as_root_is_rejected(self):
        root_link = self.base / "root-link.txt"
        root_link.symlink_to(self.outside)

        findings = leakscan.scan_tree(root_link, leakscan.PATTERNS)
        self.assertEqual(
            [(leakscan.SYMLINK_NOT_SCANNED, "root-link.txt", 0, "symlink not followed")], findings
        )

        code, out = self._run_cli(str(root_link))
        self.assertEqual(1, code)
        self.assertIn(leakscan.SYMLINK_NOT_SCANNED, out)
        self.assertNotIn(self.canary_value, out)
        self.assertNotIn("CLEAN", out)

    def test_dir_fd_fallback_and_fd_cleanup_on_error(self):
        sample = self.repo / "plain.txt"
        sample.write_text("clean example.com 192.0.2.1\n", encoding="utf-8")

        with mock.patch.object(os, "supports_dir_fd", set()):
            data = leakscan._read_contained_bytes(self.repo.resolve(), ("plain.txt",))
        self.assertEqual(b"clean example.com 192.0.2.1\n", data)

        fake_fd = 99
        fake_stat = mock.Mock(st_mode=stat.S_IFIFO)
        with (
            mock.patch.object(os, "fstat", return_value=fake_stat),
            mock.patch.object(os, "close") as close_mock,
        ):
            self.assertIsNone(leakscan._read_fd_bytes(fake_fd))
        close_mock.assert_called_once_with(fake_fd)

        eloop = OSError(errno.ELOOP, "Too many levels of symbolic links")
        with mock.patch.object(leakscan, "_read_contained_bytes", side_effect=eloop):
            findings = leakscan.scan_tree(self.repo, leakscan.PATTERNS)
        self.assertEqual([(leakscan.SYMLINK_NOT_SCANNED, "plain.txt", 0, "symlink not followed")], findings)


class RedactedStdoutOutput(unittest.TestCase):
    """CLI stdout must mask matched spans so raw values are never echoed."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.root = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def _run_cli(self, *argv: str) -> tuple[int | str | None, str]:
        out = io.StringIO()
        env = {k: v for k, v in os.environ.items() if k != "LEAKSCAN_TERMS"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(leakscan, "TERMS_DEFAULT", self.root / "absent.txt"),
            mock.patch.object(sys, "argv", ["leakscan.py", *argv]),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            try:
                code = leakscan.main()
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue()

    def test_stdout_redacts_matched_builtin_and_multi_pattern_lines(self):
        canary_literal = "api_" + "key = 'inert_canary_value_123456'"
        canary_ip = CONTROLS["rfc1918-ip"]
        (self.root / "sample.txt").write_text(
            f"prefix {canary_ip} and {canary_literal} suffix\n",
            encoding="utf-8",
        )

        code, out = self._run_cli(str(self.root))
        self.assertEqual(1, code)
        self.assertIn(leakscan.REDACTED, out)
        self.assertNotIn(canary_literal, out)
        self.assertNotIn(canary_ip, out)
        self.assertIn("sample.txt:1:", out)

    def test_stdout_redacts_local_terms_and_long_line_boundary_matches(self):
        first_needle = "Synthetic-Redact-Needle"
        second_needle = "Other-Local-Marker"
        terms_file = self.root / "terms.txt"
        terms_file.write_text(f"{first_needle}\n{second_needle}\n", encoding="utf-8")

        canary_literal = "api_" + "key = 'inert_canary_value_123456'"
        padded_line = ("x" * 150) + " " + canary_literal + "\n"
        scan_dir = self.root / "target"
        scan_dir.mkdir()
        (scan_dir / "long.txt").write_text(
            f"hit {first_needle.upper()} and {second_needle.lower()} here\n{padded_line}",
            encoding="utf-8",
        )

        code, out = self._run_cli("--terms", str(terms_file), str(scan_dir))
        self.assertEqual(1, code)
        self.assertIn(leakscan.REDACTED, out)
        self.assertIn("### local-term[#1]", out)
        self.assertIn("### local-term[#2]", out)
        for term in (first_needle, second_needle):
            self.assertNotIn(term, out)
            self.assertNotIn(term.lower(), out)
            self.assertNotIn(term.upper(), out)
            self.assertNotIn(term.lower(), out.lower())
        self.assertNotIn(canary_literal, out)
        self.assertNotIn(canary_literal[:14], out)

    def test_redact_line_preserves_ordinary_text_and_non_matching_surrounding_text(self):
        local_pattern = (
            "local-term[synthetic-redact-needle]",
            r"(?i)" + re.escape("synthetic-redact-needle"),
            "synthetic-redact-needle",
        )
        plan, _ = leakscan._build_scan_plan(leakscan.PATTERNS + [local_pattern], None)
        lazy_local_rx: dict[int, re.Pattern[str]] = {}

        ordinary_lines = [
            "plain prose without findings",
            "status: ok | host=example.com | addr=192.0.2.1",
            "a | b : c/d (example.com) [192.0.2.1]",
        ]
        for line in ordinary_lines:
            self.assertEqual(line, leakscan._redact_line(line, plan, lazy_local_rx))

        canary_ip = CONTROLS["rfc1918-ip"]
        mixed_line = f"note: host=example.com | addr={canary_ip} | fallback=192.0.2.1"
        self.assertEqual(
            f"note: host=example.com | addr={leakscan.REDACTED} | fallback=192.0.2.1",
            leakscan._redact_line(mixed_line, plan, lazy_local_rx),
        )


if __name__ == "__main__":
    unittest.main()
