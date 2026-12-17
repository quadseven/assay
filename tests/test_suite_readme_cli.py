"""Verify CLI examples in root README.md, suites/README.md, and suites/*/README.md work under uv run python.

Every fenced shell block in a scanned README should be copy-pasteable from the
repository root after `uv sync --locked`:
- directory changes (`cd ...`) are tracked per fenced block starting at repo root
- Python invocations must use `uv run python` (never bare `python` or `python3`),
  except for `python3 tools/leakscan.py` in root `README.md` which must match
  `.github/workflows/ci.yml`
- every referenced `.py` script must exist at the resolved path
- every referenced `.py` script must exit 0 on `--help` under `uv run python`
  with no network access, API keys, or model server
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from _doc_guard import (
    ROOT,
    PythonInvocation,
    discover_suite_dirs,
    extract_cli_spec,
    extract_help_flags,
    run_script_help,
)
from _doc_guard import (
    iter_shell_blocks as _iter_shell_blocks,
)
from _doc_guard import (
    parse_shell_block as _parse_shell_block,
)

SUITES_DIR = ROOT / "suites"

# Bare `python3` commands that intentionally match `.github/workflows/ci.yml`
# (verified by `tests/test_readme_standard.py::test_run_and_test_matches_ci`).
BARE_PYTHON_ALLOWED: frozenset[tuple[Path, str]] = frozenset(
    {
        (Path("README.md"), "tools/leakscan.py"),
        (Path("AGENTS.md"), "tools/leakscan.py"),
    }
)

# Explicit allowlist for suite directories that intentionally contain no Python
# CLI examples in their `suites/<name>/README.md`. Currently every suite ships
# Python CLI examples, so this allowlist is empty.
SUITES_WITHOUT_PYTHON_CLI: frozenset[str] = frozenset()


def _is_bare_python_allowed(inv: PythonInvocation, root: Path = ROOT) -> bool:
    """Return True only for documented bare `python3` commands pinned to CI."""
    if inv.script_arg is None or inv.cwd != root.resolve():
        return False
    rel_readme = inv.readme.relative_to(root)
    return (rel_readme, inv.script_arg) in BARE_PYTHON_ALLOWED and inv.command.lstrip().startswith("python3 ")


def _collect_suite_invocations(root: Path = ROOT) -> list[PythonInvocation]:
    """Collect all Python invocations across README.md, AGENTS.md, suites/README.md, and all suite READMEs."""
    invocations: list[PythonInvocation] = []
    docs: list[Path] = []
    for candidate in (root / "README.md", root / "AGENTS.md", root / "suites" / "README.md"):
        if candidate.is_file():
            docs.append(candidate)
    for suite_name in discover_suite_dirs(root):
        readme = root / "suites" / suite_name / "README.md"
        if readme.is_file():
            docs.append(readme)

    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for idx, block in enumerate(_iter_shell_blocks(text), 1):
            invocations.extend(_parse_shell_block(block, doc, idx, root=root))
    return invocations


def _normalize_flag_token(tok: str) -> str | None:
    """Return the normalized CLI flag name if `tok` looks like a CLI flag, else None."""
    cleaned = tok.strip("[]")
    if cleaned == "--":
        return "--"
    if cleaned.startswith("--") and len(cleaned) > 2:
        return cleaned.split("=", 1)[0]
    if cleaned.startswith("-") and len(cleaned) == 2 and cleaned[1].isalpha():
        return cleaned
    return None


def _check_invocation_subcommand(inv: PythonInvocation, spec, rel_readme: str) -> list[str]:
    """Validate the first positional subcommand token when the target script defines subcommands."""
    if not (spec.subcommands and inv.script_args):
        return []
    first_arg = inv.script_args[0].strip("[]")
    if (
        not first_arg
        or first_arg.startswith("-")
        or (first_arg.startswith("<") and first_arg.endswith(">"))
        or first_arg in spec.subcommands
    ):
        return []
    return [
        f"{rel_readme} block {inv.block_index}: unknown subcommand {first_arg!r} "
        f"for {inv.script_arg} (expected one of {sorted(spec.subcommands)})"
    ]


def _filter_flags_with_help_fallback(
    inv: PythonInvocation,
    unknown_flags: list[str],
    help_cache: dict[tuple[Path, str], set[str]] | None,
) -> list[str]:
    """Filter out flags that appear in the script's `--help` output."""
    assert inv.script_arg is not None
    cache = help_cache if help_cache is not None else {}
    cache_key = (inv.cwd, inv.script_arg)
    help_flags = cache.get(cache_key)
    if help_flags is None:
        proc = run_script_help(inv.cwd, inv.script_arg)
        help_flags = extract_help_flags(proc.stdout + "\n" + proc.stderr) if proc.returncode == 0 else set()
        cache[cache_key] = help_flags
    return [flag for flag in unknown_flags if flag not in help_flags]


def validate_invocation_cli(
    inv: PythonInvocation,
    *,
    root: Path = ROOT,
    help_cache: dict[tuple[Path, str], set[str]] | None = None,
    allow_help_fallback: bool = True,
) -> list[str]:
    """Validate flags and subcommands in a Python invocation against AST (with `--help` fallback)."""
    if inv.script_arg is None or inv.script_path is None or not inv.script_path.is_file():
        return []

    rel_readme = (
        inv.readme.relative_to(root).as_posix() if inv.readme.is_relative_to(root) else str(inv.readme)
    )
    tree = ast.parse(inv.script_path.read_text(encoding="utf-8"), filename=str(inv.script_path))
    spec = extract_cli_spec(tree)
    errors = _check_invocation_subcommand(inv, spec, rel_readme)

    unknown_flags: list[str] = []
    for tok in inv.script_args:
        flag = _normalize_flag_token(tok)
        if flag == "--":
            break
        if flag is not None and flag not in spec.flags:
            unknown_flags.append(flag)

    if unknown_flags and allow_help_fallback:
        unknown_flags = _filter_flags_with_help_fallback(inv, unknown_flags, help_cache)

    for flag in unknown_flags:
        errors.append(
            f"{rel_readme} block {inv.block_index}: unknown CLI flag {flag!r} "
            f"for {inv.script_arg}: {inv.command}"
        )
    return errors


class SuiteReadmeCliParserTest(unittest.TestCase):
    def test_detects_bare_python_and_python3(self):
        block = "\n".join(
            [
                "python suites/review_quality/rq_runner.py --reps 2",
                "OPENCODE_GO_API_KEY=... python3 suites/review_quality/rq_runner.py --rows x.json",
            ]
        )
        invs = _parse_shell_block(block, Path("README.md"), 1)
        self.assertEqual(len(invs), 2)
        self.assertTrue(all(not inv.uses_uv_run for inv in invs))
        self.assertEqual(invs[0].script_path, (ROOT / "suites/review_quality/rq_runner.py").resolve())

    def test_tracks_cd_and_line_continuations(self):
        block = "\n".join(
            [
                "# leading comment",
                "cd suites/persona_chat",
                "uv run python probe.py \\",
                "  --url http://example.com:8000 \\",
                "  --model test-model   # inline comment",
            ]
        )
        invs = _parse_shell_block(block, Path("README.md"), 1)
        self.assertEqual(len(invs), 1)
        self.assertTrue(invs[0].uses_uv_run)
        self.assertEqual(invs[0].cwd, (ROOT / "suites/persona_chat").resolve())
        self.assertEqual(invs[0].script_path, (ROOT / "suites/persona_chat/probe.py").resolve())

    def test_handles_env_prefixes_with_spaces_and_command_substitution(self):
        block = "\n".join(
            [
                "cd suites/nutrition",
                "PROMPTFOO_PYTHON=$(uv run python -c 'import sys; print(sys.executable)') \\",
                "POOLSIDE_API_KEY=<your Poolside API key> \\",
                "  npx --yes promptfoo@0.121.11 eval",
                "LR_GATEWAY_URL=<gateway base url> uv run python ../pr_review/prr_replay.py --live",
            ]
        )
        invs = _parse_shell_block(block, Path("README.md"), 1)
        self.assertEqual(len(invs), 1)
        self.assertTrue(invs[0].uses_uv_run)
        self.assertEqual(invs[0].script_path, (ROOT / "suites/pr_review/prr_replay.py").resolve())

    def test_ignores_non_shell_fences(self):
        md = "```text\npython fake.py\n```\n```sh\nuv run python suites/review_quality/rq_runner.py\n```\n"
        blocks = _iter_shell_blocks(md)
        self.assertEqual(len(blocks), 1)
        invs = _parse_shell_block(blocks[0], Path("README.md"), 1)
        self.assertEqual(len(invs), 1)
        self.assertTrue(invs[0].uses_uv_run)

    def test_bare_python_allowlist_only_permits_root_readme_and_agents_leakscan(self):
        allowed_readme = _parse_shell_block("python3 tools/leakscan.py --selftest", ROOT / "README.md", 1)[0]
        self.assertTrue(_is_bare_python_allowed(allowed_readme))
        allowed_agents = _parse_shell_block("python3 tools/leakscan.py .", ROOT / "AGENTS.md", 1)[0]
        self.assertTrue(_is_bare_python_allowed(allowed_agents))

        disallowed_cases = [
            ("python tools/leakscan.py --selftest", ROOT / "README.md"),
            ("python3 tools/scoreboard.py --write", ROOT / "README.md"),
            ("python3 tools/scoreboard.py --write", ROOT / "AGENTS.md"),
            ("python3 tools/scoreboard.py --write", SUITES_DIR / "README.md"),
            ("python3 tools/leakscan.py .", SUITES_DIR / "README.md"),
        ]
        for cmd, readme in disallowed_cases:
            with self.subTest(cmd=cmd, readme=str(readme.relative_to(ROOT))):
                inv = _parse_shell_block(cmd, readme, 1)[0]
                self.assertFalse(_is_bare_python_allowed(inv))

    def test_splits_compound_shell_commands_and_tracks_cd(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "suites" / "demo").mkdir(parents=True)
            block = (
                "cd suites/demo && uv run python missing.py --flag val\n"
                "uv run python a.py; uv run python b.py || uv run python c.py\n"
            )
            invs = _parse_shell_block(block, tmp_root / "README.md", 1, root=tmp_root)
            self.assertEqual([inv.script_arg for inv in invs], ["missing.py", "a.py", "b.py", "c.py"])
            expected_cwd = (tmp_root / "suites" / "demo").resolve()
            self.assertTrue(all(inv.cwd == expected_cwd for inv in invs))
            self.assertFalse(invs[0].script_path.is_file())

    def test_validate_invocation_cli_rejects_unknown_flag_and_subcommand(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            script = tmp_root / "suites" / "demo" / "cli.py"
            script.parent.mkdir(parents=True)
            script.write_text(
                "import argparse\n"
                "ap = argparse.ArgumentParser()\n"
                "sub = ap.add_subparsers()\n"
                'p_run = sub.add_parser("run")\n'
                'p_run.add_argument("--valid-flag")\n',
                encoding="utf-8",
            )
            block = (
                "uv run python suites/demo/cli.py run --valid-flag ok\n"
                "uv run python suites/demo/cli.py run --nonexistent-flag oops\n"
                "uv run python suites/demo/cli.py bogus --valid-flag ok\n"
            )
            invs = _parse_shell_block(block, tmp_root / "README.md", 1, root=tmp_root)
            self.assertEqual(
                validate_invocation_cli(invs[0], root=tmp_root, allow_help_fallback=False),
                [],
            )
            bad_flag_errors = validate_invocation_cli(invs[1], root=tmp_root, allow_help_fallback=False)
            self.assertEqual(len(bad_flag_errors), 1, bad_flag_errors)
            self.assertIn("--nonexistent-flag", bad_flag_errors[0])

            bad_subcmd_errors = validate_invocation_cli(invs[2], root=tmp_root, allow_help_fallback=False)
            self.assertEqual(len(bad_subcmd_errors), 1, bad_subcmd_errors)
            self.assertIn("bogus", bad_subcmd_errors[0])

    def test_collect_suite_invocations_scans_agents_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "AGENTS.md").write_text(
                "# Agents\n\n```bash\nuv run python tools/missing_script.py --check\n```\n",
                encoding="utf-8",
            )
            invs = _collect_suite_invocations(tmp_root)
            self.assertEqual(len(invs), 1)
            self.assertEqual(invs[0].readme, tmp_root / "AGENTS.md")
            self.assertEqual(invs[0].script_arg, "tools/missing_script.py")
            self.assertFalse(invs[0].script_path.is_file())


class SuiteReadmeCliTest(unittest.TestCase):
    def test_every_suite_readme_command_uses_uv_run_and_resolves_script(self):
        invocations = _collect_suite_invocations()
        self.assertTrue(invocations, "expected at least one Python command in scanned docs")

        readmes_covered = {inv.readme.relative_to(ROOT) for inv in invocations}
        self.assertIn(Path("README.md"), readmes_covered)
        self.assertIn(Path("AGENTS.md"), readmes_covered)
        self.assertIn(Path("suites/README.md"), readmes_covered)

        suites_covered = {
            inv.readme.parent.name for inv in invocations if inv.readme.parent.parent == SUITES_DIR
        }
        expected_suites = set(discover_suite_dirs(ROOT)) - SUITES_WITHOUT_PYTHON_CLI
        self.assertTrue(expected_suites, "expected at least one suite under suites/")
        missing_suites = sorted(expected_suites - suites_covered)
        self.assertEqual(
            missing_suites,
            [],
            f"Suite READMEs with no parsed Python CLI examples: {', '.join(missing_suites)}",
        )

        for inv in invocations:
            rel_readme = inv.readme.relative_to(ROOT)
            with self.subTest(readme=str(rel_readme), block=inv.block_index, command=inv.command):
                self.assertTrue(
                    inv.uses_uv_run or _is_bare_python_allowed(inv),
                    f"{rel_readme} block {inv.block_index} uses bare python/python3; "
                    f"use `uv run python`: {inv.command}",
                )
                if inv.script_arg is not None:
                    self.assertIsNotNone(inv.script_path)
                    self.assertTrue(
                        inv.script_path.is_file(),
                        f"{rel_readme} block {inv.block_index}: script {inv.script_arg!r} "
                        f"not found from {inv.cwd.relative_to(ROOT)} (resolved {inv.script_path})",
                    )

    def test_every_readme_python_invocation_uses_valid_flags_and_subcommands(self):
        invocations = _collect_suite_invocations()
        help_cache: dict[tuple[Path, str], set[str]] = {}
        checked = 0
        for inv in invocations:
            if inv.script_arg is None or inv.script_path is None or not inv.script_path.is_file():
                continue
            checked += 1
            rel_readme = inv.readme.relative_to(ROOT)
            with self.subTest(readme=str(rel_readme), block=inv.block_index, command=inv.command):
                errors = validate_invocation_cli(inv, root=ROOT, help_cache=help_cache)
                self.assertEqual(errors, [], "\n".join(errors))
        self.assertGreater(checked, 0, "expected at least one Python script invocation to validate")

    def test_every_referenced_script_help_exits_zero(self):
        invocations = _collect_suite_invocations()
        seen: dict[tuple[Path, str], PythonInvocation] = {}
        for inv in invocations:
            if inv.script_arg is not None and inv.script_path is not None and inv.script_path.is_file():
                seen.setdefault((inv.cwd, inv.script_arg), inv)

        self.assertTrue(seen, "expected at least one referenced Python script in scanned docs")
        self.assertIn((ROOT, "tools/scoreboard.py"), seen)
        self.assertIn((ROOT, "tools/leakscan.py"), seen)

        for (cwd, script_arg), inv in sorted(seen.items()):
            rel_readme = inv.readme.relative_to(ROOT)
            with self.subTest(readme=str(rel_readme), cwd=str(cwd.relative_to(ROOT)), script=script_arg):
                proc = run_script_help(cwd, script_arg)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"`uv run python {script_arg} --help` failed in {cwd.relative_to(ROOT)} "
                    f"(exit {proc.returncode}):\nstdout: {proc.stdout}\nstderr: {proc.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
