"""README.md follows the public README standard (issue 69 in this repo).

The standard lives in the shared public template repository
(templates/public-repo/README-STANDARD.md in quadseven/infra-public). It asks
for an opening (name, one line, two or three sentences), seven sections in a
fixed order, one Mermaid diagram, a Status section that links one live issue,
and the public-repo text rules: ASCII only, nothing private or stale.

These tests keep a later edit from sliding the README back: a section going
missing or out of order, box art replacing the diagram, a middle dot coming
back through the generated scoreboard, or a link to a repository that is not
public.
"""

from __future__ import annotations

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path

from _doc_guard import (
    EXCLUDED_CONFIG_ENV_VARS,
    EXCLUDED_CONFIG_PATHS,
    PUBLIC_REPOS,
    ROOT,
    contains_setting_token,
    extract_literal_env_reads,
    extract_provider_env_keys,
    extract_required_cli_flags,
    extract_sections,
    iter_entrypoint_files,
    iter_shell_commands,
    parse_shell_block,
)

README = ROOT / "README.md"
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"

SECTIONS = (
    "What it does",
    "Quick start",
    "How it works",
    "Run and test locally",
    "Configuration",
    "Status",
    "Contributing",
)

# Optional (non-`required=True`) CLI flags documented in root README.md Configuration
# that static AST required-flag traversal cannot infer automatically.
RUNTIME_OPTIONAL_FLAGS = (
    "--codex-auth",
    "--context-tokens",
    "--engine-key-env",
    "--engine-model",
    "--engine-url",
    "--env",
    "--findings",
    "--grug-sha",
    "--historical",
    "--live",
    "--rescore",
    "--trials",
)


def _iter_entrypoint_files(root: Path = ROOT) -> list[Path]:
    """Return sorted Python files under suites/ and tools/, excluding internal adapters."""
    return iter_entrypoint_files(root, excluded_prefixes=EXCLUDED_CONFIG_PATHS)


def _extract_literal_env_reads(tree: ast.AST) -> set[str]:
    return extract_literal_env_reads(tree)


def _extract_required_cli_flags(tree: ast.AST) -> set[str]:
    return extract_required_cli_flags(tree)


def _extract_provider_env_keys(tree: ast.AST) -> set[str]:
    return extract_provider_env_keys(tree)


def _discover_config_settings(root: Path = ROOT) -> dict[str, list[str]]:
    """Map each discovered user env var, provider key, or required CLI flag to relative paths."""
    discovered: dict[str, list[str]] = {}
    for path in _iter_entrypoint_files(root):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        settings = (
            (_extract_literal_env_reads(tree) | _extract_provider_env_keys(tree)) - EXCLUDED_CONFIG_ENV_VARS
        ) | _extract_required_cli_flags(tree)
        for setting in sorted(settings):
            discovered.setdefault(setting, []).append(rel)
    return discovered


def _find_missing_config_settings(config_body: str, root: Path = ROOT) -> list[tuple[str, list[str]]]:
    """Return sorted (setting, paths) pairs discovered in code but absent from config_body."""
    discovered = _discover_config_settings(root)
    return [
        (setting, paths)
        for setting, paths in sorted(discovered.items())
        if not contains_setting_token(config_body, setting)
    ]


def _find_walkthrough_path_errors(readme_text: str, root: Path = ROOT) -> list[str]:
    """Verify every Python script and `$EDITOR` path in the scoreboard walkthrough resolves."""
    errors: list[str] = []
    if "### Adding a model to the scoreboard" not in readme_text:
        return ["Missing `### Adding a model to the scoreboard` section"]
    section = readme_text.split("### Adding a model to the scoreboard", 1)[1]
    match = re.search(r"```bash\n(.*?)```", section, re.S)
    if not match:
        return ["Missing bash block in `### Adding a model to the scoreboard`"]
    block = match.group(1)

    for cmd in iter_shell_commands(block, root=root):
        if cmd.tokens and cmd.tokens[0] == "$EDITOR" and len(cmd.tokens) >= 2:
            target = (cmd.cwd / cmd.tokens[1]).resolve()
            if not target.is_file():
                errors.append(f"Missing $EDITOR target `{cmd.tokens[1]}` from `{cmd.cwd}`: {cmd.raw_command}")

    for inv in parse_shell_block(block, root / "README.md", 1, root=root):
        if inv.script_arg is not None and (inv.script_path is None or not inv.script_path.is_file()):
            errors.append(f"Missing walkthrough script `{inv.script_arg}` from `{inv.cwd}`: {inv.command}")

    return errors


def _find_ai_review_markers(root: Path = ROOT) -> list[tuple[str, int, str]]:
    """Return (rel_path, line_no, line) for any AI-REVIEW marker in root or suite READMEs."""
    readmes = [root / "README.md"]
    suites_dir = root / "suites"
    if suites_dir.is_dir():
        readmes.extend(sorted(suites_dir.rglob("README.md")))
    hits: list[tuple[str, int, str]] = []
    for path in readmes:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "AI-REVIEW" in line:
                hits.append((rel, lineno, line))
    return hits


def _sections(text: str) -> dict[str, str]:
    """Map each `## ` heading to the body under it, in file order."""
    return extract_sections(text)


class ReadmeStandardTest(unittest.TestCase):
    def setUp(self):
        self.text = README.read_text(encoding="utf-8")
        self.sections = _sections(self.text)

    def test_opening_is_name_line_and_short_prose(self):
        lines = self.text.splitlines()
        self.assertEqual(lines[0], "# assay")
        self.assertEqual(lines[1], "")
        self.assertTrue(lines[2].strip())
        self.assertEqual(lines[3], "", "the one-line description is a single line")
        opening = self.text.split("\n## ", 1)[0]
        paragraphs = [p for p in opening.split("\n\n")[2:] if p.strip()]
        self.assertTrue(1 <= len(paragraphs) <= 2, paragraphs)

    def test_required_sections_come_first_in_order(self):
        names = list(self.sections)
        self.assertEqual(names[: len(SECTIONS)], list(SECTIONS), names)

    def test_how_it_works_has_one_mermaid_diagram(self):
        body = self.sections.get("How it works", "")
        self.assertEqual(body.count("```mermaid"), 1)
        self.assertEqual(self.text.count("```mermaid"), 1)

    def test_how_it_works_names_every_suite(self):
        body = self.sections.get("How it works", "")
        for suite in sorted(p.name for p in (ROOT / "suites").iterdir() if p.is_dir()):
            with self.subTest(suite=suite):
                self.assertIn(f"suites/{suite}/", body)

    def test_ascii_only_and_no_box_art(self):
        for n, line in enumerate(self.text.splitlines(), 1):
            with self.subTest(line=n):
                self.assertTrue(line.isascii(), line)
                self.assertNotRegex(line, r"\+[-=]{3,}|[-=]{3,}\+")

    def test_run_and_test_matches_ci(self):
        ci = CI_YML.read_text(encoding="utf-8")
        body = self.sections.get("Run and test locally", "")
        for key in ("install-cmd", "test-cmd"):
            cmd = re.search(rf'{key}: "([^"]+)"', ci).group(1)
            with self.subTest(key=key):
                self.assertIn(cmd, body)
        version = re.search(r'ruff-version: "([^"]+)"', ci).group(1)
        self.assertIn(f"uvx ruff@{version} check .", body)
        self.assertIn(f"uvx ruff@{version} format --check .", body)
        for line in re.findall(r"^\s+(python3 tools/leakscan\.py.*)$", ci, re.M):
            with self.subTest(leakscan=line):
                self.assertIn(line.strip(), body)

    def test_configuration_names_the_settings_the_suites_read(self):
        # Dynamically discovers env vars, structured provider key tables, and
        # required CLI flags, plus runtime-enforced optional CLI flags.
        body = self.sections.get("Configuration", "")
        settings = sorted(set(_discover_config_settings(ROOT)) | set(RUNTIME_OPTIONAL_FLAGS))
        for setting in settings:
            with self.subTest(setting=setting):
                self.assertTrue(
                    contains_setting_token(body, setting),
                    f"{setting!r} not matched at token boundary in README.md Configuration",
                )
                self.assertTrue(
                    contains_setting_token(self._source_text(), setting),
                    f"{setting!r} not matched at token boundary in suite/tool sources",
                )

    def test_agentic_scope_agrees_with_catalog_and_measurements(self):
        count = len(list((ROOT / "suites/agentic_coding/tasks").glob("*/task.json")))
        self.assertIn(f"current catalog contains {count} tasks", self.text)
        measurements = json.loads(
            (ROOT / "suites/agentic_coding/results/scoreboard.json").read_text(encoding="utf-8")
        )["measurements"]
        if any(not row.get("void") for row in measurements):
            self.assertNotIn("Every agentic-coding row above is `void`", self.text)
        self.assertIn("--endpoint", self.text.split("### Adding a model to the scoreboard", 1)[1])

    def test_cloud_required_arguments_are_documented(self):
        source = ast.parse((ROOT / "suites/nutrition/nutribench_runner_cloud.py").read_text(encoding="utf-8"))
        for flag in sorted(_extract_required_cli_flags(source)):
            self.assertTrue(
                contains_setting_token(self.sections["Configuration"], flag),
                f"{flag!r} not matched at token boundary in README.md Configuration",
            )

    def test_discovered_config_settings_are_documented(self):
        missing = _find_missing_config_settings(self.sections.get("Configuration", ""), ROOT)
        if missing:
            details = "; ".join(f"{setting} ({', '.join(paths)})" for setting, paths in missing)
            self.fail(f"Undocumented configuration settings missing from README.md Configuration: {details}")

    def test_readmes_have_no_ai_review_markers(self):
        hits = _find_ai_review_markers(ROOT)
        if hits:
            details = "; ".join(f"{rel}:{lineno}" for rel, lineno, _ in hits)
            self.fail(f"Leftover AI-REVIEW markers found in public READMEs: {details}")

    def test_ast_config_gate_flags_synthetic_undocumented_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            script = tmp_root / "suites" / "demo" / "demo_runner.py"
            script.parent.mkdir(parents=True)
            script.write_text(
                "import argparse, os\n"
                'VAL = os.environ.get("TEST_UNDOCUMENTED_VAR")\n'
                'PROVIDERS = [dict(api_key_env="TEST_PROVIDER_KEY"), {"key_env": "TEST_DICT_KEY"}]\n'
                "ap = argparse.ArgumentParser()\n"
                'ap.add_argument("--test-undocumented", required=True)\n',
                encoding="utf-8",
            )
            missing = _find_missing_config_settings("", tmp_root)
            self.assertEqual(
                missing,
                [
                    ("--test-undocumented", ["suites/demo/demo_runner.py"]),
                    ("TEST_DICT_KEY", ["suites/demo/demo_runner.py"]),
                    ("TEST_PROVIDER_KEY", ["suites/demo/demo_runner.py"]),
                    ("TEST_UNDOCUMENTED_VAR", ["suites/demo/demo_runner.py"]),
                ],
            )

    def test_ai_review_hygiene_gate_flags_synthetic_marker_in_readme_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "README.md").write_text("# demo\n<!-- AI-REVIEW test -->\n", encoding="utf-8")
            fixture = tmp_root / "suites" / "demo" / "cases" / "case.json"
            fixture.parent.mkdir(parents=True)
            fixture.write_text('{"pattern": "AI-REVIEW"}\n', encoding="utf-8")
            hits = _find_ai_review_markers(tmp_root)
            self.assertEqual(hits, [("README.md", 2, "<!-- AI-REVIEW test -->")])

    def test_token_boundary_matching_rejects_prefix_and_suffix_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            script = tmp_root / "suites" / "demo" / "demo_runner.py"
            script.parent.mkdir(parents=True)
            script.write_text(
                "import argparse\n"
                "ap = argparse.ArgumentParser()\n"
                'ap.add_argument("--root", required=True)\n'
                'ap.add_argument("--out", required=True)\n',
                encoding="utf-8",
            )
            missing = _find_missing_config_settings("Use `--base-root` and `--out-dir`.", tmp_root)
            self.assertEqual(
                missing,
                [
                    ("--out", ["suites/demo/demo_runner.py"]),
                    ("--root", ["suites/demo/demo_runner.py"]),
                ],
            )
            self.assertEqual(
                _find_missing_config_settings("Use `--root` and `--out`.", tmp_root),
                [],
            )

    def test_extract_sections_preserves_fenced_blocks_and_ignores_fenced_headings(self):
        md = (
            "# Title\n\n"
            "## How it works\n\n"
            "```mermaid\n"
            "graph LR\n"
            "  A --> B\n"
            "```\n\n"
            "```bash\n"
            "## Not a section heading\n"
            "echo hi\n"
            "```\n\n"
            "After fence.\n\n"
            "## Next\n\n"
            "Next body.\n"
        )
        sections = extract_sections(md)
        self.assertEqual(list(sections), ["How it works", "Next"])
        body = sections["How it works"]
        self.assertEqual(body.count("```mermaid"), 1)
        self.assertIn("```bash\n## Not a section heading\necho hi\n```", body)
        self.assertIn("After fence.", body)
        self.assertEqual(sections["Next"].strip(), "Next body.")

    def test_scoreboard_walkthrough_paths_follow_its_directory_changes(self):
        errors = _find_walkthrough_path_errors(self.text, ROOT)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_scoreboard_walkthrough_guard_catches_broken_uv_run_python_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "suites" / "demo" / "results").mkdir(parents=True)
            (tmp_root / "suites" / "demo" / "results" / "scoreboard.json").write_text("{}", encoding="utf-8")
            (tmp_root / "tools").mkdir(parents=True)
            (tmp_root / "tools" / "scoreboard.py").write_text("", encoding="utf-8")
            readme = (
                "### Adding a model to the scoreboard\n\n"
                "```bash\n"
                "cd suites/demo\n"
                "uv run python missing_runner.py --flag val\n"
                "cd ../..\n"
                "$EDITOR suites/demo/results/scoreboard.json\n"
                "uv run python tools/scoreboard.py --write\n"
                "```\n"
            )
            errors = _find_walkthrough_path_errors(readme, tmp_root)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn("missing_runner.py", errors[0])

    def _source_text(self) -> str:
        if not hasattr(self, "_src"):
            paths = list((ROOT / "suites").rglob("*.py")) + list((ROOT / "tools").rglob("*.py"))
            self._src = "\n".join(p.read_text(encoding="utf-8") for p in paths)
        return self._src

    def test_status_links_one_live_issue_in_this_repo(self):
        body = self.sections.get("Status", "")
        links = re.findall(r"https://github\.com/quadseven/assay/issues/\d+", body)
        self.assertEqual(len(links), 1, body)
        self.assertNotRegex(body, r"(?<![/\w])#\d+")

    def test_contributing_names_pr_checks_and_agents(self):
        body = self.sections.get("Contributing", "")
        self.assertIn("pull request", body)
        self.assertIn("AGENTS.md", body)
        for check in ("ci.yml", "check.leak-scan.yml"):
            with self.subTest(check=check):
                self.assertIn(check, body)

    def test_links_only_public_repos(self):
        for repo in re.findall(r"github\.com/quadseven/([A-Za-z0-9_.-]+)", self.text):
            with self.subTest(repo=repo):
                self.assertIn(repo.removesuffix(".git"), PUBLIC_REPOS)

    def test_every_linked_path_exists(self):
        for target in re.findall(r"\]\(((?:suites|tools|tests)/[^)#]*|[A-Z]+\.md|LICENSE)\)", self.text):
            with self.subTest(target=target):
                self.assertTrue((ROOT / target).exists(), target)


if __name__ == "__main__":
    unittest.main()
