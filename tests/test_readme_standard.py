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
import shlex
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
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

# The public repositories the README may link to.
PUBLIC_REPOS = {"assay", "infra-public"}

# Non-user / internal environment variables excluded from the README config gate.
# - LOOM_GATES_CONTAINER: internal guard set by the loom_gates container image (lg_guard.py).
# - PATH: standard OS binary search path.
EXCLUDED_CONFIG_ENV_VARS = frozenset({"LOOM_GATES_CONTAINER", "PATH"})

# Internal container adapter scripts invoked by lg_replay.py inside the container,
# not direct user entrypoints.
EXCLUDED_CONFIG_PATHS = ("suites/loom_gates/adapters/",)

# Optional / runtime-enforced CLI flags that are not declared `required=True` in
# argparse (so static AST cannot distinguish them from ordinary optional flags)
# but are still documented in the root README Configuration table.
RUNTIME_OPTIONAL_FLAGS = (
    "--env",
    "--engine-url",
    "--engine-model",
    "--engine-key-env",
    "--codex-auth",
    "--grug-sha",
    "--rescore",
    "--live",
    "--historical",
    "--findings",
)

_ENV_KEY_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")


def _iter_entrypoint_files(root: Path = ROOT) -> list[Path]:
    """Return sorted Python files under suites/ and tools/, excluding internal adapters."""
    files: list[Path] = []
    for base in ("suites", "tools"):
        base_dir = root / base
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if any(rel.startswith(prefix) for prefix in EXCLUDED_CONFIG_PATHS):
                continue
            files.append(path)
    return files


def _is_os_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _extract_literal_env_reads(tree: ast.AST) -> set[str]:
    """Extract literal environment variable names read via os.environ or os.getenv."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # os.getenv("KEY", ...)
            if (
                node.func.attr == "getenv"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                found.add(node.args[0].value)
            # os.environ.get("KEY", ...)
            elif (
                node.func.attr == "get"
                and _is_os_environ(node.func.value)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                found.add(node.args[0].value)
        # os.environ["KEY"] (read only, not assignment or del)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and _is_os_environ(node.value)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            found.add(node.slice.value)
        # "KEY" in os.environ / "KEY" not in os.environ
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
        ):
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)) and _is_os_environ(comp):
                    found.add(node.left.value)
    return found


def _extract_required_cli_flags(tree: ast.AST) -> set[str]:
    """Extract CLI flags from add_argument(..., required=True) calls."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument" and any(
                kw.arg == "required" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            ):
                flags = [
                    arg.value
                    for arg in node.args
                    if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("-")
                ]
                if flags:
                    long_flags = [f for f in flags if f.startswith("--")]
                    found.add(long_flags[0] if long_flags else flags[0])
    return found


def _extract_provider_env_keys(tree: ast.AST) -> set[str]:
    """Extract env-var names from structured provider key tables (`api_key_env` / `key_env`)."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg
                    and "key_env" in kw.arg.lower()
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and _ENV_KEY_NAME_RE.match(kw.value.value)
                ):
                    found.add(kw.value.value)
        elif isinstance(node, ast.Dict):
            for key_node, val_node in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key_node, ast.Constant)
                    and isinstance(key_node.value, str)
                    and "key_env" in key_node.value.lower()
                    and isinstance(val_node, ast.Constant)
                    and isinstance(val_node.value, str)
                    and _ENV_KEY_NAME_RE.match(val_node.value)
                ):
                    found.add(val_node.value)
    return found


def _discover_config_settings(root: Path = ROOT) -> dict[str, list[str]]:
    """Map each discovered user env var or required CLI flag to defining relative paths."""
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
    return [(setting, paths) for setting, paths in sorted(discovered.items()) if setting not in config_body]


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
    """Map each `## ` heading to the body under it, in file order.

    Fenced code is skipped so a `## ` inside an example is not a heading.
    """
    out: dict[str, list[str]] = {}
    current = None
    fenced = False
    for line in text.splitlines():
        if line.startswith(("```", "~~~")):
            fenced = not fenced
        if not fenced and line.startswith("## "):
            current = line[3:].strip()
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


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
        # Dynamically discovers all env vars (literal reads + structured provider
        # key tables) and required CLI flags, plus verifies runtime-enforced
        # optional flags so new settings require no manual test updates.
        body = self.sections.get("Configuration", "")
        discovered = _discover_config_settings(ROOT)
        self.assertTrue(discovered, "expected AST discovery to find suite settings")
        for setting in sorted(set(discovered) | set(RUNTIME_OPTIONAL_FLAGS)):
            with self.subTest(setting=setting):
                self.assertIn(setting, body)
                self.assertIn(setting, self._source_text())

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
        for call in ast.walk(source):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                if call.func.attr == "add_argument" and any(
                    key.arg == "required" and isinstance(key.value, ast.Constant) and key.value.value is True
                    for key in call.keywords
                ):
                    self.assertIn(call.args[0].value, self.sections["Configuration"])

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
                'CFG = dict(api_key_env="TEST_PROVIDER_API_KEY")\n'
                "ap = argparse.ArgumentParser()\n"
                'ap.add_argument("--test-undocumented", required=True)\n',
                encoding="utf-8",
            )
            missing = _find_missing_config_settings("", tmp_root)
            self.assertEqual(
                missing,
                [
                    ("--test-undocumented", ["suites/demo/demo_runner.py"]),
                    ("TEST_PROVIDER_API_KEY", ["suites/demo/demo_runner.py"]),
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

    def test_scoreboard_walkthrough_paths_follow_its_directory_changes(self):
        section = self.text.split("### Adding a model to the scoreboard", 1)[1]
        block = re.search(r"```bash\n(.*?)```", section, re.S).group(1)
        cwd = ROOT
        for line in block.splitlines():
            if line.startswith("cd "):
                cwd = (cwd / shlex.split(line.rstrip(chr(92)))[1]).resolve()
            elif line.startswith(("python3 ", "$EDITOR ")):
                self.assertTrue((cwd / shlex.split(line.rstrip(chr(92)))[1]).is_file(), line)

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
