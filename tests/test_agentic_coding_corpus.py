"""Integration tests for the agentic_coding task corpus invariants."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover - bare stdlib unittest without pytest
    pytest = None

if pytest is not None:
    pytestmark = pytest.mark.integration

_TESTS_DIR = str(Path(__file__).resolve().parent)
_SUITE_DIR = str(Path(__file__).resolve().parent.parent / "suites" / "agentic_coding")
for _p in (_TESTS_DIR, _SUITE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from grade import Outcome, PytestRun, changed_files, grade, out_of_scope, read_pytest_run  # noqa: E402

TASKS = Path(__file__).resolve().parent.parent / "suites" / "agentic_coding" / "tasks"
SOLUTIONS = Path(__file__).resolve().parent / "fixtures" / "agentic_coding_solutions"


class TestCorpusInvariant(unittest.TestCase):
    """Every task must be REAL: its hidden test fails on the starting tree, the
    tests shipped alongside it pass there, and a minimal reference solution
    touching only `task["allowed"]` passes both suites.

    Without the first, a model scores by doing nothing. Without the second, a
    model can 'pass' by deleting a test that was already red. Without the
    third, an unsolvable task can slip into the corpus. This is the check that
    keeps the published numbers meaningful.
    """

    def _run(self, cwd, target=""):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q"]
            + ([target] if target else []),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=300,
        )
        return read_pytest_run(proc.stdout + proc.stderr, proc.returncode)

    def _check_task(self, spec: Path) -> tuple[Path, dict, bool, PytestRun, PytestRun]:
        task = json.loads(spec.read_text())
        has_hidden = (spec.parent / "hidden_test.py").is_file()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for f in (spec.parent / "before").iterdir():
                if f.is_file():
                    shutil.copy2(f, work / f.name)
            shipped = self._run(work)
            shutil.copy2(spec.parent / "hidden_test.py", work / "hidden_test.py")
            hidden = self._run(work, "hidden_test.py")
        return spec, task, has_hidden, shipped, hidden

    def test_every_task_is_well_formed(self):
        specs = sorted(TASKS.glob("*/task.json"))
        self.assertGreater(len(specs), 0, "no tasks found")
        cpu_budget = 2 if os.environ.get("PYTEST_XDIST_WORKER") else (os.cpu_count() or 4)
        max_workers = min(len(specs), cpu_budget)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            checked = list(pool.map(self._check_task, specs))
        for spec, task, has_hidden, shipped, hidden in checked:
            with self.subTest(task=task.get("name", spec.parent.name)):
                for key in ("name", "summary", "why_this_task", "instruction", "allowed"):
                    self.assertIn(key, task)
                self.assertTrue(has_hidden)
                self.assertTrue(shipped.green, f"{task['name']}: shipped tests are not green")
                self.assertGreater(
                    hidden.failed,
                    0,
                    f"{task['name']}: hidden test PASSES on the starting tree, so the "
                    "task can be solved by doing nothing",
                )

    def test_allowed_files_exist_in_the_before_tree(self):
        for spec in sorted(TASKS.glob("*/task.json")):
            task = json.loads(spec.read_text())
            with self.subTest(task=task["name"]):
                for name in task["allowed"]:
                    self.assertTrue((spec.parent / "before" / name).is_file(), name)

    def test_hidden_tests_are_not_in_the_before_tree(self):
        """A model that can read its grader is being graded on the wrong thing."""
        for spec in sorted(TASKS.glob("*/task.json")):
            with self.subTest(task=spec.parent.name):
                self.assertFalse((spec.parent / "before" / "hidden_test.py").exists())

    @staticmethod
    def _extract_why_these_tasks_section(readme_text: str) -> list[str]:
        """Return lines inside the `## Why these tasks` section of the README."""
        section_lines: list[str] = []
        in_section = False
        for line in readme_text.splitlines():
            if line.strip() == "## Why these tasks":
                in_section = True
                continue
            if in_section:
                if line.startswith("## "):
                    break
                section_lines.append(line)
        if not in_section:
            raise AssertionError("missing '## Why these tasks' section in suites/agentic_coding/README.md")
        return section_lines

    @classmethod
    def _parse_readme_why_these_tasks(cls, readme_text: str) -> list[str]:
        """Extract backticked task names from the `## Why these tasks` table."""
        section_lines = cls._extract_why_these_tasks_section(readme_text)
        tasks: list[str] = []
        in_table = False
        seen_separator = False
        for line in section_lines:
            stripped = line.strip()
            if not stripped.startswith("|"):
                if in_table:
                    break
                continue
            in_table = True
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if not seen_separator:
                if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    seen_separator = True
                continue
            first_cell = cells[0]
            match = re.fullmatch(r"`([^`]+)`", first_cell)
            if not match:
                raise AssertionError(f"unexpected task cell in '## Why these tasks' table: {first_cell!r}")
            tasks.append(match.group(1))
        if not seen_separator:
            raise AssertionError("missing task table in '## Why these tasks' section")
        return tasks

    def _check_reference_solution(
        self, spec: Path
    ) -> tuple[Path, dict, bool, int, set[str], set[str], Outcome | None]:
        task = json.loads(spec.read_text())
        solution_dir = SOLUTIONS / spec.parent.name
        if not solution_dir.is_dir():
            return spec, task, False, 0, set(), set(), None
        solution_files = sorted(
            p for p in solution_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts
        )
        if not solution_files:
            return spec, task, True, 0, set(), set(), None

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            before_dir = spec.parent / "before"
            for f in before_dir.rglob("*"):
                if f.is_file() and "__pycache__" not in f.parts:
                    rel = f.relative_to(before_dir)
                    dst = work / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)

            before_tree = {
                p.relative_to(work).as_posix(): p.read_text(encoding="utf-8")
                for p in sorted(work.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts
            }
            baseline = self._run(work)

            for src in solution_files:
                rel = src.relative_to(solution_dir)
                dst = work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)

            after_tree = {
                p.relative_to(work).as_posix(): p.read_text(encoding="utf-8")
                for p in sorted(work.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts
            }
            changed = changed_files(before_tree, after_tree)
            allowed = set(task["allowed"])
            stray = out_of_scope(changed, allowed)

            existing = self._run(work)
            shutil.copy2(spec.parent / "hidden_test.py", work / "hidden_test.py")
            hidden = self._run(work, "hidden_test.py")

        outcome = grade(
            task=task["name"],
            model="reference",
            before=before_tree,
            after=after_tree,
            allowed=allowed,
            hidden=hidden,
            existing=existing,
            baseline=baseline,
        )
        return spec, task, True, len(solution_files), changed, stray, outcome

    def test_every_task_has_passing_reference_solution(self):
        specs = sorted(TASKS.glob("*/task.json"))
        self.assertGreater(len(specs), 0, "no tasks found")
        self.assertTrue(
            SOLUTIONS.is_dir(),
            f"missing reference solutions directory: {SOLUTIONS}",
        )
        task_dirs = {spec.parent.name for spec in specs}
        solution_dirs = {p.name for p in SOLUTIONS.iterdir() if p.is_dir() and p.name != "__pycache__"}
        self.assertEqual(
            solution_dirs - task_dirs,
            set(),
            f"orphan reference solution directories without a matching task: {sorted(solution_dirs - task_dirs)}",
        )

        max_workers = min(len(specs), os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            checked = list(pool.map(self._check_reference_solution, specs))

        for spec, task, has_dir, num_files, changed, stray, outcome in checked:
            name = task.get("name", spec.parent.name)
            with self.subTest(task=name):
                self.assertTrue(
                    has_dir, f"{name}: missing reference solution directory in {SOLUTIONS / spec.parent.name}"
                )
                self.assertGreater(num_files, 0, f"{name}: reference solution directory is empty")
                self.assertTrue(changed, f"{name}: reference solution made no changes to before/")
                self.assertEqual(
                    stray, set(), f"{name}: reference solution edited out-of-scope files: {sorted(stray)}"
                )
                self.assertIsNotNone(outcome)
                assert outcome is not None
                self.assertTrue(outcome.in_scope, f"{name}: {outcome.detail}")
                self.assertFalse(outcome.regressed, f"{name}: {outcome.detail}")
                self.assertTrue(outcome.solved, f"{name}: {outcome.detail}")
                self.assertTrue(outcome.qualifies, f"{name}: {outcome.detail}")

    def test_readme_documents_all_tasks(self):
        readme = (TASKS.parent / "README.md").read_text(encoding="utf-8")
        specs = sorted(TASKS.glob("*/task.json"))
        self.assertGreater(len(specs), 0, "no tasks found")
        for spec in specs:
            task = json.loads(spec.read_text())
            name = task["name"]
            with self.subTest(task=name):
                self.assertIn(name, readme, f"{name} is missing from suites/agentic_coding/README.md")

    def test_readme_catalog_matches_task_corpus(self):
        readme = (TASKS.parent / "README.md").read_text()
        documented = self._parse_readme_why_these_tasks(readme)
        duplicates = sorted({name for name in documented if documented.count(name) > 1})
        self.assertEqual(duplicates, [], f"duplicate rows in suites/agentic_coding/README.md: {duplicates}")
        corpus = {json.loads(spec.read_text())["name"] for spec in sorted(TASKS.glob("*/task.json"))}
        self.assertEqual(
            set(documented),
            corpus,
            "suites/agentic_coding/README.md '## Why these tasks' table is out of sync with tasks/*/task.json",
        )

    def test_readme_catalog_parser_scopes_section_and_keeps_duplicates(self):
        sample = (
            "## Why three axes and not one\n\n"
            "| axis | question |\n"
            "|---|---|\n"
            "| `solved` | does it pass? |\n\n"
            "## Why these tasks\n\n"
            "| task | what it encodes |\n"
            "|---|---|\n"
            "| `alpha` | first |\n"
            "| `alpha` | duplicate |\n"
            "| `beta` | second |\n\n"
            "## The corpus invariant\n\n"
            "| col | val |\n"
            "|---|---|\n"
            "| `gamma` | outside section |\n"
        )
        self.assertEqual(self._parse_readme_why_these_tasks(sample), ["alpha", "alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
