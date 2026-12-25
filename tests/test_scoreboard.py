"""The published scoreboard must match the suites' measurements.

Without this the table is a claim about whenever someone last edited it by
hand. With it, a suite that records a measurement and forgets the README fails
the build instead of shipping a stale answer to "which model should do X".
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


REQUIRED_MEASUREMENT_FIELDS = ("model", "where", "value", "measured", "caveat")


def _missing_measurement_fields(measurement: dict) -> list[str]:
    """Return required field names missing or blank in a column-suite measurement."""
    missing: list[str] = []
    for key in REQUIRED_MEASUREMENT_FIELDS:
        value = measurement.get(key)
        if not isinstance(value, str) or not value.strip():
            missing.append(key)
    return missing


def _load(f: Path) -> dict:
    """Read a published scoreboard, failing with its path when it is not JSON.

    Not a swallow: a torn or empty file still fails every test that reads it,
    but the failure names the file instead of a bare JSONDecodeError.
    """
    try:
        return json.loads(f.read_text())
    except json.JSONDecodeError as e:
        raise AssertionError(f"{f.relative_to(ROOT)} is not valid JSON: {e}") from e


class TestScoreboardIsCurrent(unittest.TestCase):
    def test_readme_matches_the_generator(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "scoreboard.py"), "--check"],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class TestLoadNamesTheBrokenFile(unittest.TestCase):
    def test_a_torn_scoreboard_fails_naming_its_path(self):
        import tempfile

        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            f = Path(d) / "scoreboard.json"
            f.write_text('{"suite": ')
            with self.assertRaises(AssertionError) as cm:
                _load(f)
            self.assertIn(str(f.relative_to(ROOT)), str(cm.exception))


class TestMeasurementsAreReadable(unittest.TestCase):
    """Every published number carries what a reader needs to judge it a month
    later. A number without its date and caveat is how "3x faster" became a
    recommendation that measured 4x SLOWER on the work that actually mattered.
    """

    def _files(self):
        # A suite that publishes its own table (loom_lanes) has rows, not
        # per-model measurements; its own test checks its date and caveat.
        # A malformed scoreboard must fail loudly, naming the file (see
        # _load). unittest still runs the other test methods, so skipping or
        # swallowing JSON errors here would only hide a broken measurement.
        files = [f for f in sorted(ROOT.glob("suites/*/results/scoreboard.json")) if "table" not in _load(f)]
        self.assertGreater(len(files), 0, "no published measurements found")
        return files

    def test_every_suite_declares_its_column_and_what_it_means(self):
        for f in self._files():
            d = _load(f)
            with self.subTest(suite=f.parent.parent.name):
                for key in ("suite", "column", "note", "measurements"):
                    self.assertIn(key, d)
                self.assertTrue(d["note"].strip(), "an unexplained column is unreadable")

    def test_every_measurement_carries_model_where_value_and_date(self):
        for f in self._files():
            for m in _load(f)["measurements"]:
                with self.subTest(model=m.get("model")):
                    missing = _missing_measurement_fields(m)
                    self.assertEqual(missing, [], f"missing or blank required field(s): {', '.join(missing)}")

    def test_missing_or_blank_caveat_fails_validation(self):
        base = {
            "model": "model-a",
            "where": "local, Ollama",
            "value": "3/3",
            "measured": "2026-09-02",
        }
        cases = [
            ("omitted", dict(base)),
            ("empty", {**base, "caveat": ""}),
            ("whitespace", {**base, "caveat": "   \t\n"}),
            ("none", {**base, "caveat": None}),
        ]
        for label, measurement in cases:
            with self.subTest(case=label):
                self.assertIn("caveat", _missing_measurement_fields(measurement))

        valid = {**base, "caveat": "single node, warm decode"}
        self.assertEqual(_missing_measurement_fields(valid), [])

    def test_a_void_run_never_publishes_the_number_it_produced(self):
        """Two rows shipped as 0/6 and 3/6 with 'not a measurement of the
        model' only in a caveat the README does not render. A void row must
        say why, and its value must be the word, never a score."""
        for f in self._files():
            for m in _load(f)["measurements"]:
                if m.get("void") or m.get("value") == "void":
                    with self.subTest(model=m.get("model")):
                        self.assertTrue(
                            str(m.get("void", "")).strip(), "a void row must name what was measured instead"
                        )
                        self.assertEqual(m.get("value"), "void", "a void row's value must not be a score")
                        self.assertNotIn("detail", m, "a void row has no timing to publish either")
        sys.path.insert(0, str(ROOT / "tools"))
        import scoreboard

        rendered = scoreboard.render(
            [
                {
                    "column": "C",
                    "note": "n",
                    "measurements": [
                        {
                            "model": "m",
                            "where": "w",
                            "value": "void",
                            "void": "server never loaded it",
                            "measured": "2026-09-02",
                        }
                    ],
                }
            ]
        )
        row = next(line for line in rendered.splitlines() if line.startswith("| `m`"))
        self.assertIn("void: server never loaded it", row)

    def test_a_caveat_that_names_a_corpus_size_agrees_with_the_corpus_hash(self):
        """A row was re-worded as "the six-task corpus" while keeping the
        five-task corpus hash (Codex, assay#6 round 11). The hash is the
        provenance; prose about it must agree. Known hashes: the corpus in
        the tree now, and the one before vacuous_pass was added."""
        sys.path.insert(0, str(ROOT / "suites" / "agentic_coding"))
        import runner

        known = {
            "a3e597c9973edced": 5,
            runner.corpus_fingerprint(): len(list(runner.TASKS.glob("*/task.json"))),
        }
        words = {"four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        for f in self._files():
            for m in _load(f)["measurements"]:
                corpus = m.get("corpus")
                if corpus not in known:
                    continue
                with self.subTest(model=m.get("model")):
                    for word in re.findall(r"\b(\w+)-task corpus", m.get("caveat", ""), re.I):
                        self.assertEqual(
                            words[word.lower()],
                            known[corpus],
                            f"caveat says a {word}-task corpus; hash {corpus} is the {known[corpus]}-task one",
                        )

    def test_a_model_is_one_row_however_many_ways_it_was_reached(self):
        """Keying the table on (model, where) split one model into two rows
        with half its results each, which reads as two different models."""
        sys.path.insert(0, str(ROOT / "tools"))
        import scoreboard

        table = scoreboard.render(scoreboard.load_suites())
        models = [line.split("|")[1].strip() for line in table.splitlines() if line.startswith("| `")]
        self.assertEqual(len(models), len(set(models)), f"duplicate model rows: {models}")


class TestScoreboardGuards(unittest.TestCase):
    """Fail-closed guards against duplicate models, duplicate columns, unknown
    table suites, and conflicting CLI flags."""

    def _scoreboard(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import scoreboard

        return scoreboard

    def test_render_rejects_same_date_duplicate_model_in_suite(self):
        scoreboard = self._scoreboard()
        suites = [
            {
                "column": "Coding",
                "note": "coding tasks",
                "measurements": [
                    {"model": "model-a", "where": "host-a", "value": "5/6", "measured": "2026-09-02"},
                    {"model": "model-a", "where": "host-b", "value": "6/6", "measured": "2026-09-02"},
                ],
            }
        ]
        with self.assertRaisesRegex(ValueError, "duplicate model"):
            scoreboard.render(suites)

    def test_render_rejects_out_of_order_duplicate_model_in_suite(self):
        scoreboard = self._scoreboard()
        suites = [
            {
                "column": "Coding",
                "note": "coding tasks",
                "measurements": [
                    {"model": "model-a", "where": "host-a", "value": "6/6", "measured": "2026-09-26"},
                    {"model": "model-a", "where": "host-b", "value": "5/6", "measured": "2026-09-20"},
                ],
            }
        ]
        with self.assertRaisesRegex(ValueError, "duplicate model"):
            scoreboard.render(suites)

    def test_render_allows_chronological_remeasurement_in_suite(self):
        scoreboard = self._scoreboard()
        suites = [
            {
                "column": "Coding",
                "note": "coding tasks",
                "measurements": [
                    {"model": "model-a", "where": "host-a", "value": "5/6", "measured": "2026-09-20"},
                    {"model": "model-a", "where": "host-a", "value": "6/6", "measured": "2026-09-26"},
                ],
            }
        ]
        rendered = scoreboard.render(suites)
        row = next(line for line in rendered.splitlines() if line.startswith("| `model-a`"))
        self.assertIn("6/6", row)

    def test_render_rejects_duplicate_column_across_suites(self):
        scoreboard = self._scoreboard()
        suites = [
            {
                "column": "Coding",
                "note": "suite one",
                "measurements": [
                    {"model": "model-a", "where": "host-a", "value": "5/6", "measured": "2026-09-02"},
                ],
            },
            {
                "column": "Coding",
                "note": "suite two",
                "measurements": [
                    {"model": "model-b", "where": "host-a", "value": "4/6", "measured": "2026-09-02"},
                ],
            },
        ]
        with self.assertRaisesRegex(ValueError, "duplicate scoreboard column"):
            scoreboard.render(suites)

    def test_main_rejects_unknown_table_suite_with_clear_error(self):
        scoreboard = self._scoreboard()
        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["scoreboard.py", "--check"]),
            mock.patch.object(scoreboard, "load_tables", return_value=[{"suite": "mystery_table"}]),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = scoreboard.main()

        self.assertNotEqual(0, code)
        self.assertIn("mystery_table", err.getvalue())

    def test_main_rejects_check_and_write_together_before_touching_readme(self):
        scoreboard = self._scoreboard()
        err = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["scoreboard.py", "--check", "--write"]),
            mock.patch.object(Path, "write_text") as write_text,
            redirect_stdout(io.StringIO()),
            redirect_stderr(err),
        ):
            with self.assertRaises(SystemExit) as stop:
                scoreboard.main()

        self.assertNotEqual(0, stop.exception.code)
        self.assertIn("not allowed with argument", err.getvalue())
        write_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
