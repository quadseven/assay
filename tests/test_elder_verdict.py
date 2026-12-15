"""Unit tests for the shared Elder check-run degradation classifier."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import elder_verdict
import pytest

_MODULE_PATH = Path(__file__).resolve().parent.parent / "tools" / "elder_verdict.py"


@pytest.mark.parametrize(
    "title",
    [
        "WARN Grug eyes clouded (all_failed)",
        "WARN Grug eyes clouded (no_diff)",
        "WARN Grug eyes clouded (parse_failed)",
        "WARN Elder review coverage partial",
        "Living Hunt e84f714a..8cc45b2e - WARN Grug eyes clouded (no_diff)",
        "Living Hunt 55ceb92d..495fb2df - WARN Grug eyes clouded (no_diff)",
        "Living Hunt 7491e36c..963ab9eb - WARN Grug eyes clouded (no_diff)",
        "Living Hunt 01711f93..c3606586 - WARN Grug eyes clouded (parse_failed)",
        "Living Hunt 12b93e5c..34cfbe51 - WARN Elder review coverage partial",
        "Living Hunt 8718a93d..4865950b - WARN Elder review coverage partial",
        "Living Hunt 3dc608cd..5720ab89 - WARN Elder review coverage partial",
        "Degraded review (timeout): not a verdict",
        "Degraded review (all_failed): not a verdict",
        "Living Hunt 7491e36c..963ab9eb - Degraded review (timeout): not a verdict",
        "  warn grug eyes clouded (parse_failed)  ",
        "living hunt 1234abcd..5678efab - warn elder review coverage partial",
    ],
)
def test_degraded_titles_are_classified_as_degraded(title: str):
    assert elder_verdict.is_degraded_title(title) is True


@pytest.mark.parametrize(
    "title",
    [
        None,
        "",
        "   ",
        "Elder clear - no markings",
        "Elder clear - no markings (deep append)",
        "Elder clear - weak markings held back",
        "Elder markings - 0 blocking, 1 total",
        "Elder: 1 earlier finding(s) still open (0 high/critical)",
        "Living Hunt f6a97638..70d71031 - Elder markings - 0 blocking, 1 total; 6 earlier finding(s) still open (0 high/critical)",
        "Living Hunt 0376806d..ce294090 - Elder clear - no markings",
        "\U0001faa8 Grug found 4 omens (from the Cave)",
        "Unclear diff - 2 warnings",
        "Elder left 2 markings",
    ],
)
def test_non_degraded_titles_are_not_classified_as_degraded(title: str | None):
    assert elder_verdict.is_degraded_title(title) is False


def test_elder_verdict_uses_only_stdlib_and_zero_io():
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"), filename=str(_MODULE_PATH))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names
    assert imported.isdisjoint({"os", "pathlib", "io", "subprocess", "urllib", "http", "socket"})
