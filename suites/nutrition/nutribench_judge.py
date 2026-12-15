"""Promptfoo Python assertion for NutriBench.

Promptfoo invokes `get_assert(output, context)` once per (provider,
test-case) cell after the provider returns. Returns either a bool, a
{pass, score, reason} dict, or a list of GradingResults.

Pass criterion: predicted JSON parses + each axis within +/-20% of the
expected ground truth (read from `context.vars.expected_*`).

Score: fraction of axes passing in [0.0, 1.0]. Lets promptfoo aggregate
into per-provider mean score for the leaderboard.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Sibling modules in this suite are imported by bare name, so the
# suite directory has to be importable when loaded directly by promptfoo.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    TOLERANCE,
    format_axis_value,
    grade_row,
    parse_json,
    within_tolerance,
)

TOL = TOLERANCE
_parse_json = parse_json
_within_tol = within_tolerance


def get_assert(output: str, context: dict) -> dict:
    """Promptfoo Python-assertion entrypoint."""
    vars_ = (context or {}).get("vars") or {}
    expected = {axis: float(vars_[f"expected_{axis}"]) for axis in AXES}

    parsed = _parse_json(output)
    if parsed is None or not isinstance(parsed, dict):
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"parse_fail: {(output or '')[:80]}",
        }

    row_grade = grade_row(expected, parsed, tol=TOL)
    detail = [
        f"{axis[0]}={'ok' if row_grade.axes[axis].passed else 'X'}({format_axis_value(row_grade.axes[axis].predicted)}vs{row_grade.axes[axis].actual:.0f})"
        for axis in AXES
    ]

    # We treat 4/4 as pass; partial scores still count toward leaderboard.
    return {
        "pass": row_grade.passed,
        "score": row_grade.score,
        "reason": " ".join(detail),
    }
