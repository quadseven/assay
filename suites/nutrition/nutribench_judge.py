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
    expected = {
        "energy": float(vars_["expected_energy"]),
        "protein": float(vars_["expected_protein"]),
        "carb": float(vars_["expected_carb"]),
        "fat": float(vars_["expected_fat"]),
    }

    parsed = _parse_json(output)
    grade = grade_row(expected, parsed)
    if not grade.parsed:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"parse_fail: {(output or '')[:80]}",
        }

    detail = []
    for axis in AXES:
        axis_grade = grade.axes[axis]
        pred_str = format_axis_value(axis_grade.predicted, ".0f")
        detail.append(f"{axis[0]}={'ok' if axis_grade.passed else 'X'}({pred_str}vs{axis_grade.actual:.0f})")

    # We treat 4/4 as pass; partial scores still count toward leaderboard.
    return {
        "pass": grade.passed,
        "score": grade.score,
        "reason": " ".join(detail),
    }
