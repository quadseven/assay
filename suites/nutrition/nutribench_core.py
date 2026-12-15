"""Shared pure-stdlib grading and parsing core for NutriBench.

This module owns the canonical JSON extraction, axis validation, and tolerance
grading shared across the Promptfoo judge and standalone NutriBench runners.
It performs no I/O and has no third-party dependencies.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

# Pass criterion: predicted value within +/-20% of ground truth.
TOLERANCE: float = 0.20
AXES: tuple[str, ...] = ("energy", "protein", "carb", "fat")

_THOUGHT_BLOCK_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}")


def strip_fences(text: str) -> str:
    """Strip outer markdown code fences when present; leave other text unchanged."""
    if not text:
        return ""
    s = text.strip()
    if not s.startswith("```"):
        return text
    s = s.split("\n", 1)[-1] if "\n" in s else s[3:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def strip_thought_blocks(text: str) -> str:
    """Remove `<thought>...</thought>` reasoning blocks; leave other text unchanged."""
    if not text or "<thought>" not in text:
        return text or ""
    cleaned = _THOUGHT_BLOCK_RE.sub("", text)
    if cleaned == text:
        return text
    return cleaned.strip()


def parse_json(text: str) -> dict | None:
    """Tolerant JSON dict parser that strips thought blocks and markdown fences."""
    s = strip_fences(strip_thought_blocks(text or "")).strip()
    if not s:
        return None
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        match = _JSON_OBJECT_RE.search(s)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def parse_axis_value(raw: object) -> float | None:
    """Return a finite float for numeric axis values; None for invalid inputs.

    Rejects missing/None, booleans, strings, non-numeric types, NaN, and
    +/-Infinity.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if not math.isfinite(value):
        return None
    return value


def within_tolerance(actual: float, predicted: float, tol: float = TOLERANCE) -> bool:
    """Check whether `predicted` is within +/-`tol` of `actual`.

    Rejects non-finite values. When `actual <= 0` (for example zero-fat rows),
    requires `0.0 <= predicted <= 5.0` so negative predictions fail.
    """
    if isinstance(actual, bool) or isinstance(predicted, bool) or isinstance(tol, bool):
        return False
    if not (math.isfinite(actual) and math.isfinite(predicted) and math.isfinite(tol)):
        return False
    if actual <= 0:
        return 0.0 <= predicted <= 5.0
    return actual * (1 - tol) <= predicted <= actual * (1 + tol)


def format_axis_value(value: float | None, fmt: str = ".0f") -> str:
    """Format a finite axis value, or return 'N/A' for None/non-finite inputs."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    numeric = float(value)
    if not math.isfinite(numeric):
        return "N/A"
    return format(numeric, fmt)


@dataclass(frozen=True)
class AxisGrade:
    """Grading outcome for a single nutrition axis."""

    axis: str
    actual: float
    predicted: float | None
    passed: bool
    abs_error: float | None
    rel_error: float | None


@dataclass(frozen=True)
class RowGrade:
    """Grading outcome across all four NutriBench axes for one row."""

    axes: dict[str, AxisGrade]
    score: float
    passed: bool


def grade_row(
    expected: Mapping[str, float],
    parsed: Mapping[str, object] | None,
    *,
    tol: float = TOLERANCE,
) -> RowGrade:
    """Grade all four nutrition axes for a single parsed model output."""
    grades: dict[str, AxisGrade] = {}
    for axis in AXES:
        actual = float(expected[axis])
        predicted = parse_axis_value(parsed.get(axis)) if isinstance(parsed, Mapping) else None
        if predicted is None or not math.isfinite(actual):
            grades[axis] = AxisGrade(
                axis=axis,
                actual=actual,
                predicted=predicted,
                passed=False,
                abs_error=None,
                rel_error=None,
            )
            continue
        passed = within_tolerance(actual, predicted, tol=tol)
        raw_abs = abs(predicted - actual)
        abs_error = raw_abs if math.isfinite(raw_abs) else None
        raw_rel = (raw_abs / actual) if (abs_error is not None and actual > 0) else None
        rel_error = raw_rel if (raw_rel is not None and math.isfinite(raw_rel)) else None
        grades[axis] = AxisGrade(
            axis=axis,
            actual=actual,
            predicted=predicted,
            passed=passed,
            abs_error=abs_error,
            rel_error=rel_error,
        )

    passed_axes = sum(1 for res in grades.values() if res.passed)
    return RowGrade(
        axes=grades,
        score=passed_axes / float(len(AXES)),
        passed=passed_axes == len(AXES),
    )


def _empty_axis_counts() -> dict[str, int]:
    return {axis: 0 for axis in AXES}


def _empty_axis_errors() -> dict[str, list[float]]:
    return {axis: [] for axis in AXES}


@dataclass
class RunMetrics:
    """Run-level NutriBench metrics aggregated across all evaluated rows."""

    total_rows: int = 0
    parsed_rows: int = 0
    pass_counts: dict[str, int] = field(default_factory=_empty_axis_counts)
    abs_errors: dict[str, list[float]] = field(default_factory=_empty_axis_errors)
    rel_errors: dict[str, list[float]] = field(default_factory=_empty_axis_errors)
    latencies: list[float] = field(default_factory=list)

    def _record_latency(self, elapsed_s: float) -> None:
        if isinstance(elapsed_s, (int, float)) and not isinstance(elapsed_s, bool):
            val = float(elapsed_s)
            if math.isfinite(val):
                self.latencies.append(val)

    def record_parse_failure(self, elapsed_s: float) -> None:
        """Record a row whose model output could not be parsed as JSON."""
        self.total_rows += 1
        self._record_latency(elapsed_s)

    def record_row(self, row_grade: RowGrade, elapsed_s: float) -> None:
        """Record a graded row, keeping only finite error values."""
        self.total_rows += 1
        self.parsed_rows += 1
        self._record_latency(elapsed_s)
        for axis in AXES:
            grade = row_grade.axes[axis]
            if grade.passed:
                self.pass_counts[axis] += 1
            if grade.abs_error is not None and math.isfinite(grade.abs_error):
                self.abs_errors[axis].append(grade.abs_error)
            if grade.rel_error is not None and math.isfinite(grade.rel_error):
                self.rel_errors[axis].append(grade.rel_error)

    def parse_rate(self) -> float:
        """Fraction of total rows that parsed as JSON dicts."""
        return (self.parsed_rows / self.total_rows) if self.total_rows > 0 else 0.0

    def axis_pass_rate(self, axis: str) -> float:
        """Fraction of total rows passing `axis` (parse failures count as failures)."""
        return (self.pass_counts[axis] / self.total_rows) if self.total_rows > 0 else 0.0

    def axis_mae(self, axis: str) -> float:
        """Mean absolute error over finite observations for `axis`."""
        finite = [v for v in self.abs_errors[axis] if math.isfinite(v)]
        return (sum(finite) / len(finite)) if finite else 0.0

    def axis_mape(self, axis: str) -> float:
        """Mean absolute percentage error over finite observations for `axis`."""
        finite = [v for v in self.rel_errors[axis] if math.isfinite(v)]
        return (sum(finite) / len(finite)) if finite else 0.0

    def mean_latency(self) -> float | None:
        """Mean latency in seconds over finite recorded latencies."""
        finite = [v for v in self.latencies if math.isfinite(v)]
        return (sum(finite) / len(finite)) if finite else None

    def p95_latency(self) -> float | None:
        """95th-percentile latency in seconds over finite recorded latencies."""
        finite = sorted(v for v in self.latencies if math.isfinite(v))
        if not finite:
            return None
        idx = min(int(0.95 * len(finite)), len(finite) - 1)
        return finite[idx]


def format_axis_summary_lines(metrics: RunMetrics, *, tol: float = TOLERANCE) -> list[str]:
    """Format the per-axis pass-rate, MAE, and MAPE summary lines."""
    if metrics.total_rows <= 0:
        return []
    lines = [f"  pass rate by axis (within +/-{int(tol * 100)}% of ground truth):"]
    for axis in AXES:
        lines.append(
            f"    {axis:8s}  {100 * metrics.axis_pass_rate(axis):5.1f}%   "
            f"MAE={metrics.axis_mae(axis):.1f}   "
            f"MAPE={100 * metrics.axis_mape(axis):.1f}%"
        )
    return lines
