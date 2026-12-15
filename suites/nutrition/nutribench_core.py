"""Shared pure-stdlib grading, parsing, and metrics core for NutriBench.

This module owns the canonical JSON extraction, axis validation, tolerance
grading, and run-level metric aggregation shared across the Promptfoo judge
and standalone NutriBench runners. It performs no I/O and has no third-party
dependencies.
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


@dataclass
class RunMetrics:
    """Aggregate pass rates, finite-only errors, and latencies across a run.

    Per-axis pass rates always use total rows `total_rows` as the denominator
    so parse failures count as failures rather than being silently excluded.
    """

    total_rows: int = 0
    parsed_rows: int = 0
    pass_counts: dict[str, int] = field(default_factory=lambda: {axis: 0 for axis in AXES})
    abs_errors: dict[str, list[float]] = field(default_factory=lambda: {axis: [] for axis in AXES})
    rel_errors: dict[str, list[float]] = field(default_factory=lambda: {axis: [] for axis in AXES})
    latencies: list[float] = field(default_factory=list)

    def record_parse_failure(self, latency_s: float | None = None) -> None:
        """Record an unparseable model output against total row count."""
        self.total_rows += 1
        if latency_s is not None and not isinstance(latency_s, bool) and math.isfinite(latency_s):
            self.latencies.append(float(latency_s))

    def record_row(self, grade: RowGrade, latency_s: float | None = None) -> None:
        """Record a graded parsed row and its finite error metrics."""
        self.total_rows += 1
        self.parsed_rows += 1
        if latency_s is not None and not isinstance(latency_s, bool) and math.isfinite(latency_s):
            self.latencies.append(float(latency_s))
        for axis in AXES:
            res = grade.axes[axis]
            if res.passed:
                self.pass_counts[axis] += 1
            if res.abs_error is not None and math.isfinite(res.abs_error):
                self.abs_errors[axis].append(res.abs_error)
            if res.rel_error is not None and math.isfinite(res.rel_error):
                self.rel_errors[axis].append(res.rel_error)

    @property
    def parse_rate(self) -> float:
        """Fraction of total rows that parsed as a JSON object."""
        if self.total_rows <= 0:
            return 0.0
        return self.parsed_rows / self.total_rows

    def axis_pass_rate(self, axis: str) -> float:
        """Fraction of total rows passing on `axis` (denominator = total_rows)."""
        if self.total_rows <= 0:
            return 0.0
        return self.pass_counts[axis] / self.total_rows

    def axis_mae(self, axis: str) -> float | None:
        """Mean absolute error over finite values for `axis`, or None if empty."""
        vals = [v for v in self.abs_errors[axis] if math.isfinite(v)]
        if not vals:
            return None
        return sum(vals) / len(vals)

    def axis_mape(self, axis: str) -> float | None:
        """Mean absolute percentage error (fraction) over finite values, or None."""
        vals = [v for v in self.rel_errors[axis] if math.isfinite(v)]
        if not vals:
            return None
        return sum(vals) / len(vals)

    @property
    def mean_latency(self) -> float | None:
        """Mean request latency in seconds, or None if no latencies recorded."""
        if not self.latencies:
            return None
        return sum(self.latencies) / len(self.latencies)

    @property
    def p95_latency(self) -> float | None:
        """95th-percentile request latency in seconds, or None if empty."""
        if not self.latencies:
            return None
        ordered = sorted(self.latencies)
        idx = min(int(0.95 * len(ordered)), len(ordered) - 1)
        return ordered[idx]


def format_axis_summary_lines(metrics: RunMetrics, *, tol: float = TOLERANCE) -> list[str]:
    """Format per-axis pass rate, MAE, and MAPE summary lines."""
    if metrics.total_rows <= 0:
        return []
    lines = [f"  pass rate by axis (within +/-{int(tol * 100)}% of ground truth):"]
    for axis in AXES:
        pass_pct = 100.0 * metrics.axis_pass_rate(axis)
        mae = metrics.axis_mae(axis)
        mape = metrics.axis_mape(axis)
        mae_str = f"{mae:.1f}" if mae is not None else "N/A"
        mape_str = f"{100.0 * mape:.1f}%" if mape is not None else "N/A"
        lines.append(f"    {axis:8s}  {pass_pct:5.1f}%   MAE={mae_str}   MAPE={mape_str}")
    return lines
