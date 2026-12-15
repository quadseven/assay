"""Tests for the promptfoo grading assertion.

`get_assert` is the scoring rule the whole leaderboard rests on: it decides
what "within tolerance" means and what fraction of axes a cell scored. It is
pure (no IO, no model call), so it can and should be pinned exactly.
"""

from __future__ import annotations

import math

import pytest
from nutribench_core import (
    AXES,
    RunMetrics,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    parse_axis_value,
    strip_fences,
    strip_thought_blocks,
)
from nutribench_judge import _parse_json, _within_tol, get_assert

CTX = {
    "vars": {
        "expected_energy": 400.0,
        "expected_protein": 20.0,
        "expected_carb": 50.0,
        "expected_fat": 10.0,
    }
}


def test_all_axes_exact_passes_with_score_one():
    out = '{"energy": 400, "protein": 20, "carb": 50, "fat": 10}'
    r = get_assert(out, CTX)
    assert r["pass"] is True
    assert r["score"] == 1.0


def test_partial_pass_scores_fraction_and_does_not_pass():
    # energy + protein inside +/-20%, carb + fat far outside.
    out = '{"energy": 420, "protein": 19, "carb": 5, "fat": 90}'
    r = get_assert(out, CTX)
    assert r["pass"] is False
    assert r["score"] == pytest.approx(0.5)


def test_tolerance_boundaries_are_inclusive():
    # The band is exactly +/-20% and both edges count as passing. A leaderboard
    # moves if this quietly becomes exclusive.
    assert _within_tol(100.0, 80.0) is True
    assert _within_tol(100.0, 120.0) is True
    assert _within_tol(100.0, 79.99) is False
    assert _within_tol(100.0, 120.01) is False


def test_zero_ground_truth_allows_small_absolute_slack():
    # "a glass of water" rows have 0 fat; a relative band is undefined there,
    # so the rule falls back to an absolute 5-unit slack.
    assert _within_tol(0.0, 5.0) is True
    assert _within_tol(0.0, 5.1) is False


def test_unparseable_output_fails_closed_and_reports_why():
    r = get_assert("I am not JSON at all", CTX)
    assert r["pass"] is False
    assert r["score"] == 0.0
    assert r["reason"].startswith("parse_fail")


def test_markdown_fenced_json_is_recovered():
    # Chat models routinely wrap JSON in a fence; grading it as a parse
    # failure would understate every non-JSON-mode provider.
    out = '```json\n{"energy": 400, "protein": 20, "carb": 50, "fat": 10}\n```'
    assert get_assert(out, CTX)["pass"] is True


def test_json_embedded_in_prose_is_recovered():
    out = 'Sure! Here you go: {"energy": 400, "protein": 20, "carb": 50, "fat": 10} Hope that helps.'
    assert _parse_json(out) is not None


def test_missing_axis_counts_as_zero_not_as_an_error():
    out = '{"energy": 400, "protein": 20, "carb": 50}'
    r = get_assert(out, CTX)
    assert r["pass"] is False
    assert r["score"] == pytest.approx(0.75)


def test_non_numeric_axis_value_counts_as_zero():
    out = '{"energy": 400, "protein": "twenty", "carb": 50, "fat": 10}'
    r = get_assert(out, CTX)
    assert r["score"] == pytest.approx(0.75)


def test_reason_is_ascii():
    # The grading reason is written into every archived result JSON and into
    # the promptfoo HTML report. Keep it ASCII.
    r = get_assert('{"energy": 400, "protein": 1, "carb": 50, "fat": 10}', CTX)
    r["reason"].encode("ascii")


def test_zero_ground_truth_rejects_negative_predictions():
    assert _within_tol(0.0, 0.0) is True
    assert _within_tol(0.0, 2.5) is True
    assert _within_tol(0.0, 5.0) is True
    assert _within_tol(0.0, -0.01) is False
    assert _within_tol(0.0, -5.0) is False
    assert _within_tol(0.0, float("nan")) is False
    assert _within_tol(0.0, float("inf")) is False
    assert _within_tol(0.0, float("-inf")) is False

    zero_ctx = {
        "vars": {
            "expected_energy": 0.0,
            "expected_protein": 0.0,
            "expected_carb": 0.0,
            "expected_fat": 0.0,
        }
    }
    r = get_assert('{"energy": -5.0, "protein": 0.0, "carb": 5.0, "fat": -0.01}', zero_ctx)
    assert r["pass"] is False
    assert r["score"] == pytest.approx(0.5)
    assert "e=X(-5vs0)" in r["reason"]
    assert "f=X(-0vs0)" in r["reason"]


@pytest.mark.parametrize(
    ("raw_json", "expected_token"),
    [
        ('{"energy": 400, "protein": 20, "carb": 50}', "f=X(N/Avs0)"),
        ('{"energy": 400, "protein": 20, "carb": 50, "fat": null}', "f=X(N/Avs0)"),
        ('{"energy": 400, "protein": 20, "carb": 50, "fat": "0"}', "f=X(N/Avs0)"),
        ('{"energy": 400, "protein": 20, "carb": 50, "fat": true}', "f=X(N/Avs0)"),
        ('{"energy": 400, "protein": 20, "carb": 50, "fat": false}', "f=X(N/Avs0)"),
        ('{"energy": 400, "protein": 20, "carb": 50, "fat": NaN}', "f=X(N/Avs0)"),
        ('{"energy": 400, "protein": 20, "carb": 50, "fat": Infinity}', "f=X(N/Avs0)"),
        ('{"energy": 400, "protein": 20, "carb": 50, "fat": -Infinity}', "f=X(N/Avs0)"),
    ],
)
def test_invalid_axis_values_fail_even_at_zero_ground_truth_and_format_as_na(raw_json, expected_token):
    zero_fat_ctx = {
        "vars": {
            "expected_energy": 400.0,
            "expected_protein": 20.0,
            "expected_carb": 50.0,
            "expected_fat": 0.0,
        }
    }
    r = get_assert(raw_json, zero_fat_ctx)
    assert r["pass"] is False
    assert r["score"] == pytest.approx(0.75)
    assert expected_token in r["reason"]
    r["reason"].encode("ascii")


def test_parse_axis_value_and_format_axis_value():
    assert parse_axis_value(0) == 0.0
    assert parse_axis_value(12.5) == 12.5
    for bad in (None, True, False, "10", [], {}, float("nan"), float("inf"), float("-inf")):
        assert parse_axis_value(bad) is None
        assert format_axis_value(bad) == "N/A"
    assert format_axis_value(12.4) == "12"
    assert format_axis_value(12.4, ".1f") == "12.4"


@pytest.mark.parametrize(
    "text",
    [
        '{"energy": 400, "protein": 20, "carb": 50, "fat": 10}',
        "plain meal summary with no fences",
        "pipes | stay | intact",
        "angle brackets <100 and >50 stay intact",
        "single `backtick` and double ``backticks`` stay intact",
        '<thinking>not a thought tag</thinking> {"energy": 400}',
        "<div>non-thought html</div>",
    ],
)
def test_strip_fences_leaves_plain_text_and_json_unchanged(text):
    assert strip_fences(text) == text


@pytest.mark.parametrize(
    "text",
    [
        '{"energy": 400, "protein": 20, "carb": 50, "fat": 10}',
        "plain meal summary with no tags",
        "pipes | stay | intact",
        "angle brackets <100 and >50 stay intact",
        "single `backtick` and double ``backticks`` stay intact",
        '<thinking>non-thought tag</thinking> {"energy": 400}',
        "<note>keep me</note>",
    ],
)
def test_strip_thought_blocks_leaves_plain_text_and_json_unchanged(text):
    assert strip_thought_blocks(text) == text


def test_thought_blocks_and_fences_stripped_during_parse():
    out = '<thought>estimate 400 kcal</thought>\n```json\n{"energy": 400, "protein": 20, "carb": 50, "fat": 10}\n```'
    r = get_assert(out, CTX)
    assert r["pass"] is True
    assert r["score"] == 1.0


def test_run_metrics_uses_total_rows_denominator_and_finite_errors():
    expected = {"energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
    metrics = RunMetrics()

    # 8 parse failures + 2 passing rows => 20.0% pass rate on every axis.
    for _ in range(8):
        metrics.record_parse_failure(latency_s=1.0)
    for _ in range(2):
        grade = grade_row(expected, {"energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0})
        metrics.record_row(grade, latency_s=2.0)

    assert metrics.total_rows == 10
    assert metrics.parsed_rows == 2
    assert metrics.parse_rate == pytest.approx(0.2)
    for axis in AXES:
        assert metrics.axis_pass_rate(axis) == pytest.approx(0.2)
        assert metrics.axis_mae(axis) == pytest.approx(0.0)
        assert metrics.axis_mape(axis) == pytest.approx(0.0)
    assert metrics.mean_latency == pytest.approx(1.2)
    assert metrics.p95_latency == pytest.approx(2.0)

    summary = "\n".join(format_axis_summary_lines(metrics))
    assert "energy     20.0%   MAE=0.0   MAPE=0.0%" in summary


def test_run_metrics_excludes_non_finite_predictions_from_mae_and_mape():
    expected = {"energy": 100.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
    metrics = RunMetrics()

    # Row 1: valid numeric predictions (energy error = 10 -> 10% MAPE).
    metrics.record_row(
        grade_row(expected, {"energy": 110.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}),
        latency_s=1.0,
    )
    # Row 2: NaN, Infinity, null, and string should fail axes and never poison MAE/MAPE.
    metrics.record_row(
        grade_row(
            expected,
            {"energy": float("nan"), "protein": float("inf"), "carb": None, "fat": "bad"},
        ),
        latency_s=3.0,
    )

    assert metrics.total_rows == 2
    assert metrics.axis_pass_rate("energy") == pytest.approx(0.5)
    assert math.isfinite(metrics.axis_mae("energy"))
    assert math.isfinite(metrics.axis_mape("energy"))
    assert metrics.axis_mae("energy") == pytest.approx(10.0)
    assert metrics.axis_mape("energy") == pytest.approx(0.10)
    assert metrics.axis_mae("protein") == pytest.approx(0.0)
    assert metrics.axis_mape("protein") == pytest.approx(0.0)
