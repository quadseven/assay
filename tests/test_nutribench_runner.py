"""Tests for the shared scoring helpers and the response schema.

The runners differ only in how they build the prompt; they share the
tolerance rule and the JSON schema below, so a change here moves every
number in the README at once.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import duckdb
import nutribench_judge as judge
import nutribench_runner as runner
import nutribench_runner_cot as cot_runner
import nutribench_runner_rag as rag_runner
import pytest
from nutribench_core import AXES, RunMetrics, format_axis_summary_lines, grade_row
from nutribench_runner import NB_RESPONSE_SCHEMA, within_tolerance


@pytest.mark.parametrize("no_think", [False, True])
def test_base_runner_records_every_frozen_slice_response(monkeypatch, tmp_path, capsys, no_think):
    slice_file = Path(runner.__file__).with_name("eval_prompts_nutribench.csv")
    output = tmp_path / "run.json"
    model = "nemotron-3-nano:30b-a3b-q4_K_M"
    response = '{"energy": 290, "protein": 12.33, "carb": 30, "fat": 5}'
    requests = []

    def generate(url, payload, *, headers=None, timeout):
        requests.append(payload)
        return {"response": response}

    monkeypatch.setattr(runner, "_post_json", generate)
    args = [
        "nutribench_runner.py",
        "--model",
        model,
        "--slice-file",
        str(slice_file),
        "--output",
        str(output),
    ]
    if no_think:
        args.append("--no-think")
    monkeypatch.setattr(sys, "argv", args)

    assert runner.main() == 0
    assert len(requests) == 30
    assert "Meal description:\nFor lunch, I had" in requests[0]["prompt"]
    assert all(request["model"] == model for request in requests)
    assert all(request.get("think") is (False if no_think else None) for request in requests)
    assert all(
        request["options"] == {"temperature": 0, "num_ctx": 2048, "num_predict": 200} for request in requests
    )
    assert "parse rate: 100.0%  (30/30)" in capsys.readouterr().out
    record = json.loads(output.read_text())
    assert record["model"] == model
    assert record["corpus_sha256"] == hashlib.sha256(slice_file.read_bytes()).hexdigest()
    assert record.get("think") is (False if no_think else None)
    assert [result["response"] for result in record["responses"]] == [response] * 30


def test_tolerance_band_is_twenty_percent_inclusive():
    assert within_tolerance(100.0, 80.0) is True
    assert within_tolerance(100.0, 120.0) is True
    assert within_tolerance(100.0, 79.9) is False
    assert within_tolerance(100.0, 120.1) is False


def test_tolerance_is_configurable_per_call():
    assert within_tolerance(100.0, 90.0, tol=0.05) is False
    assert within_tolerance(100.0, 90.0, tol=0.10) is True


def test_zero_ground_truth_uses_absolute_slack():
    assert within_tolerance(0.0, 4.9) is True
    assert within_tolerance(0.0, 5.0) is True
    assert within_tolerance(0.0, 5.01) is False


def test_negative_ground_truth_is_treated_as_zero_case():
    # Guards the `actual <= 0` branch, not just `actual == 0`.
    assert within_tolerance(-1.0, 2.0) is True
    assert within_tolerance(-1.0, 50.0) is False


def test_default_tolerance_matches_the_documented_twenty_percent():
    # The README and every results table quote "+/-20%". If this constant
    # moves, those numbers stop meaning what they say.
    assert runner.TOLERANCE == pytest.approx(0.20)


def test_response_schema_pins_the_four_macro_axes():
    props = NB_RESPONSE_SCHEMA["properties"]
    assert set(props) == {"energy", "protein", "carb", "fat"}
    assert set(NB_RESPONSE_SCHEMA["required"]) == {"energy", "protein", "carb", "fat"}


def test_unknown_split_is_rejected_by_name():
    with pytest.raises(ValueError, match="unknown split"):
        runner.load_split("not-a-real-split", 1)


def test_known_splits_cover_the_five_published_nutribench_files():
    # Five real files plus two convenience aliases. Pinned so a rename in
    # SPLIT_PATHS cannot silently invalidate a documented `--split` value.
    assert set(runner.SPLIT_PATHS) == {
        "v1/who_natural",
        "v1/who_metric",
        "v1/wweia_natural",
        "v1/wweia_metric",
        "v2/train",
        "v2",
        "v1",
    }
    assert len(set(runner.SPLIT_PATHS.values())) == 5


def test_split_aliases_point_at_real_splits():
    assert runner.SPLIT_PATHS["v2"] == runner.SPLIT_PATHS["v2/train"]
    assert runner.SPLIT_PATHS["v1"] == runner.SPLIT_PATHS["v1/wweia_natural"]


def test_zero_ground_truth_rejects_negative_predictions():
    assert within_tolerance(0.0, 0.0) is True
    assert within_tolerance(0.0, 5.0) is True
    assert within_tolerance(0.0, -0.01) is False
    assert within_tolerance(0.0, -5.0) is False


def test_run_metrics_empty_defaults():
    metrics = RunMetrics()
    assert metrics.parse_rate() == 0.0
    assert metrics.mean_latency() is None
    assert metrics.p95_latency() is None
    assert format_axis_summary_lines(metrics) == []
    for axis in AXES:
        assert metrics.axis_pass_rate(axis) == 0.0
        assert metrics.axis_mae(axis) == 0.0
        assert metrics.axis_mape(axis) == 0.0


def test_run_metrics_counts_parse_failures_in_pass_rate_denominator():
    expected = {"energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
    passing = grade_row(expected, {"energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0})
    metrics = RunMetrics()
    for _ in range(8):
        metrics.record_parse_failure(0.5)
    for _ in range(2):
        metrics.record_row(passing, 1.5)

    assert metrics.total_rows == 10
    assert metrics.parsed_rows == 2
    assert metrics.parse_rate() == pytest.approx(0.2)
    for axis in AXES:
        assert metrics.axis_pass_rate(axis) == pytest.approx(0.2)
        assert metrics.axis_mae(axis) == pytest.approx(0.0)
        assert metrics.axis_mape(axis) == pytest.approx(0.0)

    lines = format_axis_summary_lines(metrics)
    assert lines[0] == "  pass rate by axis (within +/-20% of ground truth):"
    assert len(lines) == 1 + len(AXES)
    for line in lines[1:]:
        assert " 20.0%   MAE=0.0   MAPE=0.0%" in line


def test_run_metrics_finite_only_mae_mape_and_latencies():
    expected = {"energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
    good = grade_row(expected, {"energy": 440.0, "protein": 20.0, "carb": 50.0, "fat": 10.0})
    bad = grade_row(
        expected,
        {"energy": float("nan"), "protein": float("inf"), "carb": None, "fat": "ten"},
    )
    metrics = RunMetrics()
    metrics.record_row(good, 1.0)
    metrics.record_row(bad, 2.0)
    metrics.record_parse_failure(float("nan"))
    metrics.abs_errors["energy"].append(float("inf"))
    metrics.rel_errors["energy"].append(float("nan"))

    assert metrics.axis_mae("energy") == pytest.approx(40.0)
    assert metrics.axis_mape("energy") == pytest.approx(0.1)
    assert math.isfinite(metrics.axis_mae("protein"))
    assert math.isfinite(metrics.axis_mape("protein"))
    assert metrics.mean_latency() == pytest.approx(1.5)
    assert metrics.p95_latency() == pytest.approx(2.0)


def test_run_metrics_p95_and_mean_latency_ordering():
    metrics = RunMetrics()
    for elapsed in [10.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]:
        metrics.record_parse_failure(elapsed)
    assert metrics.mean_latency() == pytest.approx(5.5)
    assert metrics.p95_latency() == pytest.approx(10.0)


def _run_ollama_runner(monkeypatch, capsys, mod, rows, responses):
    it = iter(responses)

    def fake_post(url, payload, *, headers=None, timeout):
        return {"response": next(it)}

    monkeypatch.setattr(mod, "_post_json", fake_post)
    monkeypatch.setattr(mod, "load_split", lambda split, max_rows: rows)
    if mod is rag_runner:
        monkeypatch.setattr(mod, "retrieve_for_row", lambda desc: ([], ["oatmeal"]))
    monkeypatch.setattr(
        sys, "argv", [f"{mod.__name__}.py", "--model", "local-model", "--max-rows", str(len(rows))]
    )
    assert mod.main() == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("mod", [runner, cot_runner, rag_runner], ids=["base", "cot", "rag"])
def test_runners_match_judge_denominator_with_parse_failures(monkeypatch, capsys, mod):
    row = {"meal_description": "oatmeal bowl", "energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
    rows = [row] * 10
    passing_payload = (
        '{"reasoning": "400 kcal total", "energy": 400, "protein": 20, "carb": 50, "fat": 10}'
        if mod is cot_runner
        else '{"energy": 400, "protein": 20, "carb": 50, "fat": 10}'
    )
    responses = ["not valid json"] * 8 + [passing_payload] * 2

    stdout = _run_ollama_runner(monkeypatch, capsys, mod, rows, responses)
    assert "parse rate: 20.0%  (2/10)" in stdout
    axis_rates = re.findall(r"^ +(\w+) +([\d.]+%) +MAE=([\d.]+) +MAPE=([\d.]+%)$", stdout, re.MULTILINE)
    assert len(axis_rates) == 4
    assert all(rate == "20.0%" for _, rate, _, _ in axis_rates)

    ctx = {"vars": {f"expected_{axis}": row[axis] for axis in AXES}}
    judge_pass_rate = sum(1 for raw in responses if judge.get_assert(raw, ctx)["pass"]) / len(responses)
    assert judge_pass_rate == pytest.approx(0.2)


@pytest.mark.parametrize("mod", [runner, cot_runner, rag_runner], ids=["base", "cot", "rag"])
def test_runners_handle_zero_target_negatives_and_invalid_axes_like_judge(monkeypatch, capsys, mod):
    rows = [
        {"meal_description": "glass of water", "energy": 0.0, "protein": 0.0, "carb": 0.0, "fat": 0.0},
        {"meal_description": "chicken salad", "energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0},
    ]
    responses = [
        '{"energy": -5.0, "protein": 0.0, "carb": 5.0, "fat": null}',
        '{"energy": NaN, "protein": "twenty", "carb": Infinity}',
    ]

    stdout = _run_ollama_runner(monkeypatch, capsys, mod, rows, responses)
    assert "parse rate: 100.0%  (2/2)" in stdout
    assert "N/A" in stdout
    assert "nan" not in stdout.lower()
    assert "inf" not in stdout.lower()

    judge_results = [
        judge.get_assert(raw, {"vars": {f"expected_{axis}": row[axis] for axis in AXES}})
        for row, raw in zip(rows, responses, strict=True)
    ]
    assert judge_results[0]["score"] == pytest.approx(0.5)
    assert judge_results[1]["score"] == pytest.approx(0.0)
    axis_rates = {
        axis: rate
        for axis, rate, _, _ in re.findall(
            r"^ +(\w+) +([\d.]+%) +MAE=([\d.]+) +MAPE=([\d.]+%)$", stdout, re.MULTILINE
        )
    }
    assert axis_rates == {"energy": "0.0%", "protein": "50.0%", "carb": "50.0%", "fat": "0.0%"}


def test_load_split_is_parameterized_and_deterministic_with_quoted_path(monkeypatch, tmp_path):
    filename = "split' OR '1'='1.parquet"
    parquet_path = tmp_path / filename
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE meals (
                meal_description VARCHAR,
                carb DOUBLE,
                fat DOUBLE,
                energy DOUBLE,
                protein DOUBLE
            )
            """
        )
        con.executemany(
            "INSERT INTO meals VALUES (?, ?, ?, ?, ?)",
            [
                ("zeta bowl", 40.0, 10.0, 350.0, 20.0),
                ("alpha toast", 30.0, 8.0, 250.0, 9.0),
                ("alpha toast", 25.0, 5.0, 200.0, 7.0),
                ("beta soup", 20.0, 4.0, 180.0, 12.0),
            ],
        )
        con.execute("COPY meals TO ? (FORMAT PARQUET)", [str(parquet_path)])

    monkeypatch.setattr(runner, "NB_DATA", tmp_path)
    monkeypatch.setattr(runner, "SPLIT_PATHS", {"quoted": filename})

    all_rows_first = runner.load_split("quoted", None)
    all_rows_second = runner.load_split("quoted", None)
    assert all_rows_first == all_rows_second
    assert [(r["meal_description"], r["energy"]) for r in all_rows_first] == [
        ("alpha toast", 200.0),
        ("alpha toast", 250.0),
        ("beta soup", 180.0),
        ("zeta bowl", 350.0),
    ]

    top_two_first = runner.load_split("quoted", 2)
    top_two_second = runner.load_split("quoted", 2)
    assert top_two_first == top_two_second == all_rows_first[:2]
