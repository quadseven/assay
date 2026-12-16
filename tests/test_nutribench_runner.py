"""Tests for the shared scoring helpers and the response schema.

The runners differ only in how they build the prompt; they share the
tolerance rule and the JSON schema below, so a change here moves every
number in the README at once.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import sys
from pathlib import Path

import duckdb
import nutribench_core as core
import nutribench_judge as judge
import nutribench_runner as runner
import nutribench_runner_cot as cot_runner
import nutribench_runner_rag as rag_runner
import pytest
from nutribench_core import AXES, RetryPolicy, RunMetrics, format_axis_summary_lines, grade_row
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


def test_run_metrics_record_error_excludes_errors_from_rates_and_latencies():
    expected = {"energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
    passing = grade_row(expected, {"energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0})
    metrics = RunMetrics()
    metrics.record_row(passing, 1.0)
    metrics.record_error()
    metrics.record_row(passing, 3.0)
    metrics.record_error()

    assert metrics.total_rows == 2
    assert metrics.parsed_rows == 2
    assert metrics.error_rows == 2
    assert metrics.parse_rate() == pytest.approx(1.0)
    for axis in AXES:
        assert metrics.axis_pass_rate(axis) == pytest.approx(1.0)
    assert metrics.latencies == [1.0, 3.0]
    assert metrics.mean_latency() == pytest.approx(2.0)
    assert metrics.p95_latency() == pytest.approx(3.0)

    lines = format_axis_summary_lines(metrics)
    assert lines[0] == "  transport errors: 2"
    assert lines[1] == "  pass rate by axis (within +/-20% of ground truth):"
    assert len(lines) == 2 + len(AXES)


def test_format_axis_summary_lines_reports_errors_when_zero_evaluated_rows():
    metrics = RunMetrics()
    metrics.record_error()
    metrics.record_error()

    assert metrics.total_rows == 0
    assert metrics.error_rows == 2
    assert metrics.parse_rate() == 0.0
    assert metrics.mean_latency() is None
    assert metrics.p95_latency() is None
    assert format_axis_summary_lines(metrics) == ["  transport errors: 2"]


def test_retry_policy_backoff_jitter_and_retry_after():
    policy = RetryPolicy(max_attempts=4, base_delay_s=0.5, max_delay_s=8.0, jitter_ratio=0.25)

    for code in (429, 500, 502, 503, 504):
        assert policy.is_retryable_status(code) is True
    for code in (200, 400, 401, 403, 404, None):
        assert policy.is_retryable_status(code) is False

    # Neutral jitter (rand_fn=0.5 -> factor=1.0) follows pure exponential backoff.
    assert policy.compute_delay(1, rand_fn=lambda: 0.5) == pytest.approx(0.5)
    assert policy.compute_delay(2, rand_fn=lambda: 0.5) == pytest.approx(1.0)
    assert policy.compute_delay(3, rand_fn=lambda: 0.5) == pytest.approx(2.0)
    assert policy.compute_delay(10, rand_fn=lambda: 0.5) == pytest.approx(8.0)

    # Jitter bounds +/-25%.
    assert policy.compute_delay(1, rand_fn=lambda: 0.0) == pytest.approx(0.375)
    assert policy.compute_delay(1, rand_fn=lambda: 1.0) == pytest.approx(0.625)

    # Retry-After numeric seconds, HTTP-date, and max_delay_s cap.
    assert policy.compute_delay(1, retry_after="2.5") == pytest.approx(2.5)
    assert policy.compute_delay(1, retry_after="120") == pytest.approx(8.0)
    assert core.parse_retry_after("Wed, 21 Oct 2015 07:28:10 GMT", now=1445412480.0) == pytest.approx(10.0)
    assert core.parse_retry_after("not-a-date") is None
    assert core.parse_retry_after(float("nan")) is None


@pytest.mark.parametrize(
    ("failure_kind", "retry_after"),
    [
        (429, "1.5"),
        (500, None),
        (502, None),
        (503, "2"),
        (504, None),
        ("timeout", None),
        ("conn_reset", None),
    ],
)
def test_post_json_retries_transient_faults_and_honors_retry_after(monkeypatch, failure_kind, retry_after):
    sleeps: list[float] = []
    monkeypatch.setattr(core.time, "sleep", sleeps.append)
    attempts: list[dict] = []

    class _FakeResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None):
            self.status = status
            self.reason = "Err" if status >= 400 else "OK"
            self._body = body
            self.headers = headers or {}

        def read(self) -> bytes:
            return self._body

    class _FakeConn:
        def __init__(self, host, port=None, timeout=None):
            self.rec = {"closed": False}
            attempts.append(self.rec)

        def request(self, method, url, body=None, headers=None):
            if len(attempts) == 1 and failure_kind == "timeout":
                raise TimeoutError("timed out")
            if len(attempts) == 1 and failure_kind == "conn_reset":
                raise ConnectionResetError("connection reset")

        def getresponse(self):
            if len(attempts) == 1 and isinstance(failure_kind, int):
                hdrs = {"Retry-After": retry_after} if retry_after else {}
                return _FakeResp(failure_kind, b"try again", headers=hdrs)
            return _FakeResp(200, b'{"response": "ok"}')

        def close(self):
            self.rec["closed"] = True

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeConn)
    out = runner._post_json(
        "http://localhost:11434/api/generate",
        {"model": "m"},
        timeout=5.0,
        retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.2, max_delay_s=5.0, jitter_ratio=0.0),
    )

    assert out == {"response": "ok"}
    assert len(attempts) == 2
    assert all(rec["closed"] for rec in attempts)
    assert len(sleeps) == 1
    if retry_after is not None:
        assert sleeps[0] == pytest.approx(float(retry_after))
    else:
        assert sleeps[0] == pytest.approx(0.2)


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_post_json_does_not_retry_non_transient_client_errors(monkeypatch, status_code):
    sleeps: list[float] = []
    monkeypatch.setattr(core.time, "sleep", sleeps.append)
    attempts = 0

    class _FakeResp:
        def __init__(self):
            self.status = status_code
            self.reason = "Client Error"
            self.headers = {"Retry-After": "1"}

        def read(self) -> bytes:
            return b"bad request"

    class _FakeConn:
        def __init__(self, host, port=None, timeout=None):
            nonlocal attempts
            attempts += 1

        def request(self, method, url, body=None, headers=None):
            return None

        def getresponse(self):
            return _FakeResp()

        def close(self):
            return None

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeConn)
    with pytest.raises(http.client.HTTPException, match=f"HTTP {status_code}"):
        runner._post_json("http://localhost:11434/api/generate", {"model": "m"}, timeout=5.0)

    assert attempts == 1
    assert sleeps == []


@pytest.mark.parametrize("mod", [runner, cot_runner, rag_runner], ids=["base", "cot", "rag"])
def test_ollama_runners_separate_transport_errors_and_exit_nonzero(monkeypatch, capsys, mod):
    row = {"meal_description": "oatmeal bowl", "energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
    rows = [row] * 4
    passing_payload = (
        '{"reasoning": "400 kcal total", "energy": 400, "protein": 20, "carb": 50, "fat": 10}'
        if mod is cot_runner
        else '{"energy": 400, "protein": 20, "carb": 50, "fat": 10}'
    )
    outcomes: list[object] = [
        {"response": passing_payload},
        http.client.HTTPException("HTTP 503 Service Unavailable"),
        {"response": passing_payload},
        http.client.HTTPException("HTTP 429 Too Many Requests"),
    ]
    it = iter(outcomes)

    def fake_post(url, payload, *, headers=None, timeout):
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(mod, "_post_json", fake_post)
    monkeypatch.setattr(mod, "load_split", lambda split, max_rows: rows)
    if mod is rag_runner:
        monkeypatch.setattr(mod, "retrieve_for_row", lambda desc: ([], ["oatmeal"]))
    monkeypatch.setattr(sys, "argv", [f"{mod.__name__}.py", "--model", "local-model", "--max-rows", "4"])

    assert mod.main() == 1
    stdout = capsys.readouterr().out
    assert "HTTP-ERROR" in stdout
    assert "PARSE-FAIL" not in stdout
    assert "parse rate: 100.0%  (2/2)" in stdout
    assert "transport errors: 2" in stdout
    axis_rates = re.findall(r"^ +(\w+) +([\d.]+%) +MAE=([\d.]+) +MAPE=([\d.]+%)$", stdout, re.MULTILINE)
    assert len(axis_rates) == 4
    assert all(rate == "100.0%" for _, rate, _, _ in axis_rates)


def test_base_runner_output_refuses_to_write_http_error_into_frozen_slice(monkeypatch, tmp_path, capsys):
    slice_file = Path(runner.__file__).with_name("eval_prompts_nutribench.csv")
    output = tmp_path / "corrupted.json"
    calls = 0

    def fake_post(url, payload, *, headers=None, timeout):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise http.client.HTTPException("HTTP 503 Service Unavailable")
        return {"response": '{"energy": 290, "protein": 12.33, "carb": 30, "fat": 5}'}

    monkeypatch.setattr(runner, "_post_json", fake_post)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner.py",
            "--model",
            "local-model",
            "--slice-file",
            str(slice_file),
            "--output",
            str(output),
        ],
    )

    assert runner.main() == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert "refusing to write --output" in captured.err
    assert "transport errors: 1" in captured.out

    with pytest.raises(ValueError, match="refusing to write transport error"):
        runner._write_slice_output(
            output,
            model="local-model",
            corpus=b"meal_description\n",
            responses=[{"response": "http_error: HTTP 503 Service Unavailable", "elapsed_s": 1.0}],
            think=None,
        )
    assert not output.exists()
