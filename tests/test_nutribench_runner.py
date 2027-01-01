"""Tests for the shared scoring helpers and the response schema.

The runners differ only in how they build the prompt; they share the
tolerance rule and the JSON schema below, so a change here moves every
number in the README at once.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import duckdb
import http_client
import httpx
import nutribench_core as core
import nutribench_http
import nutribench_judge as judge
import nutribench_provider as provider_mod
import nutribench_runner as runner
import nutribench_runner_cloud as cloud_runner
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
        request["options"] == {"temperature": 0.0, "seed": 0, "num_ctx": 2048, "num_predict": 200}
        for request in requests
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
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            if failure_kind == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if failure_kind == "conn_reset":
                raise httpx.ConnectError("connection reset", request=request)
            if isinstance(failure_kind, int):
                hdrs = {"Retry-After": retry_after} if retry_after else {}
                return httpx.Response(failure_kind, content=b"try again", headers=hdrs, request=request)
        return httpx.Response(200, json={"response": "ok"}, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(runner, "get_http_client", lambda: client)
    try:
        out = runner._post_json(
            "http://localhost:11434/api/generate",
            {"model": "m"},
            timeout=5.0,
            retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.2, max_delay_s=5.0, jitter_ratio=0.0),
        )
        assert client.is_closed is False
    finally:
        client.close()

    assert out == {"response": "ok"}
    assert len(attempts) == 2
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

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status_code,
            content=b"bad request",
            headers={"Retry-After": "1"},
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(runner, "get_http_client", lambda: client)
    try:
        with pytest.raises(http_client.HTTPStatusError, match=f"HTTP {status_code}"):
            runner._post_json("http://localhost:11434/api/generate", {"model": "m"}, timeout=5.0)
        assert client.is_closed is False
    finally:
        client.close()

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
        http_client.HTTPStatusError("HTTP 503 Service Unavailable", status_code=503),
        {"response": passing_payload},
        http_client.HTTPStatusError("HTTP 429 Too Many Requests", status_code=429),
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
            raise http_client.HTTPStatusError("HTTP 503 Service Unavailable", status_code=503)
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


def test_nutribench_core_imports_only_stdlib():
    core_path = Path(core.__file__)
    tree = ast.parse(core_path.read_text(encoding="utf-8"), filename=str(core_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    non_stdlib = sorted(imported - sys.stdlib_module_names)
    assert non_stdlib == [], f"nutribench_core.py imported non-stdlib modules: {non_stdlib}"


@pytest.mark.parametrize("mod", [runner, cot_runner, rag_runner], ids=["base", "cot", "rag"])
@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_local_runners_reject_invalid_concurrency(monkeypatch, capsys, mod, bad_value):
    load_called = False

    def fail_load_split(*_args, **_kwargs):
        nonlocal load_called
        load_called = True
        return []

    monkeypatch.setattr(mod, "load_split", fail_load_split)
    monkeypatch.setattr(sys, "argv", [f"{mod.__name__}.py", "--concurrency", bad_value])

    with pytest.raises(SystemExit) as exc_info:
        mod.main()

    assert exc_info.value.code == 2
    assert "--concurrency" in capsys.readouterr().err
    assert load_called is False


@pytest.mark.parametrize("mod", [runner, cot_runner, rag_runner], ids=["base", "cot", "rag"])
def test_local_runners_bound_workers_and_preserve_row_order(monkeypatch, capsys, mod):
    rows = [
        {
            "meal_description": f"meal {i}",
            "energy": 100.0 * (i + 1),
            "protein": 10.0 * (i + 1),
            "carb": 20.0 * (i + 1),
            "fat": 5.0 * (i + 1),
        }
        for i in range(6)
    ]
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    completion_order: list[int] = []
    release_first = threading.Event()
    enforce_reverse = False

    def fake_post(url, payload, *, headers=None, timeout):
        nonlocal in_flight, max_in_flight
        match = re.search(r"meal (\d+)", payload["prompt"])
        assert match is not None
        idx = int(match.group(1))
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            if enforce_reverse and idx == 0:
                assert release_first.wait(timeout=5)
            time.sleep(0.01)
            scale = idx + 1
            body: dict[str, object] = {
                "energy": 100.0 * scale,
                "protein": 10.0 * scale,
                "carb": 20.0 * scale,
                "fat": 5.0 * scale,
            }
            if mod is cot_runner:
                body = {"reasoning": f"row {idx}", **body}
            with lock:
                completion_order.append(idx)
            return {"response": json.dumps(body)}
        finally:
            if enforce_reverse and idx == 2:
                release_first.set()
            with lock:
                in_flight -= 1

    monkeypatch.setattr(mod, "_post_json", fake_post)
    monkeypatch.setattr(mod, "load_split", lambda split, max_rows: rows)
    if mod is rag_runner:
        monkeypatch.setattr(mod, "retrieve_for_row", lambda desc: ([], ["meal"]))

    monkeypatch.setattr(
        sys, "argv", [f"{mod.__name__}.py", "--model", "local-model", "--max-rows", "6", "--concurrency", "1"]
    )
    assert mod.main() == 0
    serial_out = capsys.readouterr().out

    in_flight = 0
    max_in_flight = 0
    completion_order.clear()
    release_first.clear()
    enforce_reverse = True
    monkeypatch.setattr(
        sys, "argv", [f"{mod.__name__}.py", "--model", "local-model", "--max-rows", "6", "--concurrency", "3"]
    )
    assert mod.main() == 0
    concurrent_out = capsys.readouterr().out

    assert 1 < max_in_flight <= 3
    assert completion_order.index(2) < completion_order.index(0)
    # Normalize per-row elapsed times when comparing formatted stdout lines.
    norm = lambda s: re.sub(r"\b\d+\.\d+s\b", "0.0s", s)  # noqa: E731
    assert norm(concurrent_out) == norm(serial_out)


def test_local_threaded_http_server_reuses_connections_and_speeds_up(monkeypatch, capsys):
    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
        for i in range(30)
    ]
    payload_bytes = json.dumps(
        {"response": json.dumps({"energy": 400, "protein": 20, "carb": 50, "fat": 10})}
    ).encode("utf-8")

    class _CountingThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def __init__(self, server_address, RequestHandlerClass):
            super().__init__(server_address, RequestHandlerClass)
            self._conn_lock = threading.Lock()
            self.accepted_connections = 0

        def get_request(self):
            conn, addr = super().get_request()
            with self._conn_lock:
                self.accepted_connections += 1
            return conn, addr

    class _OllamaStubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            # Simulated model latency: low enough not to dominate the run's
            # wall time, high enough that concurrency 4 still finishes
            # measurably sooner than serial.
            time.sleep(0.02)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload_bytes)))
            self.end_headers()
            self.wfile.write(payload_bytes)

        def log_message(self, format: str, *args) -> None:
            return None

    def _run_with_concurrency(concurrency: int) -> tuple[float, int]:
        nutribench_http.close_http_client()
        server = _CountingThreadingHTTPServer(("127.0.0.1", 0), _OllamaStubHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setattr(runner, "OLLAMA_BASE_URL", f"http://127.0.0.1:{port}")
            monkeypatch.setattr(runner, "load_split", lambda split, max_rows: rows)
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "nutribench_runner.py",
                    "--model",
                    "local-model",
                    "--max-rows",
                    "30",
                    "--concurrency",
                    str(concurrency),
                ],
            )
            t0 = time.perf_counter()
            rc = runner.main()
            elapsed = time.perf_counter() - t0
            assert rc == 0
            assert "parse rate: 100.0%  (30/30)" in capsys.readouterr().out
            return elapsed, server.accepted_connections
        finally:
            nutribench_http.close_http_client()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    elapsed_c1, conns_c1 = _run_with_concurrency(1)
    elapsed_c4, conns_c4 = _run_with_concurrency(4)

    assert conns_c1 <= 1
    assert conns_c4 <= 4
    assert elapsed_c4 < elapsed_c1


def test_base_runner_frozen_slice_replay_identical_at_concurrency_1_and_4(monkeypatch, tmp_path, capsys):
    slice_file = Path(runner.__file__).with_name("eval_prompts_nutribench.csv")
    out_c1 = tmp_path / "c1.json"
    out_c4 = tmp_path / "c4.json"

    def fake_post(url, payload, *, headers=None, timeout):
        # Deterministic per-meal output with staggered sleep so later rows finish earlier under concurrency.
        meal = payload["prompt"].split("Meal description:\n", 1)[1].split("\n\nReturn", 1)[0]
        digest = hashlib.sha256(meal.encode("utf-8")).digest()
        time.sleep((digest[0] % 5) * 0.002)
        resp = {
            "energy": 200 + digest[0],
            "protein": 10 + (digest[1] % 40),
            "carb": 20 + (digest[2] % 60),
            "fat": 5 + (digest[3] % 30),
        }
        return {"response": json.dumps(resp)}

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
            str(out_c1),
            "--concurrency",
            "1",
        ],
    )
    assert runner.main() == 0
    stdout_c1 = capsys.readouterr().out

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
            str(out_c4),
            "--concurrency",
            "4",
        ],
    )
    assert runner.main() == 0
    stdout_c4 = capsys.readouterr().out

    rec_c1 = json.loads(out_c1.read_text(encoding="utf-8"))
    rec_c4 = json.loads(out_c4.read_text(encoding="utf-8"))
    assert rec_c1["corpus_sha256"] == rec_c4["corpus_sha256"]
    assert [r["response"] for r in rec_c1["responses"]] == [r["response"] for r in rec_c4["responses"]]

    rates_c1 = re.findall(r"^ +(\w+) +([\d.]+%) +MAE=([\d.]+) +MAPE=([\d.]+%)$", stdout_c1, re.MULTILINE)
    rates_c4 = re.findall(r"^ +(\w+) +([\d.]+%) +MAE=([\d.]+) +MAPE=([\d.]+%)$", stdout_c4, re.MULTILINE)
    assert len(rates_c1) == 4
    assert rates_c1 == rates_c4


def test_portion_normalization_protocol_has_canonical_four_steps():
    """Verify nutribench_core defines the canonical four-step portion-normalization protocol."""
    protocol = core.PORTION_NORMALIZATION_PROTOCOL
    assert "NORMALIZE FOR PORTION FIRST." in protocol
    for step in ("1. PORTION:", "2. NORMALIZE:", "3. ESTIMATE:", "4. VALIDATE:"):
        assert step in protocol


def test_all_nutribench_runners_and_provider_embed_canonical_protocol(monkeypatch):
    """Verify all four NutriBench runners and nutribench_provider compose the shared protocol."""
    protocol = core.PORTION_NORMALIZATION_PROTOCOL
    assert protocol in runner.SYSTEM_PROMPT
    assert protocol in cloud_runner.SYSTEM_PROMPT
    assert protocol in cloud_runner.STRICT_RETRY_PROMPT
    assert protocol in cot_runner.COT_SYSTEM_PROMPT
    assert protocol in rag_runner.build_rag_prompt("1 apple (95 cal), ate half", [])
    assert protocol in provider_mod.OLLAMA_SYSTEM_PROMPT
    assert protocol in provider_mod.CLOUD_SYSTEM_PROMPT

    seen_ollama: list[dict] = []

    def fake_post(url: str, body: dict, *, timeout: float) -> dict:
        seen_ollama.append(body)
        return {"response": '{"energy": 50, "protein": 0, "carb": 12, "fat": 0}'}

    monkeypatch.setattr(provider_mod, "_post_json", fake_post)
    provider_mod._ollama_call(
        base_url="http://127.0.0.1:11434",
        model="stub-model",
        meal="1 apple (95 cal), ate half",
    )
    assert len(seen_ollama) == 1
    assert protocol in seen_ollama[0]["prompt"]

    _, _, cloud_body, _ = core.build_cloud_request(
        provider=core.PROVIDERS["openai"],
        model="gpt-4o-mini",
        api_key="inert-test-key",
        system_prompt=provider_mod.CLOUD_SYSTEM_PROMPT,
        meal_description="1 apple (95 cal), ate half",
    )
    assert protocol in cloud_body["messages"][0]["content"]


def test_nutribench_core_has_no_tools_imports():
    """Verify nutribench_core.py stays pure stdlib with zero imports from tools/."""
    tools_modules = {p.stem for p in (Path(core.__file__).resolve().parents[2] / "tools").glob("*.py")}
    tree = ast.parse(Path(core.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(tools_modules)


@pytest.mark.parametrize("mod", [runner, cot_runner, rag_runner], ids=["base", "cot", "rag"])
def test_local_nutrition_runners_support_checkpoint_resume_and_skip_transport_errors(
    monkeypatch, tmp_path, capsys, mod
):
    """Verify --checkpoint persists non-error rows, skips them on resume, and retries transport errors."""
    import checkpoint as checkpoint_mod

    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
        for i in range(3)
    ]
    ckpt_path = tmp_path / f"{mod.__name__}.checkpoint.jsonl"
    ok_payload = (
        '{"reasoning": "ok", "energy": 400, "protein": 20, "carb": 50, "fat": 10}'
        if mod is cot_runner
        else '{"energy": 400, "protein": 20, "carb": 50, "fat": 10}'
    )
    first_calls: list[str] = []

    def fail_on_second(url, payload, *, headers=None, timeout):
        first_calls.append(payload["prompt"])
        if "meal 1" in payload["prompt"]:
            raise RuntimeError("transient network drop")
        return {"response": ok_payload}

    monkeypatch.setattr(mod, "_post_json", fail_on_second)
    monkeypatch.setattr(mod, "load_split", lambda split, max_rows: rows)
    if mod is rag_runner:
        monkeypatch.setattr(mod, "retrieve_for_row", lambda desc: ([], ["meal"]))
    argv = [
        f"{mod.__name__}.py",
        "--model",
        "local-model",
        "--max-rows",
        "3",
        "--concurrency",
        "2",
        "--checkpoint",
        str(ckpt_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert mod.main() == 1
    assert len(first_calls) == 3

    resume_calls: list[str] = []

    def succeed_remaining(url, payload, *, headers=None, timeout):
        resume_calls.append(payload["prompt"])
        return {"response": ok_payload}

    monkeypatch.setattr(mod, "_post_json", succeed_remaining)
    assert mod.main() == 0
    assert len(resume_calls) == 1
    assert "meal 1" in resume_calls[0]
    assert "parse rate: 100.0%  (3/3)" in capsys.readouterr().out

    # Mismatched model metadata must fail cleanly with CheckpointError.
    monkeypatch.setattr(
        sys,
        "argv",
        [f"{mod.__name__}.py", "--model", "other-model", "--max-rows", "3", "--checkpoint", str(ckpt_path)],
    )
    with pytest.raises(checkpoint_mod.CheckpointError, match="metadata mismatch"):
        mod.main()


def test_base_runner_load_inputs_supports_slice_file_and_split(monkeypatch, tmp_path):
    """Verify _load_inputs loads frozen CSV slices and delegates split mode to load_split."""
    import argparse

    csv_path = tmp_path / "slice.csv"
    csv_path.write_text(
        "meal_description,expected_energy,expected_protein,expected_carb,expected_fat\n"
        "oatmeal bowl,350,12,55,7\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    slice_args = argparse.Namespace(slice_file=csv_path, split="v2", max_rows=5)
    rows, corpus, source = runner._load_inputs(slice_args, parser)
    assert len(rows) == 1
    assert rows[0]["meal_description"] == "oatmeal bowl"
    assert corpus == csv_path.read_bytes()
    assert source == f"slice-file={csv_path}"

    stub_rows = [{"meal_description": "salad", "energy": 200.0, "protein": 15.0, "carb": 10.0, "fat": 8.0}]
    monkeypatch.setattr(runner, "load_split", lambda split, max_rows: stub_rows)
    split_args = argparse.Namespace(slice_file=None, split="v2", max_rows=1)
    rows2, corpus2, source2 = runner._load_inputs(split_args, parser)
    assert rows2 == stub_rows
    assert corpus2 == b""
    assert source2 == "split=v2"


def test_base_runner_record_and_print_row_and_summary_helpers(capsys, tmp_path):
    """Verify base runner row recording, summary formatting, and slice output helpers."""
    row = {"meal_description": "chicken bowl", "energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 10.0}
    metrics = RunMetrics()
    responses: list[dict] = []

    runner._record_and_print_row(1, 3, row, (None, 0.5, "http_error: timeout"), metrics, responses=responses)
    runner._record_and_print_row(2, 3, row, (None, 0.4, "not json"), metrics, responses=responses)
    runner._record_and_print_row(
        3,
        3,
        row,
        ({"energy": 400, "protein": 30, "carb": 40, "fat": 10}, 1.2, '{"energy": 400}'),
        metrics,
        responses=responses,
    )
    runner._print_summary("local-model", "v2", metrics)

    out = capsys.readouterr().out
    assert "HTTP-ERROR" in out
    assert "PARSE-FAIL" in out
    assert "e=ok p=ok c=ok f=ok" in out
    assert "RESULTS  --  local-model on v2" in out
    assert "parse rate: 50.0%  (1/2)" in out
    assert len(responses) == 2

    out_path = tmp_path / "out.json"
    runner._finalize_slice_output(
        out_path, model="local-model", corpus=b"csv", responses=responses, think=False, error_rows=1
    )
    assert not out_path.exists()
    assert "refusing to write --output" in capsys.readouterr().err

    runner._finalize_slice_output(
        out_path, model="local-model", corpus=b"csv", responses=responses, think=False, error_rows=0
    )
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["model"] == "local-model"
    assert written["think"] is False
    assert len(written["responses"]) == 2


def test_cot_runner_row_and_summary_helpers(capsys):
    """Verify CoT row scoring, reasoning display/word counting, and summary helpers."""
    row = {"meal_description": "turkey wrap", "energy": 450.0, "protein": 32.0, "carb": 42.0, "fat": 14.0}
    metrics = RunMetrics()
    reasoning_tokens: list[int] = []

    cot_runner._record_and_print_cot_row(
        1, 3, row, (None, 0.3, "http_error: 503"), metrics, reasoning_tokens, show_reasoning=True
    )
    cot_runner._record_and_print_cot_row(
        2, 3, row, (None, 0.4, "bad json"), metrics, reasoning_tokens, show_reasoning=True
    )
    cot_runner._record_and_print_cot_row(
        3,
        3,
        row,
        (
            {"reasoning": "wrap plus turkey equals 450", "energy": 450, "protein": 32, "carb": 42, "fat": 14},
            1.5,
            "{}",
        ),
        metrics,
        reasoning_tokens,
        show_reasoning=True,
    )
    cot_runner._print_cot_summary("local-model", "v2", metrics, reasoning_tokens)

    out = capsys.readouterr().out
    assert "HTTP-ERROR" in out
    assert "PARSE-FAIL" in out
    assert "rsn=  5w" in out
    assert "+- wrap plus turkey equals 450" in out
    assert "RESULTS  --  local-model on v2 (CoT)" in out
    assert "reasoning length (words): mean=5, max=5" in out
    assert reasoning_tokens == [5]
