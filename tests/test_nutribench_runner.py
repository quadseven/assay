"""Tests for the shared scoring helpers and the response schema.

The runners differ only in how they build the prompt; they share the
tolerance rule and the JSON schema below, so a change here moves every
number in the README at once.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import nutribench_runner as runner
import pytest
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


def test_zero_ground_truth_rejects_negative_and_non_finite_predictions():
    assert within_tolerance(0.0, 0.0) is True
    assert within_tolerance(0.0, 5.0) is True
    assert within_tolerance(0.0, -5.0) is False
    assert within_tolerance(0.0, -0.01) is False
    assert within_tolerance(100.0, float("nan")) is False
    assert within_tolerance(100.0, float("inf")) is False
    assert within_tolerance(100.0, float("-inf")) is False


def test_pass_rate_uses_total_rows_across_judge_and_local_runners(monkeypatch, capsys):
    import nutribench_judge as judge
    import nutribench_runner_cot as cot_runner
    import nutribench_runner_rag as rag_runner

    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0}
        for i in range(10)
    ]
    good = '{"energy": 400, "protein": 20, "carb": 50, "fat": 10}'
    good_cot = '{"reasoning": "exact", "energy": 400, "protein": 20, "carb": 50, "fat": 10}'
    raw_outputs = [good, good] + ["not valid json"] * 8

    # Judge mean pass rate over the 10-row batch is 20.0%.
    judge_passes = [
        judge.get_assert(
            raw,
            {
                "vars": {
                    "expected_energy": row["energy"],
                    "expected_protein": row["protein"],
                    "expected_carb": row["carb"],
                    "expected_fat": row["fat"],
                }
            },
        )["pass"]
        for row, raw in zip(rows, raw_outputs, strict=True)
    ]
    assert 100.0 * sum(judge_passes) / len(rows) == pytest.approx(20.0)

    # Base runner
    base_iter = iter(raw_outputs)
    monkeypatch.setattr(runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(runner, "_post_json", lambda url, payload, timeout=120: {"response": next(base_iter)})
    monkeypatch.setattr(sys, "argv", ["nutribench_runner.py", "--max-rows", "10"])
    assert runner.main() == 0
    base_out = capsys.readouterr().out
    assert "parse rate: 20.0%  (2/10)" in base_out
    assert "energy     20.0%" in base_out

    # CoT runner
    cot_iter = iter([good_cot, good_cot] + ["not valid json"] * 8)
    monkeypatch.setattr(cot_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(
        cot_runner, "_post_json", lambda url, payload, timeout=300: {"response": next(cot_iter)}
    )
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_cot.py", "--max-rows", "10"])
    assert cot_runner.main() == 0
    cot_out = capsys.readouterr().out
    assert "parse rate: 20.0%  (2/10)" in cot_out
    assert "energy     20.0%" in cot_out

    # RAG runner
    rag_iter = iter(raw_outputs)
    monkeypatch.setattr(rag_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(rag_runner, "retrieve_for_row", lambda desc: ([], []))
    monkeypatch.setattr(
        rag_runner, "_post_json", lambda url, payload, timeout=180: {"response": next(rag_iter)}
    )
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_rag.py", "--max-rows", "10"])
    assert rag_runner.main() == 0
    rag_out = capsys.readouterr().out
    assert "parse rate: 20.0%  (2/10)" in rag_out
    assert "energy     20.0%" in rag_out


def test_local_runners_handle_missing_null_string_nan_inf_without_crashing_or_poisoning(monkeypatch, capsys):
    import nutribench_runner_cot as cot_runner
    import nutribench_runner_rag as rag_runner

    rows = [
        {"meal_description": "water", "energy": 0.0, "protein": 0.0, "carb": 0.0, "fat": 0.0},
        {"meal_description": "meal", "energy": 400.0, "protein": 20.0, "carb": 50.0, "fat": 10.0},
    ]
    responses = [
        '{"energy": null, "protein": "zero", "carb": NaN}',
        '{"energy": 400, "protein": 20, "carb": Infinity, "fat": -5.0}',
    ]

    for mod, argv in (
        (runner, ["nutribench_runner.py", "--max-rows", "2"]),
        (cot_runner, ["nutribench_runner_cot.py", "--max-rows", "2"]),
        (rag_runner, ["nutribench_runner_rag.py", "--max-rows", "2"]),
    ):
        resp_iter = iter(responses)
        monkeypatch.setattr(mod, "load_split", lambda split, max_rows: rows)
        monkeypatch.setattr(
            mod, "_post_json", lambda url, payload, timeout=120, it=resp_iter: {"response": next(it)}
        )
        if mod is rag_runner:
            monkeypatch.setattr(mod, "retrieve_for_row", lambda desc: ([], []))
        monkeypatch.setattr(sys, "argv", argv)
        assert mod.main() == 0
        out = capsys.readouterr().out
        summary = out.split("pass rate by axis", 1)[1]
        assert "nan" not in summary.lower()
        assert "inf" not in summary.lower()
        assert "N/A" in out
        # Row 1 has invalid axes at actual == 0 (all fail); row 2 passes energy & protein only -> 50.0%
        assert "energy     50.0%   MAE=0.0   MAPE=0.0%" in out
        assert "protein    50.0%   MAE=0.0   MAPE=0.0%" in out
        assert "carb        0.0%   MAE=0.0   MAPE=0.0%" in out
        assert "fat         0.0%   MAE=15.0   MAPE=150.0%" in out


def test_load_split_orders_deterministically_before_limit(monkeypatch, tmp_path):
    import duckdb

    parquet_path = tmp_path / "v2" / "train-00000-of-00001.parquet"
    parquet_path.parent.mkdir(parents=True)
    con = duckdb.connect(":memory:")
    try:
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
                ("zeta bowl", 40.0, 10.0, 300.0, 15.0),
                ("alpha bowl", 30.0, 8.0, 250.0, 12.0),
                ("alpha bowl", 20.0, 5.0, 200.0, 10.0),
                ("beta bowl", 50.0, 12.0, 400.0, 20.0),
            ],
        )
        con.table("meals").write_parquet(str(parquet_path))
    finally:
        con.close()

    monkeypatch.setattr(runner, "NB_DATA", tmp_path)
    first = runner.load_split("v2", max_rows=3)
    second = runner.load_split("v2", max_rows=3)
    assert first == second
    assert [(r["meal_description"], r["energy"]) for r in first] == [
        ("alpha bowl", 200.0),
        ("alpha bowl", 250.0),
        ("beta bowl", 400.0),
    ]


def test_load_split_parameterizes_parquet_path_and_limit(monkeypatch, tmp_path):
    import duckdb

    filename = "split' OR '1'='1.parquet"
    parquet_path = tmp_path / filename
    con = duckdb.connect(":memory:")
    try:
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
                ("zeta bowl", 40.0, 10.0, 300.0, 15.0),
                ("alpha bowl", 20.0, 5.0, 200.0, 10.0),
                ("beta bowl", 50.0, 12.0, 400.0, 20.0),
            ],
        )
        con.table("meals").write_parquet(str(parquet_path))
    finally:
        con.close()

    monkeypatch.setattr(runner, "NB_DATA", tmp_path)
    monkeypatch.setitem(runner.SPLIT_PATHS, "quoted", filename)

    limited = runner.load_split("quoted", max_rows=2)
    assert limited == [
        {"meal_description": "alpha bowl", "carb": 20.0, "fat": 5.0, "energy": 200.0, "protein": 10.0},
        {"meal_description": "beta bowl", "carb": 50.0, "fat": 12.0, "energy": 400.0, "protein": 20.0},
    ]

    all_rows = runner.load_split("quoted", max_rows=None)
    assert [r["meal_description"] for r in all_rows] == ["alpha bowl", "beta bowl", "zeta bowl"]
