"""Offline unit tests for nutrition raw evidence persistence and --rescore verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import nutribench_core as core
import nutribench_http
import nutribench_runner as base_runner
import nutribench_runner_cloud as cloud_runner
import nutribench_runner_cot as cot_runner
import nutribench_runner_rag as rag_runner
import pytest
from off_retriever import Product

_SAMPLE_ROWS = [
    {
        "meal_description": "200g grilled chicken breast with 150g steamed white rice",
        "energy": 520.0,
        "protein": 64.0,
        "carb": 42.0,
        "fat": 8.0,
    },
    {
        "meal_description": "1 cup rolled oats with 1 banana",
        "energy": 410.0,
        "protein": 12.0,
        "carb": 74.0,
        "fat": 7.0,
    },
]


def _forbid_network_and_corpus(monkeypatch: pytest.MonkeyPatch, mod: object) -> None:
    """Fail immediately if a runner tries to touch network, model, corpus, or OFF during --rescore."""

    def _boom(*_args, **_kwargs):
        raise AssertionError("offline --rescore must not perform network, model, or corpus calls")

    monkeypatch.setattr(mod, "load_split", _boom)
    if hasattr(mod, "_post_json"):
        monkeypatch.setattr(mod, "_post_json", _boom)
    if hasattr(mod, "retrieve_for_rows"):
        monkeypatch.setattr(mod, "retrieve_for_rows", _boom)
    if hasattr(mod, "retrieve_for_row"):
        monkeypatch.setattr(mod, "retrieve_for_row", _boom)
    if hasattr(mod, "httpx"):
        monkeypatch.setattr(mod.httpx, "Client", _boom)


def test_base_runner_output_without_slice_file_and_offline_rescore(monkeypatch, tmp_path, capsys):
    """Base runner persists untruncated raw text, reasoning, and HTTP retries without --slice-file."""
    long_thinking = "step " * 140  # >600 chars, must not be truncated
    long_raw = json.dumps(
        {
            "energy": 500,
            "protein": 60,
            "carb": 40,
            "fat": 8,
            "note": "x" * 350,
        }
    )
    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, json={"error": "temporary"}, headers={"Retry-After": "0"})
        if attempts["count"] == 2:
            return httpx.Response(200, json={"response": long_raw, "thinking": long_thinking})
        return httpx.Response(200, json={"response": "not valid json " + "y" * 260, "thinking": ""})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    monkeypatch.setattr(base_runner, "get_http_client", lambda: client)
    monkeypatch.setattr(base_runner, "OLLAMA_BASE_URL", "http://192.0.2.10:11434")
    monkeypatch.setattr(base_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    out_path = tmp_path / "base_evidence.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner.py",
            "--model",
            "local-test-model",
            "--split",
            "v2",
            "--max-rows",
            "2",
            "--output",
            str(out_path),
        ],
    )
    try:
        assert base_runner.main() == 0
    finally:
        client.close()

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["suite"] == "nutrition"
    assert doc["runner"] == "base"
    assert doc["model"] == "local-test-model"
    assert len(doc["rows"]) == 2

    row0, row1 = doc["rows"]
    assert row0["raw_text"] == long_raw
    assert row0["reasoning"] == long_thinking
    assert len(row0["retries"]) == 1
    assert row0["retries"][0]["kind"] == "http_retry"
    assert row0["retries"][0]["attempt"] == 1
    assert row0["parsed"] is True
    assert row1["raw_text"] == "not valid json " + "y" * 260
    assert row1["parsed"] is False
    assert doc["summary"]["parsed_rows"] == 1
    assert doc["summary"]["total_rows"] == 2

    # Offline --rescore must succeed with zero network/model/corpus calls.
    capsys.readouterr()
    _forbid_network_and_corpus(monkeypatch, base_runner)
    monkeypatch.setattr(sys, "argv", ["nutribench_runner.py", "--rescore", str(out_path)])
    assert base_runner.main() == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["summary"] == doc["summary"]

    # Mutating stored summary causes --rescore to exit non-zero.
    mutated = tmp_path / "base_mutated.json"
    doc["summary"]["parse_rate"] = 0.99
    mutated.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nutribench_runner.py", "--rescore", str(mutated)])
    assert base_runner.main() == 1
    assert "does not match offline re-grade" in capsys.readouterr().err


def test_base_runner_rescore_legacy_slice_file(monkeypatch, capsys):
    """Base runner can offline re-grade the committed frozen slice JSON paired with its CSV."""
    suite_dir = Path(base_runner.__file__).resolve().parent
    frozen_json = suite_dir / "results" / "nemotron-3-nano-base.json"
    slice_csv = suite_dir / "eval_prompts_nutribench.csv"

    _forbid_network_and_corpus(monkeypatch, base_runner)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner.py",
            "--rescore",
            str(frozen_json),
            "--slice-file",
            str(slice_csv),
        ],
    )
    assert base_runner.main() == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["summary"]["total_rows"] == 30
    assert rescored["summary"]["parsed_rows"] == 30
    assert rescored["summary"]["parse_rate"] == pytest.approx(1.0)


def test_cot_runner_output_persists_untruncated_reasoning_and_rescores(monkeypatch, tmp_path, capsys):
    """CoT runner persists full untruncated reasoning (>500 chars) and round-trips via --rescore."""
    long_reasoning = "calculate macros carefully " * 25  # >650 chars
    raw_0 = json.dumps(
        {
            "reasoning": long_reasoning,
            "energy": 515,
            "protein": 62,
            "carb": 41,
            "fat": 8,
        }
    )
    raw_1 = json.dumps(
        {
            "reasoning": "oats 300 kcal plus banana 105 kcal",
            "energy": 405,
            "protein": 11,
            "carb": 72,
            "fat": 7,
        }
    )
    responses = iter([raw_0, raw_1])

    monkeypatch.setattr(
        cot_runner, "_post_json", lambda url, payload, *, headers=None, timeout: {"response": next(responses)}
    )
    monkeypatch.setattr(cot_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    out_path = tmp_path / "cot_evidence.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner_cot.py",
            "--model",
            "cot-test-model",
            "--split",
            "v2",
            "--max-rows",
            "2",
            "--show-reasoning",
            "--output",
            str(out_path),
        ],
    )
    assert cot_runner.main() == 0

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["runner"] == "cot"
    assert doc["rows"][0]["raw_text"] == raw_0
    assert doc["rows"][0]["reasoning"] == long_reasoning
    assert len(doc["rows"][0]["reasoning"]) > 500
    assert doc["summary"]["reasoning_words"]["max"] == len(long_reasoning.split())

    # Offline --rescore round-trip
    capsys.readouterr()
    _forbid_network_and_corpus(monkeypatch, cot_runner)
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_cot.py", "--rescore", str(out_path)])
    assert cot_runner.main() == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["summary"] == doc["summary"]

    # Mutated reasoning_words summary fails --rescore
    doc["summary"]["reasoning_words"]["max"] = 1
    out_path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_cot.py", "--rescore", str(out_path)])
    assert cot_runner.main() == 1
    assert "does not match offline re-grade" in capsys.readouterr().err


def test_rag_runner_output_persists_retrieved_candidates_and_rescores(monkeypatch, tmp_path, capsys):
    """RAG runner persists retrieved OFF candidates, keywords, raw text, and round-trips via --rescore."""
    products = [
        Product(
            name="Chicken Breast",
            brand="Farm",
            barcode="000111222",
            kcal_100g=165.0,
            protein_g_100g=31.0,
            carbs_g_100g=0.0,
            fat_g_100g=3.6,
        ),
        Product(
            name="White Rice",
            brand="GrainCo",
            barcode="000333444",
            kcal_100g=130.0,
            protein_g_100g=2.7,
            carbs_g_100g=28.2,
            fat_g_100g=0.3,
        ),
    ]
    raw_0 = '{"energy": 525, "protein": 65, "carb": 43, "fat": 8}'
    raw_1 = '{"energy": 400, "protein": 12, "carb": 75, "fat": 7}'
    responses = iter([raw_0, raw_1])

    monkeypatch.setattr(
        rag_runner,
        "retrieve_for_row",
        lambda desc: (products, ["chicken breast", "white rice"]) if "chicken" in desc else ([], ["oats"]),
    )
    monkeypatch.setattr(
        rag_runner, "_post_json", lambda url, payload, *, headers=None, timeout: {"response": next(responses)}
    )
    monkeypatch.setattr(rag_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    out_path = tmp_path / "rag_evidence.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner_rag.py",
            "--model",
            "rag-test-model",
            "--split",
            "v2",
            "--max-rows",
            "2",
            "--output",
            str(out_path),
        ],
    )
    assert rag_runner.main() == 0

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["runner"] == "rag"
    assert doc["rows"][0]["keywords"] == ["chicken breast", "white rice"]
    assert len(doc["rows"][0]["retrieved_candidates"]) == 2
    assert doc["rows"][0]["retrieved_candidates"][0]["barcode"] == "000111222"
    assert doc["rows"][0]["retrieved_candidates"][0]["kcal_100g"] == pytest.approx(165.0)
    assert "Chicken Breast" in doc["rows"][0]["retrieved_candidates"][0]["prompt_line"]
    assert doc["rows"][1]["retrieved_candidates"] == []
    assert doc["summary"]["candidates_per_row"] == {"mean": 1.0, "min": 0, "max": 2}

    # Offline --rescore round-trip with zero network, model, or OFF calls
    capsys.readouterr()
    _forbid_network_and_corpus(monkeypatch, rag_runner)
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_rag.py", "--rescore", str(out_path)])
    assert rag_runner.main() == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["summary"] == doc["summary"]

    # Mutated candidate stats fail --rescore
    doc["summary"]["candidates_per_row"]["max"] = 99
    out_path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_rag.py", "--rescore", str(out_path)])
    assert rag_runner.main() == 1
    assert "does not match offline re-grade" in capsys.readouterr().err


def test_cloud_runner_output_persists_reasoning_retries_and_rescores_without_provider(
    monkeypatch, tmp_path, capsys
):
    """Cloud runner persists untruncated raw text, reasoning, HTTP+parse retries, and rescores without --provider."""
    long_reasoning = "hidden chain of thought " * 25
    long_bad_first = "sorry I cannot format JSON " * 12  # >300 chars
    long_bad_second = "still not valid json " * 15  # >300 chars
    good_json = '{"energy": 510, "protein": 63, "carb": 41, "fat": 8}'

    call_idx = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        call_idx["n"] += 1
        # Row 1: transient 429 -> parse fail on first prompt -> valid JSON on strict retry
        if call_idx["n"] == 1:
            return httpx.Response(429, json={"error": "rate limited"}, headers={"Retry-After": "0"})
        if call_idx["n"] == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": long_bad_first, "reasoning_content": "first rsn"}}]
                },
            )
        if call_idx["n"] == 3:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": good_json, "reasoning_content": long_reasoning}}]},
            )
        # Row 2: both attempts fail to parse; untruncated text must be stored
        if call_idx["n"] == 4:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "<thought>t1</thought>" + long_bad_first}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "<thought>t2</thought>" + long_bad_second}}]},
        )

    transport = httpx.MockTransport(_handler)
    real_client_cls = httpx.Client
    monkeypatch.setattr(
        cloud_runner.httpx,
        "Client",
        lambda *args, **kwargs: real_client_cls(transport=transport),
    )
    monkeypatch.setenv("POOLSIDE_API_KEY", "test-key")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    out_path = tmp_path / "cloud_evidence.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner_cloud.py",
            "--provider",
            "poolside",
            "--split",
            "v2",
            "--max-rows",
            "2",
            "--concurrency",
            "1",
            "--output",
            str(out_path),
        ],
    )
    assert cloud_runner.main() == 0

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["runner"] == "cloud"
    assert len(doc["rows"]) == 2

    row0, row1 = doc["rows"]
    assert row0["raw_text"] == good_json
    assert row0["raw_content"] == good_json
    assert row0["reasoning"] == long_reasoning
    retry_kinds_0 = [r["kind"] for r in row0["retries"]]
    assert retry_kinds_0 == ["http_retry", "parse_retry"]
    assert row0["retries"][1]["first_raw_text"] == long_bad_first
    assert row0["retries"][1]["first_reasoning"] == "first rsn"

    # Row 2 failed after retry: raw_text and raw_content must be untruncated (not sliced to 80 chars)
    assert row1["parsed"] is False
    assert row1["raw_text"] == long_bad_second.strip()
    assert row1["raw_content"] == "<thought>t2</thought>" + long_bad_second
    assert row1["reasoning"] == "t2"
    assert row1["retries"][0]["kind"] == "parse_retry"
    assert row1["retries"][0]["first_raw_text"] == long_bad_first.strip()
    assert row1["retries"][0]["first_raw_content"] == "<thought>t1</thought>" + long_bad_first

    # Offline --rescore requires neither --provider nor any API key env var
    capsys.readouterr()
    monkeypatch.delenv("POOLSIDE_API_KEY", raising=False)
    _forbid_network_and_corpus(monkeypatch, cloud_runner)
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_cloud.py", "--rescore", str(out_path)])
    assert cloud_runner.main() == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["summary"] == doc["summary"]

    # Mutated row grade fails --rescore
    doc["rows"][0]["grade"]["passed"] = False
    out_path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_cloud.py", "--rescore", str(out_path)])
    assert cloud_runner.main() == 1
    assert "does not match offline re-grade" in capsys.readouterr().err


def test_rescore_error_handling_and_cli_validation(monkeypatch, tmp_path, capsys):
    """Verify malformed files, runner mismatches, and invalid CLI flag combinations exit non-zero."""
    missing = tmp_path / "missing.json"
    assert base_runner.rescore_artifact(missing, expected_runner="base") == 1
    assert "failed to rescore" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert base_runner.rescore_artifact(bad_json, expected_runner="base") == 1
    assert "failed to rescore" in capsys.readouterr().err

    wrong_runner = tmp_path / "wrong_runner.json"
    wrong_runner.write_text(
        json.dumps({"runner": "cot", "rows": [], "summary": core.build_run_summary(core.RunMetrics())}),
        encoding="utf-8",
    )
    assert base_runner.rescore_artifact(wrong_runner, expected_runner="rag") == 1
    assert "does not match expected" in capsys.readouterr().err

    # --rescore cannot be combined with --output
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner.py", "--rescore", str(wrong_runner), "--output", str(tmp_path / "o.json")],
    )
    with pytest.raises(SystemExit) as exc_info:
        base_runner.main()
    assert exc_info.value.code == 2

    # Cloud runner still requires --provider when --rescore is not set
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_cloud.py", "--max-rows", "1"])
    with pytest.raises(SystemExit) as exc_info:
        cloud_runner.main()
    assert exc_info.value.code == 2
    nutribench_http.close_http_client()
