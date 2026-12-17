"""Offline unit tests for tools/provenance.py integration in suites/nutrition/ and scoreboard integrity.

Covers:
- suites/nutrition/nutribench_runner.py (base Ollama runner: split + slice-file modes)
- suites/nutrition/nutribench_runner_cloud.py (OpenAI-compatible cloud runner)
- suites/nutrition/nutribench_runner_cot.py (CoT Ollama runner)
- suites/nutrition/nutribench_runner_rag.py (RAG Ollama runner)
- suites/nutrition/results/scoreboard.json date and corpus consistency

All tests run completely offline using RFC 5737 documentation addresses (192.0.2.x)
and example.com with zero live network, model server, or corpus downloads.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import corpus_freeze
import httpx
import nutribench_runner as base_runner
import nutribench_runner_cloud as cloud_runner
import nutribench_runner_cot as cot_runner
import nutribench_runner_rag as rag_runner
import pytest
import sample_nutribench
from nutribench_core import CloudProvider
from off_retriever import Product
from provenance import PROVENANCE_SCHEMA_VERSION, REDACTED

ROOT = Path(__file__).resolve().parents[1]
NUTRITION_DIR = ROOT / "suites" / "nutrition"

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

_OK_BASE_JSON = '{"energy": 510, "protein": 62, "carb": 41, "fat": 8}'
_OK_COT_JSON = '{"reasoning": "chicken plus rice", "energy": 510, "protein": 62, "carb": 41, "fat": 8}'


def _http_error(status: int, url: str, body: str) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", url)
    resp = httpx.Response(status, text=body, request=req)
    return httpx.HTTPStatusError(f"{status} Error: {body}", request=req, response=resp)


def _assert_valid_provenance(
    prov: dict[str, Any],
    *,
    model: str,
    expected_runner: str,
    expected_endpoint: str,
) -> None:
    assert prov["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert prov["suite"] == "nutrition"
    assert prov["model"] == model
    assert prov["endpoint"] == expected_endpoint
    assert isinstance(prov["timestamp_utc"], str) and prov["timestamp_utc"].endswith("Z")
    assert prov["assay_git_sha"] is None or (
        isinstance(prov["assay_git_sha"], str) and len(prov["assay_git_sha"]) == 40
    )
    assert isinstance(prov["corpus_sha256"], str) and len(prov["corpus_sha256"]) == 64
    assert isinstance(prov["prompt_sha256"], str) and len(prov["prompt_sha256"]) == 64
    assert isinstance(prov["decoding"], dict)
    assert isinstance(prov["runner_params"], dict)
    assert prov["runner_params"]["runner"] == expected_runner


# ---------------------------------------------------------------- CLI & standalone help


@pytest.mark.parametrize(
    "script_name",
    [
        "nutribench_runner.py",
        "nutribench_runner_cloud.py",
        "nutribench_runner_cot.py",
        "nutribench_runner_rag.py",
    ],
)
def test_standalone_scripts_expose_decoding_and_output_flags(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(NUTRITION_DIR / script_name), "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for flag in ("--temperature", "--seed", "--allow-nondeterministic", "--allow-unfrozen", "--output"):
        assert flag in proc.stdout, f"{script_name} --help missing {flag}"


@pytest.mark.parametrize(
    ("mod", "base_argv"),
    [
        (base_runner, ["nutribench_runner.py", "--model", "local-test"]),
        (cot_runner, ["nutribench_runner_cot.py", "--model", "local-test"]),
        (rag_runner, ["nutribench_runner_rag.py", "--model", "local-test"]),
        (cloud_runner, ["nutribench_runner_cloud.py", "--provider", "openai"]),
    ],
    ids=["base", "cot", "rag", "cloud"],
)
def test_cli_decoding_guards_reject_nondeterministic_without_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    mod: Any,
    base_argv: list[str],
) -> None:
    monkeypatch.setattr(sys, "argv", [*base_argv, "--temperature", "0.5"])
    with pytest.raises(SystemExit) as exc_temp:
        mod._parse_args()
    assert exc_temp.value.code == 2

    monkeypatch.setattr(sys, "argv", [*base_argv, "--seed", "none"])
    with pytest.raises(SystemExit) as exc_seed:
        mod._parse_args()
    assert exc_seed.value.code == 2

    monkeypatch.setattr(
        sys, "argv", [*base_argv, "--temperature", "0.4", "--seed", "none", "--allow-nondeterministic"]
    )
    parsed = mod._parse_args()
    args = parsed[1] if isinstance(parsed, tuple) else parsed
    assert args.temperature == 0.4
    assert args.seed is None
    assert args.allow_nondeterministic is True


# ---------------------------------------------------------------- base runner


def test_base_runner_outbound_decoding_provenance_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, payload: dict[str, Any], *, headers: Any = None, timeout: float
    ) -> dict[str, Any]:
        seen_payloads.append(dict(payload))
        return {"response": _OK_BASE_JSON}

    monkeypatch.setattr(
        base_runner,
        "OLLAMA_BASE_URL",
        "https://user:secretpass@192.0.2.11:11434?api_key=demo-query-secret",
    )
    monkeypatch.setattr(base_runner, "_post_json", fake_post)
    monkeypatch.setattr(base_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    out_path = tmp_path / "base_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner.py",
            "--model",
            "example-local-model",
            "--split",
            "v2",
            "--max-rows",
            "2",
            "--output",
            str(out_path),
        ],
    )
    assert base_runner.main() == 0

    assert len(seen_payloads) == 2
    for payload in seen_payloads:
        assert payload["options"]["temperature"] == 0.0
        assert payload["options"]["seed"] == 0

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    _assert_valid_provenance(
        prov,
        model="example-local-model",
        expected_runner="base",
        expected_endpoint="https://192.0.2.11:11434",
    )
    dumped = json.dumps(prov)
    assert "secretpass" not in dumped
    assert "demo-query-secret" not in dumped
    assert prov["decoding"] == {
        "temperature": 0.0,
        "seed": 0,
        "allow_nondeterministic": False,
        "seed_applied": True,
        "temperature_applied": True,
        "reason": None,
    }


def test_base_runner_provider_fallback_on_http_400_seed_and_reuses_degraded_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_options: list[dict[str, Any]] = []
    private_host = ".".join(("ollama", "internal"))

    def fake_post(
        url: str, payload: dict[str, Any], *, headers: Any = None, timeout: float
    ) -> dict[str, Any]:
        opts = dict(payload.get("options", {}))
        seen_options.append(opts)
        if "seed" in opts:
            raise _http_error(
                400,
                url,
                f"Unsupported parameter: seed is not supported on http://{private_host}:11434",
            )
        return {"response": _OK_BASE_JSON}

    monkeypatch.setattr(base_runner, "OLLAMA_BASE_URL", f"http://{private_host}:11434")
    monkeypatch.setattr(base_runner, "_post_json", fake_post)
    monkeypatch.setattr(base_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    out_path = tmp_path / "base_fallback.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner.py",
            "--model",
            "example-local-model",
            "--max-rows",
            "2",
            "--output",
            str(out_path),
        ],
    )
    assert base_runner.main() == 0

    # Row 1 tries with seed, degrades on 400, retries without seed; row 2 skips seed immediately.
    assert len(seen_options) == 3
    assert seen_options[0]["seed"] == 0 and seen_options[0]["temperature"] == 0.0
    assert "seed" not in seen_options[1] and seen_options[1]["temperature"] == 0.0
    assert "seed" not in seen_options[2] and seen_options[2]["temperature"] == 0.0

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    assert prov["endpoint"] == f"http://{REDACTED}:11434/api/generate"
    assert prov["decoding"]["seed_applied"] is False
    assert prov["decoding"]["temperature_applied"] is True
    assert prov["decoding"]["reason"] is not None
    assert "HTTP 400" in prov["decoding"]["reason"]
    assert private_host not in json.dumps(prov)


def test_base_runner_slice_file_output_includes_provenance_and_redacts_user_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    slice_file = NUTRITION_DIR / "eval_prompts_nutribench.csv"
    seen_payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, payload: dict[str, Any], *, headers: Any = None, timeout: float
    ) -> dict[str, Any]:
        seen_payloads.append(dict(payload))
        return {"response": _OK_BASE_JSON}

    monkeypatch.setattr(base_runner, "OLLAMA_BASE_URL", "http://192.0.2.12:11434")
    monkeypatch.setattr(base_runner, "_post_json", fake_post)

    out_path = tmp_path / "slice_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner.py",
            "--model",
            "example-local-model",
            "--no-think",
            "--seed",
            "42",
            "--slice-file",
            str(slice_file),
            "--output",
            str(out_path),
        ],
    )
    assert base_runner.main() == 0
    assert all(p["options"]["seed"] == 42 and p["options"]["temperature"] == 0.0 for p in seen_payloads)

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    _assert_valid_provenance(
        prov,
        model="example-local-model",
        expected_runner="base",
        expected_endpoint="http://192.0.2.12:11434/api/generate",
    )
    assert prov["corpus_sha256"] == hashlib.sha256(slice_file.read_bytes()).hexdigest()
    assert prov["decoding"]["seed"] == 42
    assert prov["runner_params"]["think"] is False


# ---------------------------------------------------------------- CoT runner


def test_cot_runner_decoding_fallback_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_options: list[dict[str, Any]] = []

    def fake_post(
        url: str, payload: dict[str, Any], *, headers: Any = None, timeout: float
    ) -> dict[str, Any]:
        opts = dict(payload.get("options", {}))
        seen_options.append(opts)
        if "seed" in opts:
            raise _http_error(422, url, '{"error": "unknown field: seed is not allowed"}')
        return {"response": _OK_COT_JSON}

    monkeypatch.setattr(cot_runner, "OLLAMA_BASE_URL", "http://192.0.2.13:11434?token=secret-tok")
    monkeypatch.setattr(cot_runner, "_post_json", fake_post)
    monkeypatch.setattr(cot_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    out_path = tmp_path / "cot_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cot.py", "--model", "cot-model", "--max-rows", "2", "--output", str(out_path)],
    )
    assert cot_runner.main() == 0

    assert len(seen_options) == 3
    assert seen_options[0]["seed"] == 0 and seen_options[0]["temperature"] == 0.0
    assert "seed" not in seen_options[1]
    assert "seed" not in seen_options[2]

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    _assert_valid_provenance(
        prov,
        model="cot-model",
        expected_runner="cot",
        expected_endpoint="http://192.0.2.13:11434",
    )
    assert "secret-tok" not in json.dumps(prov)
    assert prov["decoding"]["seed_applied"] is False
    assert prov["decoding"]["temperature_applied"] is True
    assert "HTTP 422" in (prov["decoding"]["reason"] or "")


# ---------------------------------------------------------------- RAG runner


def test_rag_runner_decoding_nondeterministic_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_options: list[dict[str, Any]] = []

    def fake_post(
        url: str, payload: dict[str, Any], *, headers: Any = None, timeout: float
    ) -> dict[str, Any]:
        seen_options.append(dict(payload.get("options", {})))
        return {"response": _OK_BASE_JSON}

    sample_product = Product(
        name="Chicken Breast",
        brand="ExampleFarm",
        barcode="000111222",
        kcal_100g=165.0,
        protein_g_100g=31.0,
        carbs_g_100g=0.0,
        fat_g_100g=3.6,
    )
    monkeypatch.setattr(rag_runner, "OLLAMA_BASE_URL", "http://192.0.2.14:11434?key=supersecret")
    monkeypatch.setattr(rag_runner, "_post_json", fake_post)
    monkeypatch.setattr(rag_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))
    monkeypatch.setattr(rag_runner, "retrieve_for_row", lambda desc: ([sample_product], ["chicken"]))

    out_path = tmp_path / "rag_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner_rag.py",
            "--model",
            "rag-model",
            "--max-rows",
            "2",
            "--temperature",
            "0.25",
            "--seed",
            "none",
            "--allow-nondeterministic",
            "--output",
            str(out_path),
        ],
    )
    assert rag_runner.main() == 0

    assert len(seen_options) == 2
    for opts in seen_options:
        assert opts["temperature"] == 0.25
        assert "seed" not in opts

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    _assert_valid_provenance(
        prov,
        model="rag-model",
        expected_runner="rag",
        expected_endpoint="http://192.0.2.14:11434",
    )
    assert "supersecret" not in json.dumps(prov)
    assert prov["decoding"] == {
        "temperature": 0.25,
        "seed": None,
        "allow_nondeterministic": True,
        "seed_applied": False,
        "temperature_applied": True,
        "reason": None,
    }


# ---------------------------------------------------------------- Cloud runner


def test_cloud_runner_decoding_fallback_seed_and_temperature_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_bodies: list[dict[str, Any]] = []
    fake_api_key = "sk-" + "a" * 28

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if "seed" in body:
            return httpx.Response(
                400,
                text=f'{{"error": "Unsupported parameter: seed is not supported (key={fake_api_key})"}}',
                request=request,
            )
        if "temperature" in body:
            return httpx.Response(
                400,
                text='{"error": "temperature: only the default value is supported"}',
                request=request,
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": _OK_BASE_JSON}}]},
            request=request,
        )

    test_provider = CloudProvider(
        name="openai",
        base_url="https://user:secretpass@192.0.2.15:8443/v1?api_key=querysecret",
        default_model="example-reasoning-1",
        api_key_env="OPENAI_API_KEY",
        max_tokens=300,
    )
    monkeypatch.setitem(cloud_runner.PROVIDERS, "openai", test_provider)
    monkeypatch.setenv("OPENAI_API_KEY", fake_api_key)
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))

    transport = httpx.MockTransport(handler)
    real_client_cls = httpx.Client
    monkeypatch.setattr(
        cloud_runner.httpx,
        "Client",
        lambda *args, **kwargs: real_client_cls(transport=transport),
    )

    out_path = tmp_path / "cloud_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner_cloud.py",
            "--provider",
            "openai",
            "--concurrency",
            "1",
            "--max-rows",
            "2",
            "--output",
            str(out_path),
        ],
    )
    assert cloud_runner.main() == 0

    # Row 1: tries {temperature, seed} -> 400 seed -> tries {temperature} -> 400 temp -> tries {} -> 200.
    # Row 2: reuses degraded decoding -> sends {} directly -> 200.
    assert len(seen_bodies) == 4
    assert seen_bodies[0]["temperature"] == 0.0 and seen_bodies[0]["seed"] == 0
    assert "seed" not in seen_bodies[1] and seen_bodies[1]["temperature"] == 0.0
    assert "seed" not in seen_bodies[2] and "temperature" not in seen_bodies[2]
    assert "seed" not in seen_bodies[3] and "temperature" not in seen_bodies[3]

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    _assert_valid_provenance(
        prov,
        model="example-reasoning-1",
        expected_runner="cloud",
        expected_endpoint="https://192.0.2.15:8443/v1",
    )
    dumped = json.dumps(prov)
    assert "secretpass" not in dumped
    assert "querysecret" not in dumped
    assert fake_api_key not in dumped
    assert prov["decoding"]["seed_applied"] is False
    assert prov["decoding"]["temperature_applied"] is False
    assert prov["decoding"]["reason"] is not None
    assert "HTTP 400" in prov["decoding"]["reason"]


# ---------------------------------------------------------------- Scoreboard consistency


def test_nutrition_scoreboard_dates_and_corpus_separation() -> None:
    scoreboard = json.loads((NUTRITION_DIR / "results" / "scoreboard.json").read_text(encoding="utf-8"))
    measurements = scoreboard["measurements"]
    by_model = {m["model"]: m for m in measurements}

    historical_models = {
        "mistral-small:24b": ("35%", "15.6% energy with a scratchpad"),
        "qwen2.5:32b": ("53%", ""),
        "llama3.2:3b": ("~53%", ""),
        "poolside/laguna-xs.2": ("30.8%", ""),
        "poolside/laguna-m.1": ("32.5%", "17.7% energy"),
    }
    stratified_model = "nemotron-3-nano:30b-a3b-q4_K_M"
    expected_frozen_sha = hashlib.sha256(
        (NUTRITION_DIR / "eval_prompts_nutribench.csv").read_bytes()
    ).hexdigest()

    # No misdated 2026-08 entries remain.
    for entry in measurements:
        assert not str(entry["measured"]).startswith("2026-08"), f"stale 2026-08 date on {entry['model']}"

    # Five May 2026 historical runs are dated 2026-05-08/2026-05-09, keep published scores,
    # and carry distinct unstratified corpus metadata separated from the 2026-11-18 frozen slice.
    for model, (expected_value, expected_detail) in historical_models.items():
        entry = by_model[model]
        assert entry["measured"] in {"2026-05-08", "2026-05-09"}
        assert entry["value"] == expected_value
        assert entry.get("detail", "") == expected_detail
        assert entry.get("corpus") and entry["corpus"] != expected_frozen_sha
        assert "unstratified" in entry["corpus"].lower()
        assert "unstratified" in entry["caveat"].lower()
        assert "not directly comparable" in entry["caveat"].lower()

    # The 2026-11-18 stratified frozen-slice entry keeps its exact score and corpus SHA-256.
    stratified = by_model[stratified_model]
    assert stratified["measured"] == "2026-11-18"
    assert stratified["value"] == "55.2%"
    assert stratified["corpus"] == expected_frozen_sha
    assert "stratified" in stratified["caveat"].lower()

    # Scoreboard generator check passes cleanly.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "scoreboard.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ---------------------------------------------------------------- Corpus freeze & precision


def _stage_nutrition_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Copy the nutrition corpus inputs, sidecar, and manifest into an isolated temp repo."""
    repo = tmp_path / "repo"
    suite_dir = repo / "suites" / "nutrition"
    tools_dir = repo / "tools"
    suite_dir.mkdir(parents=True)
    tools_dir.mkdir(parents=True)
    for rel in (
        "eval_prompts_nutribench.csv",
        "eval_prompts_realworld.csv",
        "corpus.sha256",
    ):
        shutil.copy2(NUTRITION_DIR / rel, suite_dir / rel)
    manifest = tools_dir / "corpus_manifest.json"
    shutil.copy2(ROOT / "tools" / "corpus_manifest.json", manifest)
    return repo, manifest


def _configure_offline_runner(
    monkeypatch: pytest.MonkeyPatch,
    runner_kind: str,
    out_path: Path,
    *,
    allow_unfrozen: bool,
    slice_file: Path | None = None,
) -> Any:
    """Wire offline stubs and sys.argv for one of the four nutrition runners."""
    extra = ["--allow-unfrozen"] if allow_unfrozen else []
    if runner_kind == "base":
        monkeypatch.setattr(base_runner, "OLLAMA_BASE_URL", "http://192.0.2.21:11434")
        monkeypatch.setattr(
            base_runner,
            "_post_json",
            lambda url, payload, *, headers=None, timeout: {"response": _OK_BASE_JSON},
        )
        if slice_file is not None:
            argv = [
                "nutribench_runner.py",
                "--model",
                "freeze-test-model",
                "--slice-file",
                str(slice_file),
                "--output",
                str(out_path),
                *extra,
            ]
        else:
            monkeypatch.setattr(base_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))
            argv = [
                "nutribench_runner.py",
                "--model",
                "freeze-test-model",
                "--max-rows",
                "2",
                "--output",
                str(out_path),
                *extra,
            ]
        monkeypatch.setattr(sys, "argv", argv)
        return base_runner

    if runner_kind == "cot":
        monkeypatch.setattr(cot_runner, "OLLAMA_BASE_URL", "http://192.0.2.22:11434")
        monkeypatch.setattr(
            cot_runner,
            "_post_json",
            lambda url, payload, *, headers=None, timeout: {"response": _OK_COT_JSON},
        )
        monkeypatch.setattr(cot_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "nutribench_runner_cot.py",
                "--model",
                "freeze-test-model",
                "--max-rows",
                "2",
                "--output",
                str(out_path),
                *extra,
            ],
        )
        return cot_runner

    if runner_kind == "rag":
        sample_product = Product(
            name="Chicken Breast",
            brand="ExampleFarm",
            barcode="000111222",
            kcal_100g=165.0,
            protein_g_100g=31.0,
            carbs_g_100g=0.0,
            fat_g_100g=3.6,
        )
        monkeypatch.setattr(rag_runner, "OLLAMA_BASE_URL", "http://192.0.2.23:11434")
        monkeypatch.setattr(
            rag_runner,
            "_post_json",
            lambda url, payload, *, headers=None, timeout: {"response": _OK_BASE_JSON},
        )
        monkeypatch.setattr(rag_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))
        monkeypatch.setattr(rag_runner, "retrieve_for_row", lambda desc: ([sample_product], ["chicken"]))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "nutribench_runner_rag.py",
                "--model",
                "freeze-test-model",
                "--max-rows",
                "2",
                "--output",
                str(out_path),
                *extra,
            ],
        )
        return rag_runner

    assert runner_kind == "cloud"
    test_provider = CloudProvider(
        name="openai",
        base_url="https://192.0.2.24:8443/v1",
        default_model="freeze-test-cloud",
        api_key_env="OPENAI_API_KEY",
        max_tokens=300,
    )
    monkeypatch.setitem(cloud_runner.PROVIDERS, "openai", test_provider)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: list(_SAMPLE_ROWS))
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"choices": [{"message": {"content": _OK_BASE_JSON}}]},
            request=request,
        )
    )
    real_client_cls = httpx.Client
    monkeypatch.setattr(
        cloud_runner.httpx,
        "Client",
        lambda *args, **kwargs: real_client_cls(transport=transport),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner_cloud.py",
            "--provider",
            "openai",
            "--concurrency",
            "1",
            "--max-rows",
            "2",
            "--output",
            str(out_path),
            *extra,
        ],
    )
    return cloud_runner


@pytest.mark.parametrize("runner_kind", ["base", "cot", "rag", "cloud"])
@pytest.mark.parametrize("mutation", ["sub_hundredth_float", "single_byte_realworld"])
def test_nutrition_runners_fail_closed_on_drift_and_record_frozen_flag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    runner_kind: str,
    mutation: str,
) -> None:
    """All four nutrition runners fail closed on corpus drift and record frozen=false with --allow-unfrozen."""
    repo, manifest = _stage_nutrition_repo(tmp_path)
    monkeypatch.setattr(corpus_freeze, "REPO_ROOT", repo)
    monkeypatch.setattr(corpus_freeze, "DEFAULT_MANIFEST", manifest)

    # Verified run on unmodified corpus succeeds and records frozen=True.
    verified_out = tmp_path / f"{runner_kind}_{mutation}_verified.json"
    mod = _configure_offline_runner(monkeypatch, runner_kind, verified_out, allow_unfrozen=False)
    assert mod.main() == 0
    verified_doc = json.loads(verified_out.read_text(encoding="utf-8"))
    assert verified_doc["provenance"]["frozen"] is True
    assert verified_doc["provenance"]["corpus_freeze"]["frozen"] is True
    assert verified_doc["provenance"]["corpus_freeze"]["status"] == "verified"
    assert verified_doc["run_config"]["frozen"] is True

    # Mutate either a sub-hundredth float in nutribench CSV or a single byte in realworld CSV.
    if mutation == "sub_hundredth_float":
        target = repo / "suites" / "nutrition" / "eval_prompts_nutribench.csv"
        original = target.read_text(encoding="utf-8")
        assert '"12.33"' in original
        target.write_text(original.replace('"12.33"', '"12.331"', 1), encoding="utf-8")
    else:
        target = repo / "suites" / "nutrition" / "eval_prompts_realworld.csv"
        raw = target.read_bytes()
        target.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0x01]))

    # Without --allow-unfrozen, runner exits 2 before any model or split call.
    capsys.readouterr()
    failed_out = tmp_path / f"{runner_kind}_{mutation}_failed.json"
    mod = _configure_offline_runner(monkeypatch, runner_kind, failed_out, allow_unfrozen=False)
    monkeypatch.setattr(
        mod, "load_split", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not run"))
    )
    assert mod.main() == 2
    err = capsys.readouterr().err
    assert "nutrition" in err
    assert "--allow-unfrozen" in err
    assert not failed_out.exists()

    # With --allow-unfrozen, runner succeeds and records frozen=False in output metadata.
    unfrozen_out = tmp_path / f"{runner_kind}_{mutation}_unfrozen.json"
    mod = _configure_offline_runner(monkeypatch, runner_kind, unfrozen_out, allow_unfrozen=True)
    assert mod.main() == 0
    unfrozen_doc = json.loads(unfrozen_out.read_text(encoding="utf-8"))
    assert unfrozen_doc["provenance"]["frozen"] is False
    assert unfrozen_doc["provenance"]["corpus_freeze"]["frozen"] is False
    assert unfrozen_doc["provenance"]["corpus_freeze"]["status"] == "unfrozen"
    assert unfrozen_doc["provenance"]["runner_params"]["allow_unfrozen"] is True
    assert unfrozen_doc["run_config"]["frozen"] is False


def test_base_runner_slice_file_records_frozen_false_with_allow_unfrozen(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Slice-file mode records provenance.frozen=False when --allow-unfrozen bypasses drift."""
    repo, manifest = _stage_nutrition_repo(tmp_path)
    monkeypatch.setattr(corpus_freeze, "REPO_ROOT", repo)
    monkeypatch.setattr(corpus_freeze, "DEFAULT_MANIFEST", manifest)

    target = repo / "suites" / "nutrition" / "eval_prompts_nutribench.csv"
    original = target.read_text(encoding="utf-8")
    target.write_text(original.replace('"12.33"', '"12.334"', 1), encoding="utf-8")

    out_path = tmp_path / "slice_unfrozen.json"
    _configure_offline_runner(
        monkeypatch,
        "base",
        out_path,
        allow_unfrozen=True,
        slice_file=target,
    )
    assert base_runner.main() == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["provenance"]["frozen"] is False
    assert doc["provenance"]["corpus_freeze"]["frozen"] is False
    assert doc["provenance"]["runner_params"]["allow_unfrozen"] is True


def test_sample_nutribench_preserves_full_float_precision_and_repo_relative_paths(tmp_path: Path) -> None:
    """sample_nutribench detects sub-hundredth float edits and emits only repo-relative paths."""
    base_hash = sample_nutribench._row_hash("test meal", 290.0, 12.33, 54.59, 2.5499999999999994)
    # Sub-hundredth differences that :.2f used to collapse must produce distinct hashes.
    assert base_hash != sample_nutribench._row_hash("test meal", 290.0, 12.331, 54.59, 2.5499999999999994)
    assert base_hash != sample_nutribench._row_hash("test meal", 290.0, 12.33, 54.59, 2.55)

    # hashes_for_csv must also detect a sub-hundredth change on disk.
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    header = (
        "meal_description,expected_energy,expected_protein,expected_carb,expected_fat,country,serving_type\n"
    )
    csv_a.write_text(header + '"apple",95.0,0.5,25.12,0.300,USA,metric\n', encoding="utf-8")
    csv_b.write_text(header + '"apple",95.0,0.5,25.121,0.300,USA,metric\n', encoding="utf-8")
    assert sample_nutribench.hashes_for_csv(csv_a) != sample_nutribench.hashes_for_csv(csv_b)

    # _portable_source emits repo-relative POSIX paths for in-repo files and basename for external paths.
    in_repo = sample_nutribench._portable_source(
        str(NUTRITION_DIR / "data" / "nutribench" / "v2" / "*.parquet")
    )
    assert in_repo == "suites/nutrition/data/nutribench/v2/*.parquet"
    assert not in_repo.startswith("/")
    assert "\\" not in in_repo

    external_unix = sample_nutribench._portable_source(str(tmp_path / "private_dir" / "train.parquet"))
    assert external_unix == "train.parquet"
    external_tilde = sample_nutribench._portable_source("~/external_data/v2/*.parquet")
    assert external_tilde == "*.parquet"
    external_win = sample_nutribench._portable_source(r"C:\external_dir\v2\train.parquet")
    assert external_win == "train.parquet"

    # Committed metadata sidecar must contain only a repo-relative source path.
    meta = json.loads((NUTRITION_DIR / "eval_prompts_nutribench.metadata.json").read_text(encoding="utf-8"))
    source = meta["source"]
    assert isinstance(source, str) and not source.startswith("/") and "~" not in source and "\\" not in source
