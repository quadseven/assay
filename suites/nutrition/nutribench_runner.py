"""NutriBench public-benchmark runner (L1 supplement).

Public benchmark  --  `dongx1997/NutriBench` on HuggingFace (ICLR 2025
paper). Given a meal description in natural language, the LLM must
estimate carb/fat/energy/protein. Compares to ground truth.

This is **opposite-direction** of the meal-planning app's meal-gen task:
  - the app: macros (remaining_*) -> meal IDEAS (text + macro estimates)
  - NutriBench: meal DESCRIPTION -> macro EXTRACTION

Both rely on the LLM understanding nutrition facts. Useful as a public
benchmark anchor: if our base/RAG model performs poorly here, our
generated macros are probably also unreliable.

Usage:
    cd suites/nutrition
    OLLAMA_BASE_URL=http://localhost:11434 \\
      uv run python nutribench_runner.py \\
        --model llama3.2:3b \\
        --split v2 \\
        --max-rows 50

Splits available (under data/nutribench/, matching SPLIT_PATHS):
  v1/who_natural              --  WHO meals, natural language (5,532 rows)
  v1/who_metric               --  WHO meals, metric units (5,532 rows)
  v1/wweia_natural            --  US WWEIA meals, natural language (5,532 rows)
  v1/wweia_metric             --  US WWEIA meals, metric (5,532 rows)
  v2/train                    --  v2 (24 countries, 15,617 rows)
  v2                          --  alias for v2/train
  v1                          --  alias for v1/wweia_natural

Reference scores from the HF model card `prathch2/nutrition_openfoodfacts_rag`:
  Base Gemma-3-270M:    carb=0%, energy=40%, fat=40%, protein=20%
  RAG Gemma-3-270M:     carb=0%, energy=80%, fat=80%, protein=34%

Pass criterion: predicted value within +/-20% of ground truth (lenient
threshold; the original NutriBench paper uses tighter bands).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import difflib
import hashlib
import io
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

# Sibling modules in this suite are imported by bare name, so the
# suite directory has to be importable when run as a script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_freeze  # noqa: E402 -- must follow the sys.path insert above
from checkpoint import RunCheckpoint  # noqa: E402 -- must follow the sys.path insert above
from exec_pool import map_bounded  # noqa: E402 -- must follow the sys.path insert above
from http_client import post_json, validate_http_url  # noqa: E402 -- must follow the sys.path insert above
from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    DEFAULT_RETRY_POLICY,
    EVIDENCE_SCHEMA_VERSION,
    PORTION_NORMALIZATION_PROTOCOL,
    TOLERANCE,
    RetryPolicy,
    RunMetrics,
    build_evidence_row,
    build_run_summary,
    extract_thought_text,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    is_transport_error,
    parse_json,
    rescore_evidence_data,
)
from nutribench_core import (  # noqa: E402 -- re-exported for backward compatibility
    within_tolerance as within_tolerance,
)
from nutribench_http import get_http_client  # noqa: E402 -- must follow the sys.path insert above
from provenance import (  # noqa: E402 -- must follow the sys.path insert above
    DecodingConfig,
    add_decoding_args,
    build_provenance,
    call_with_decoding_fallback,
    decoding_config_from_args,
    make_decoding_config,
    sha256_bytes,
    sha256_json,
)

# Re-exported for sibling nutrition runners (nutribench_provider, _cot, _rag).
_validate_http_url = validate_http_url

log = logging.getLogger("assay.nutrition.nutribench")

_CALL_EVIDENCE_LOCAL = threading.local()


class _DecodingState:
    """Thread-safe holder for the effective DecodingConfig across a runner's rows."""

    def __init__(self, initial: DecodingConfig) -> None:
        self._lock = threading.Lock()
        self._config = initial

    def get(self) -> DecodingConfig:
        with self._lock:
            return self._config

    def update(self, effective: DecodingConfig) -> DecodingConfig:
        with self._lock:
            cur = self._config
            if effective == cur:
                return cur
            reasons = [r for r in (cur.reason, effective.reason) if r]
            deduped: list[str] = []
            for item in reasons:
                for part in (p.strip() for p in item.split(";") if p.strip()):
                    if part not in deduped:
                        deduped.append(part)
            self._config = DecodingConfig(
                temperature=cur.temperature,
                seed=cur.seed,
                allow_nondeterministic=cur.allow_nondeterministic,
                seed_applied=cur.seed_applied and effective.seed_applied,
                temperature_applied=cur.temperature_applied and effective.temperature_applied,
                reason="; ".join(deduped) if deduped else None,
            )
            return self._config


@contextlib.contextmanager
def _capture_call_evidence(
    decoding_state: _DecodingState | None = None,
) -> Iterator[dict[str, object]]:
    """Capture per-call reasoning and retry records thread-safely without changing helper signatures."""
    prev = getattr(_CALL_EVIDENCE_LOCAL, "active", None)
    prev_state = getattr(_CALL_EVIDENCE_LOCAL, "decoding_state", None)
    collector: dict[str, object] = {"reasoning": "", "retries": []}
    _CALL_EVIDENCE_LOCAL.active = collector
    if decoding_state is not None:
        _CALL_EVIDENCE_LOCAL.decoding_state = decoding_state
    try:
        yield collector
    finally:
        _CALL_EVIDENCE_LOCAL.active = prev
        _CALL_EVIDENCE_LOCAL.decoding_state = prev_state


def _active_decoding_state(explicit: _DecodingState | None = None) -> _DecodingState | None:
    """Return the explicit or thread-local active _DecodingState, if any."""
    if explicit is not None:
        return explicit
    state = getattr(_CALL_EVIDENCE_LOCAL, "decoding_state", None)
    return state if isinstance(state, _DecodingState) else None


def _record_retry_event(event: Mapping[str, object]) -> None:
    """Append a retry record to the current thread's active evidence collector, if any."""
    collector = getattr(_CALL_EVIDENCE_LOCAL, "active", None)
    if isinstance(collector, dict):
        retries = collector.get("retries")
        if isinstance(retries, list):
            retries.append(dict(event))


def _set_call_evidence(key: str, value: object) -> None:
    """Store a field in the current thread's active evidence collector, if any."""
    collector = getattr(_CALL_EVIDENCE_LOCAL, "active", None)
    if isinstance(collector, dict):
        collector[key] = value


def _extract_ollama_reasoning(data: Mapping[str, object], text: str) -> str:
    """Extract untruncated reasoning/thinking text from an Ollama `/api/generate` response."""
    thinking = data.get("thinking")
    if isinstance(thinking, str) and thinking:
        return thinking
    return extract_thought_text(text)


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

NB_DATA = _HERE / "data" / "nutribench"

SPLIT_PATHS = {
    "v1/who_natural": "v1/who_meal_natural-00000-of-00001.parquet",
    "v1/who_metric": "v1/who_meal_metric-00000-of-00001.parquet",
    "v1/wweia_natural": "v1/wweia_meal_natural-00000-of-00001.parquet",
    "v1/wweia_metric": "v1/wweia_meal_metric-00000-of-00001.parquet",
    "v2/train": "v2/train-00000-of-00001.parquet",
    # convenience aliases
    "v2": "v2/train-00000-of-00001.parquet",
    "v1": "v1/wweia_meal_natural-00000-of-00001.parquet",
}


# Schema returned by the LLM. Tight constraint forces 4 numeric fields.
NB_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "energy": {"type": "number"},
        "protein": {"type": "number"},
        "carb": {"type": "number"},
        "fat": {"type": "number"},
    },
    "required": ["energy", "protein", "carb", "fat"],
}


SYSTEM_PROMPT = f"""You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with exactly these four numeric keys
(no markdown, no explanation):
  - energy: total kilocalories (kcal)
  - protein: total protein in grams
  - carb: total carbohydrates in grams
  - fat: total fat in grams

{PORTION_NORMALIZATION_PROTOCOL}

Be precise. Estimate from the food items + portion sizes given. If
quantities are not specified, assume typical serving sizes.
"""


def _post_json(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: float,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
) -> dict:
    """POST JSON to a validated http(s) URL via the shared pooled httpx.Client with bounded retry."""
    parsed = validate_http_url(url)
    target = parsed.path or "/"
    if parsed.params:
        target = f"{target};{parsed.params}"
    if parsed.query:
        target = f"{target}?{parsed.query}"

    def _on_retry(attempt: int, exc: Exception, delay: float) -> None:
        _record_retry_event(
            {
                "kind": "http_retry",
                "attempt": attempt,
                "error": str(exc),
                "delay_s": delay,
            }
        )
        log.warning(
            "HTTP POST transient error (%s) on attempt %d/%d: %s; retrying in %.2fs",
            target,
            attempt,
            retry_policy.max_attempts,
            exc,
            delay,
        )

    return post_json(
        url,
        payload,
        headers=headers,
        timeout=timeout,
        client=get_http_client(),
        retry_policy=retry_policy,
        on_retry=_on_retry,
    )


def ollama_generate_nb(
    *,
    model: str,
    meal_description: str,
    think: bool | None = None,
    decoding: DecodingConfig | None = None,
    decoding_state: _DecodingState | None = None,
) -> tuple[dict | None, float, str]:
    """Hit the local Ollama host with the NutriBench prompt + tight schema.

    Returns (parsed_dict, wall_clock_s, raw_response_text). parsed_dict
    is None if response is unparseable.
    """
    state = _active_decoding_state(decoding_state)
    active_decoding = (
        state.get() if state is not None else (decoding if decoding is not None else make_decoding_config())
    )
    body = {
        "model": model,
        # no-dd-sa:python-security/prompt-injection -- offline benchmark; meal_description from frozen NutriBench parquet
        "prompt": f"{SYSTEM_PROMPT}\n\nMeal description:\n{meal_description}\n\nReturn the JSON now.",
        "stream": False,
        "format": NB_RESPONSE_SCHEMA,
        "options": {
            "num_ctx": 2048,
            "num_predict": 200,
        },
    }
    if think is not None:
        body["think"] = think
    url = f"{OLLAMA_BASE_URL}/api/generate"
    validate_http_url(url)
    t0 = time.time()
    try:
        data, effective_decoding = call_with_decoding_fallback(
            lambda req: _post_json(url, req, timeout=OLLAMA_TIMEOUT),
            body,
            active_decoding,
            api="ollama",
        )
    except Exception as e:
        log.warning("Ollama request failed: %s", e)
        return None, time.time() - t0, f"http_error: {e}"
    if state is not None:
        effective_decoding = state.update(effective_decoding)
    _set_call_evidence("decoding", effective_decoding)
    elapsed = time.time() - t0
    text = data.get("response") or ""
    _set_call_evidence("reasoning", _extract_ollama_reasoning(data, text))
    parsed = parse_json(text)
    if parsed is not None:
        return parsed, elapsed, text
    log.debug("Ollama JSON parse failed (raw=%r)", text[:120])
    return None, elapsed, text


def load_split(split: str, max_rows: int | None) -> list[dict]:
    import duckdb

    rel = SPLIT_PATHS.get(split)
    if not rel:
        raise ValueError(f"unknown split {split!r}; valid: {list(SPLIT_PATHS)}")
    path = NB_DATA / rel
    if not path.exists():
        raise FileNotFoundError(f"NutriBench parquet missing: {path}")
    sql = (
        "SELECT meal_description, carb, fat, energy, protein "
        "FROM read_parquet(?) "
        "ORDER BY meal_description, energy, protein, carb, fat"
    )
    params: list[object] = [str(path)]
    if max_rows is not None and max_rows > 0:
        sql += " LIMIT ?"
        params.append(int(max_rows))
    with duckdb.connect() as con:
        rows = con.execute(sql, params).fetchall()
    return [
        {"meal_description": r[0], "carb": r[1], "fat": r[2], "energy": r[3], "protein": r[4]} for r in rows
    ]


def _load_slice_file(slice_file: Path, parser: argparse.ArgumentParser) -> tuple[list[dict], bytes]:
    corpus = slice_file.read_bytes()
    reader = csv.DictReader(io.StringIO(corpus.decode("utf-8"), newline=""))
    required = {"meal_description", *(f"expected_{axis}" for axis in AXES)}
    if missing := required.difference(reader.fieldnames or []):
        parser.error(f"slice file missing columns: {', '.join(sorted(missing))}")
    rows = [
        {
            "meal_description": row["meal_description"],
            **{axis: float(row[f"expected_{axis}"]) for axis in AXES},
        }
        for row in reader
    ]
    if not rows:
        parser.error("slice file has no data rows")
    return rows, corpus


def _write_slice_output(
    output: Path,
    *,
    model: str,
    corpus: bytes,
    responses: list[dict],
    think: bool | None,
    provenance: Mapping[str, object] | None = None,
) -> None:
    if any(is_transport_error(entry.get("response")) for entry in responses):
        raise ValueError("refusing to write transport error into frozen slice output")
    record: dict[str, object] = {
        "model": model,
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "responses": responses,
    }
    if think is not None:
        record["think"] = think
    if provenance is not None:
        record["provenance"] = dict(provenance)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def write_evidence_artifact(
    output: Path | str,
    *,
    runner_name: str,
    model: str,
    source: str,
    run_config: Mapping[str, object],
    rows: Sequence[Mapping[str, object]],
    summary: Mapping[str, object],
    provenance: Mapping[str, object] | None = None,
) -> None:
    """Persist complete untruncated NutriBench raw evidence and summary to JSON."""
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    document: dict[str, object] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "suite": "nutrition",
        "runner": runner_name,
        "model": model,
        "source": source,
        "run_config": dict(run_config),
        "rows": [dict(entry) for entry in rows],
        "summary": dict(summary),
    }
    if provenance is not None:
        document["provenance"] = dict(provenance)
    target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def rescore_artifact(
    path: Path | str,
    *,
    expected_runner: str | None = None,
) -> int:
    """Load a stored NutriBench evidence JSON file, re-grade offline, and verify summary match."""
    evidence_path = Path(path)
    try:
        stored = json.loads(evidence_path.read_text(encoding="utf-8"))
        recomputed, stored_comparable = rescore_evidence_data(stored, expected_runner=expected_runner)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        print(f"failed to rescore {evidence_path}: {exc}", file=sys.stderr)
        return 1

    if recomputed != stored_comparable:
        diff = "".join(
            difflib.unified_diff(
                json.dumps(stored_comparable, indent=2, sort_keys=True).splitlines(keepends=True),
                json.dumps(recomputed, indent=2, sort_keys=True).splitlines(keepends=True),
                fromfile="stored",
                tofile="recomputed",
            )
        )
        print(f"stored summary does not match offline re-grade:\n{diff}", file=sys.stderr)
        return 1

    print(json.dumps(recomputed, indent=2))
    return 0


def _rescore_legacy_slice(
    rescore_path: Path,
    slice_file: Path,
    parser: argparse.ArgumentParser,
) -> int:
    """Offline re-grade a legacy frozen-slice JSON file paired with its CSV corpus."""
    try:
        stored = json.loads(rescore_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"failed to rescore {rescore_path}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(stored, Mapping) or not isinstance(stored.get("responses"), list):
        print(f"failed to rescore {rescore_path}: missing 'responses' list", file=sys.stderr)
        return 1
    rows, corpus = _load_slice_file(slice_file, parser)
    responses = stored["responses"]
    if len(responses) != len(rows):
        print(
            f"failed to rescore {rescore_path}: response count {len(responses)} != slice rows {len(rows)}",
            file=sys.stderr,
        )
        return 1
    expected_sha = hashlib.sha256(corpus).hexdigest()
    stored_sha = stored.get("corpus_sha256")
    if isinstance(stored_sha, str) and stored_sha != expected_sha:
        print(
            f"failed to rescore {rescore_path}: corpus_sha256 mismatch ({stored_sha} != {expected_sha})",
            file=sys.stderr,
        )
        return 1
    metrics = RunMetrics()
    for row, entry in zip(rows, responses, strict=True):
        raw = str(entry.get("response", "")) if isinstance(entry, Mapping) else ""
        elapsed = float(entry.get("elapsed_s", 0.0)) if isinstance(entry, Mapping) else 0.0
        if is_transport_error(raw):
            metrics.record_error()
            continue
        parsed = parse_json(raw)
        if parsed is None:
            metrics.record_parse_failure(elapsed)
            continue
        metrics.record_row(grade_row(row, parsed, tol=TOLERANCE), elapsed)
    print(json.dumps({"summary": build_run_summary(metrics)}, indent=2))
    return 0


def _run_rows_with_evidence(
    rows: list[dict],
    eval_fn: Callable[[int, dict], tuple[dict | None, float, str]],
    *,
    concurrency: int,
    checkpoint_path: Path | None = None,
    checkpoint_metadata: dict[str, object] | None = None,
    decoding_state: _DecodingState | None = None,
) -> list[tuple[tuple[dict | None, float, str], dict[str, object]]]:
    """Run ``eval_fn(idx, row)`` capturing per-call evidence, with optional checkpoint resume."""

    def _run_one(pair: tuple[int, dict]) -> tuple[tuple[dict | None, float, str], dict[str, object]]:
        idx, row = pair
        with _capture_call_evidence(decoding_state) as ev:
            result = eval_fn(idx, row)
        return result, ev

    indexed = list(enumerate(rows))
    if checkpoint_path is None:
        return map_bounded(indexed, _run_one, max_workers=concurrency)

    with RunCheckpoint(checkpoint_path, metadata=checkpoint_metadata) as ckpt:

        def _eval_or_resume(
            pair: tuple[int, dict],
        ) -> tuple[tuple[dict | None, float, str], dict[str, object]]:
            idx, row = pair
            key = str(idx)
            cached = ckpt.get(key)
            if isinstance(cached, dict) and "raw" in cached and "elapsed" in cached:
                raw = str(cached["raw"])
                ev: dict[str, object] = {
                    "reasoning": str(cached.get("reasoning", "")),
                    "retries": list(cached.get("retries", []))
                    if isinstance(cached.get("retries"), list)
                    else [],
                }
                return (parse_json(raw), float(cached["elapsed"]), raw), ev
            (parsed, elapsed, raw), ev = _run_one(pair)
            if not is_transport_error(raw):
                ckpt.record(
                    key,
                    {
                        "raw": raw,
                        "elapsed": elapsed,
                        "reasoning": ev.get("reasoning", ""),
                        "retries": ev.get("retries", []),
                    },
                )
            return (parsed, elapsed, raw), ev

        return map_bounded(indexed, _eval_or_resume, max_workers=concurrency)


def _run_rows_bounded(
    rows: list[dict],
    eval_fn: Callable[[int, dict], tuple[dict | None, float, str]],
    *,
    concurrency: int,
    checkpoint_path: Path | None = None,
    checkpoint_metadata: dict[str, object] | None = None,
) -> list[tuple[dict | None, float, str]]:
    """Run ``eval_fn(idx, row)`` with ``exec_pool.map_bounded`` and optional checkpoint resume."""
    indexed = list(enumerate(rows))
    if checkpoint_path is None:
        return map_bounded(indexed, lambda pair: eval_fn(pair[0], pair[1]), max_workers=concurrency)

    with RunCheckpoint(checkpoint_path, metadata=checkpoint_metadata) as ckpt:

        def _eval_or_resume(pair: tuple[int, dict]) -> tuple[dict | None, float, str]:
            idx, row = pair
            key = str(idx)
            cached = ckpt.get(key)
            if isinstance(cached, dict) and "raw" in cached and "elapsed" in cached:
                raw = str(cached["raw"])
                return parse_json(raw), float(cached["elapsed"]), raw
            parsed, elapsed, raw = eval_fn(idx, row)
            if not is_transport_error(raw):
                ckpt.record(key, {"raw": raw, "elapsed": elapsed})
            return parsed, elapsed, raw

        return map_bounded(indexed, _eval_or_resume, max_workers=concurrency)


def _verify_nutrition_corpus(
    *,
    allow_unfrozen: bool = False,
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
) -> corpus_freeze.VerificationResult:
    """Verify the frozen nutrition corpus sidecar unless `--allow-unfrozen` is set."""
    return corpus_freeze.verify_corpus(
        "nutrition",
        manifest_path=manifest_path,
        repo_root=repo_root,
        allow_unfrozen=allow_unfrozen,
    )


def _check_corpus_or_exit(allow_unfrozen: bool) -> corpus_freeze.VerificationResult | None:
    """Verify the nutrition corpus before running; print error and return None on failure."""
    try:
        return _verify_nutrition_corpus(allow_unfrozen=allow_unfrozen)
    except (corpus_freeze.CorpusFreezeError, corpus_freeze.ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return None


def _attach_corpus_freeze(
    provenance: dict[str, object],
    verification: corpus_freeze.VerificationResult,
) -> dict[str, object]:
    """Record corpus freeze verification status on a provenance metadata dict."""
    provenance["frozen"] = verification.frozen
    provenance["corpus_freeze"] = verification.to_dict()
    return provenance


def _parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse and validate CLI arguments for the base NutriBench runner."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=20)
    p.add_argument("--slice-file", type=Path, help="score all rows of a frozen NutriBench CSV")
    p.add_argument(
        "--output",
        type=Path,
        help="write complete raw responses and grading evidence to JSON",
    )
    p.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="offline re-grade a saved JSON evidence artifact without model calls",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="JSONL checkpoint file for resuming interrupted runs",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum concurrent Ollama requests (default: 1)",
    )
    p.add_argument(
        "--no-think", dest="think", action="store_false", default=None, help="disable native thinking"
    )
    p.add_argument(
        "--allow-unfrozen",
        action="store_true",
        default=False,
        help="Allow running when suites/nutrition/corpus.sha256 is missing or drifted (records frozen=false).",
    )
    add_decoding_args(p)
    args = p.parse_args()
    if args.concurrency < 1:
        p.error("--concurrency must be >= 1")
    if args.rescore and args.output:
        p.error("--rescore cannot be combined with --output")
    try:
        decoding_config_from_args(args)
    except ValueError as exc:
        p.error(str(exc))
    return p, args


def _load_inputs(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> tuple[list[dict], bytes, str]:
    """Load evaluation rows from --slice-file or a NutriBench parquet split."""
    if args.slice_file:
        rows, corpus = _load_slice_file(args.slice_file, parser)
        return rows, corpus, f"slice-file={args.slice_file}"
    return load_split(args.split, args.max_rows), b"", f"split={args.split}"


def _record_and_print_row(
    index: int,
    total: int,
    row: dict,
    result: tuple[dict | None, float, str],
    metrics: RunMetrics,
    *,
    responses: list[dict] | None = None,
    evidence: Mapping[str, object] | None = None,
    evidence_rows: list[dict[str, object]] | None = None,
) -> None:
    """Record one row's metrics and print its formatted progress line."""
    parsed, elapsed, raw = result
    reasoning = str(evidence.get("reasoning", "")) if evidence else ""
    retries_raw = evidence.get("retries", []) if evidence else []
    retries = list(retries_raw) if isinstance(retries_raw, list) else []

    if parsed is None:
        if is_transport_error(raw):
            metrics.record_error()
            if evidence_rows is not None:
                evidence_rows.append(
                    build_evidence_row(
                        index=index,
                        row=row,
                        raw_text=raw,
                        elapsed_s=elapsed,
                        reasoning=reasoning,
                        retries=retries,
                        transport_error=True,
                    )
                )
            print(f"  {index:3d}/{total} HTTP-ERROR  {elapsed:5.1f}s  {raw[:80]}")
            return
        if responses is not None:
            responses.append({"response": raw, "elapsed_s": elapsed})
        if evidence_rows is not None:
            evidence_rows.append(
                build_evidence_row(
                    index=index,
                    row=row,
                    raw_text=raw,
                    elapsed_s=elapsed,
                    reasoning=reasoning,
                    retries=retries,
                )
            )
        metrics.record_parse_failure(elapsed)
        print(f"  {index:3d}/{total} PARSE-FAIL  {elapsed:5.1f}s  {raw[:80]}")
        return

    if responses is not None:
        responses.append({"response": raw, "elapsed_s": elapsed})
    row_grade = grade_row(row, parsed, tol=TOLERANCE)
    if evidence_rows is not None:
        evidence_rows.append(
            build_evidence_row(
                index=index,
                row=row,
                raw_text=raw,
                elapsed_s=elapsed,
                reasoning=reasoning,
                retries=retries,
                row_grade=row_grade,
            )
        )
    metrics.record_row(row_grade, elapsed)
    line_status = [f"{axis[0]}={'ok' if row_grade.axes[axis].passed else 'X'}" for axis in AXES]
    pred_energy = format_axis_value(row_grade.axes["energy"].predicted, ".0f")
    pred_protein = format_axis_value(row_grade.axes["protein"].predicted, ".1f")
    print(
        f"  {index:3d}/{total} {' '.join(line_status)}  {elapsed:5.1f}s  "
        f"| g={row['energy']:.0f} p={row['protein']:.1f} | pred g={pred_energy} p={pred_protein}"
    )


def _print_summary(model: str, target_label: object, metrics: RunMetrics) -> None:
    """Print the formatted summary banner, pass rates, and latency stats."""
    print()
    print("=" * 60)
    print(f"  RESULTS  --  {model} on {target_label}")
    print("=" * 60)
    print(f"  parse rate: {100 * metrics.parse_rate():.1f}%  ({metrics.parsed_rows}/{metrics.total_rows})")
    for line in format_axis_summary_lines(metrics, tol=TOLERANCE):
        print(line)
    p95 = metrics.p95_latency()
    mean_lat = metrics.mean_latency()
    if p95 is not None and mean_lat is not None:
        print(f"  p95 latency: {p95:.1f}s")
        print(f"  mean latency: {mean_lat:.1f}s")
    print()


def _finalize_slice_output(
    output: Path,
    *,
    model: str,
    corpus: bytes,
    responses: list[dict],
    think: bool | None,
    error_rows: int,
    provenance: Mapping[str, object] | None = None,
) -> None:
    """Write frozen slice responses unless transport errors occurred."""
    if error_rows > 0:
        print(
            f"ERROR: refusing to write --output {output}: {error_rows} transport error(s) occurred",
            file=sys.stderr,
        )
        return
    _write_slice_output(
        output,
        model=model,
        corpus=corpus,
        responses=responses,
        think=think,
        provenance=provenance,
    )


def _write_base_output(
    args: argparse.Namespace,
    *,
    corpus: bytes,
    rows: list[dict],
    source: str,
    responses: list[dict] | None,
    evidence_rows: list[dict[str, object]] | None,
    metrics: RunMetrics,
    decoding: DecodingConfig,
    corpus_verification: corpus_freeze.VerificationResult,
) -> None:
    """Persist base-runner slice or evidence output with provenance and freeze status."""
    runner_params: dict[str, object] = {
        "runner": "base",
        "concurrency": args.concurrency,
        "tolerance": TOLERANCE,
        "num_ctx": 2048,
        "num_predict": 200,
        "allow_unfrozen": bool(args.allow_unfrozen),
    }
    if args.slice_file:
        runner_params["slice_file"] = str(args.slice_file)
    else:
        runner_params["split"] = args.split
        runner_params["max_rows"] = args.max_rows
    if args.think is not None:
        runner_params["think"] = args.think
    provenance = _attach_corpus_freeze(
        build_provenance(
            suite="nutrition",
            model=args.model,
            decoding=decoding,
            endpoint_url=f"{OLLAMA_BASE_URL}/api/generate",
            corpus_sha256=sha256_bytes(corpus) if args.slice_file else sha256_json(rows),
            prompt_sha256=sha256_json({"system_prompt": SYSTEM_PROMPT, "schema": NB_RESPONSE_SCHEMA}),
            runner_params=runner_params,
        ),
        corpus_verification,
    )
    if responses is not None:
        _finalize_slice_output(
            args.output,
            model=args.model,
            corpus=corpus,
            responses=responses,
            think=args.think,
            error_rows=metrics.error_rows,
            provenance=provenance,
        )
        return
    if evidence_rows is not None:
        run_config: dict[str, object] = {
            "split": args.split,
            "max_rows": args.max_rows,
            "tolerance": TOLERANCE,
            "frozen": corpus_verification.frozen,
        }
        if args.think is not None:
            run_config["think"] = args.think
        write_evidence_artifact(
            args.output,
            runner_name="base",
            model=args.model,
            source=source,
            run_config=run_config,
            rows=evidence_rows,
            summary=build_run_summary(metrics),
            provenance=provenance,
        )


def main() -> int:
    parser, args = _parse_args()
    if args.rescore is not None:
        if args.slice_file is not None:
            return _rescore_legacy_slice(args.rescore, args.slice_file, parser)
        return rescore_artifact(args.rescore, expected_runner="base")

    corpus_verification = _check_corpus_or_exit(args.allow_unfrozen)
    if corpus_verification is None:
        return 2

    decoding_state = _DecodingState(decoding_config_from_args(args))
    initial_decoding = decoding_state.get()
    rows, corpus, source = _load_inputs(args, parser)
    print(f"\n=== NutriBench eval  --  model={args.model} {source} rows={len(rows)} ===\n")

    metrics = RunMetrics()
    responses: list[dict] | None = [] if (args.output and args.slice_file) else None
    evidence_rows: list[dict[str, object]] | None = [] if (args.output and not args.slice_file) else None
    checkpoint_metadata = {
        "runner": "base",
        "model": args.model,
        "source": source,
        "think": args.think,
        "temperature": initial_decoding.temperature,
        "seed": initial_decoding.seed,
        "rows": len(rows),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest() if args.slice_file else None,
    }
    results_with_ev = _run_rows_with_evidence(
        rows,
        lambda _idx, row: ollama_generate_nb(
            model=args.model,
            meal_description=row["meal_description"],
            think=args.think,
        ),
        concurrency=args.concurrency,
        checkpoint_path=args.checkpoint,
        checkpoint_metadata=checkpoint_metadata,
        decoding_state=decoding_state,
    )
    for i, (row, (result, ev)) in enumerate(zip(rows, results_with_ev, strict=True), start=1):
        _record_and_print_row(
            i,
            len(rows),
            row,
            result,
            metrics,
            responses=responses,
            evidence=ev,
            evidence_rows=evidence_rows,
        )

    _print_summary(args.model, args.slice_file or args.split, metrics)
    if args.output:
        _write_base_output(
            args,
            corpus=corpus,
            rows=rows,
            source=source,
            responses=responses,
            evidence_rows=evidence_rows,
            metrics=metrics,
            decoding=decoding_state.get(),
            corpus_verification=corpus_verification,
        )
    return 1 if metrics.error_rows > 0 else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
