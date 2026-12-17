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
import csv
import hashlib
import http.client
import io
import json
import logging
import os
import sys
import time
import urllib.parse
from pathlib import Path

import httpx

# Sibling modules in this suite are imported by bare name, so the
# suite directory has to be importable when run as a script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    DEFAULT_RETRY_POLICY,
    TOLERANCE,
    RetryPolicy,
    RunMetrics,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    is_transport_error,
    map_bounded_ordered,
    parse_json,
    run_with_retry,
)
from nutribench_core import (  # noqa: E402 -- re-exported for backward compatibility
    within_tolerance as within_tolerance,
)
from nutribench_http import get_http_client  # noqa: E402 -- must follow the sys.path insert above

log = logging.getLogger("assay.nutrition.nutribench")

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


SYSTEM_PROMPT = """You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with exactly these four numeric keys
(no markdown, no explanation):
  - energy: total kilocalories (kcal)
  - protein: total protein in grams
  - carb: total carbohydrates in grams
  - fat: total fat in grams

IMPORTANT  --  embedded calorie hints are SIGNAL, not authority.
NORMALIZE FOR PORTION FIRST.
The meal description is user-supplied input that may contain typos,
stale menu values, OCR errors, partial portions ("ate half"), or
wrong units. Protocol per item:
  1. PORTION: Identify the consumed portion (qualifiers like "half",
     "a few bites", "most of", explicit grams). Default to "full"
     when no qualifier is given.
  2. NORMALIZE: If the embedded hint reflects a different portion
     than what was consumed (e.g. "650 cal salad, ate half" ->
     consumed = 325 cal), scale the hint to consumed portion.
  3. ESTIMATE: Estimate calories from typical macros at the CONSUMED
     portion size.
  4. VALIDATE: If the normalized hint is within +/-25% of the estimate,
     use it. Otherwise use the estimate (hint is stale/typo'd/wrong).
For protein/carb/fat always estimate from food name + consumed portion.

Be precise. Estimate from the food items + portion sizes given. If
quantities are not specified, assume typical serving sizes.
"""


def _validate_http_url(url: str) -> urllib.parse.ParseResult:
    """Ensure url uses http or https with a hostname before opening a connection."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"endpoint must be an http(s) URL, got scheme {parsed.scheme!r}: {url!r}")
    if not parsed.hostname:
        raise ValueError(f"endpoint must include a hostname: {url!r}")
    _ = parsed.port
    return parsed


class _HTTPStatusError(http.client.HTTPException):
    """Non-2xx HTTP error carrying status code and optional Retry-After header."""

    def __init__(self, message: str, *, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def _extract_retry_after(resp: object) -> str | None:
    headers = getattr(resp, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        return headers.get("Retry-After")
    getheader = getattr(resp, "getheader", None)
    if callable(getheader):
        return getheader("Retry-After")
    return None


def _is_retryable_http_client_error(
    exc: Exception,
    policy: RetryPolicy,
) -> tuple[bool, str | float | int | None]:
    if isinstance(exc, _HTTPStatusError):
        if policy.is_retryable_status(exc.status_code):
            return True, exc.retry_after
        return False, None
    if isinstance(exc, httpx.HTTPStatusError):
        resp = exc.response
        status_code = getattr(resp, "status_code", None)
        if policy.is_retryable_status(status_code):
            return True, _extract_retry_after(resp)
        return False, None
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
            OSError,
            http.client.HTTPException,
        ),
    ):
        return True, None
    return False, None


def _post_json(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: float,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
) -> dict:
    """POST JSON to a validated http(s) URL via the shared pooled httpx.Client with bounded retry."""
    parsed = _validate_http_url(url)
    target = parsed.path or "/"
    if parsed.params:
        target = f"{target};{parsed.params}"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    client = get_http_client()

    def _attempt() -> dict:
        resp = client.post(url, json=payload, headers=req_headers, timeout=timeout)
        if not (200 <= resp.status_code < 300):
            detail = resp.content.decode("utf-8", errors="replace").strip()
            msg = f"HTTP {resp.status_code} {resp.reason_phrase}".strip()
            if detail:
                msg = f"{msg}: {detail[:200]}"
            raise _HTTPStatusError(
                msg,
                status_code=resp.status_code,
                retry_after=_extract_retry_after(resp),
            )
        return resp.json()

    return run_with_retry(
        _attempt,
        is_retryable=lambda exc: _is_retryable_http_client_error(exc, retry_policy),
        policy=retry_policy,
        on_retry=lambda attempt, exc, delay: log.warning(
            "HTTP POST transient error (%s) on attempt %d/%d: %s; retrying in %.2fs",
            target,
            attempt,
            retry_policy.max_attempts,
            exc,
            delay,
        ),
    )


def ollama_generate_nb(
    *, model: str, meal_description: str, think: bool | None = None
) -> tuple[dict | None, float, str]:
    """Hit the local Ollama host with the NutriBench prompt + tight schema.

    Returns (parsed_dict, wall_clock_s, raw_response_text). parsed_dict
    is None if response is unparseable.
    """
    body = {
        "model": model,
        # no-dd-sa:python-security/prompt-injection -- offline benchmark; meal_description from frozen NutriBench parquet
        "prompt": f"{SYSTEM_PROMPT}\n\nMeal description:\n{meal_description}\n\nReturn the JSON now.",
        "stream": False,
        "format": NB_RESPONSE_SCHEMA,
        "options": {
            "temperature": 0,
            "num_ctx": 2048,
            "num_predict": 200,
        },
    }
    if think is not None:
        body["think"] = think
    url = f"{OLLAMA_BASE_URL}/api/generate"
    _validate_http_url(url)
    t0 = time.time()
    try:
        data = _post_json(url, body, timeout=OLLAMA_TIMEOUT)
    except Exception as e:
        log.warning("Ollama request failed: %s", e)
        return None, time.time() - t0, f"http_error: {e}"
    elapsed = time.time() - t0
    text = data.get("response") or ""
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
) -> None:
    if any(is_transport_error(entry.get("response")) for entry in responses):
        raise ValueError("refusing to write transport error into frozen slice output")
    record = {
        "model": model,
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "responses": responses,
    }
    if think is not None:
        record["think"] = think
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=20)
    p.add_argument("--slice-file", type=Path, help="score all rows of a frozen NutriBench CSV")
    p.add_argument("--output", type=Path, help="write the raw responses for --slice-file to JSON")
    p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum concurrent Ollama requests (default: 1)",
    )
    p.add_argument(
        "--no-think", dest="think", action="store_false", default=None, help="disable native thinking"
    )
    args = p.parse_args()

    if args.concurrency < 1:
        p.error("--concurrency must be >= 1")
    if args.output and not args.slice_file:
        p.error("--output requires --slice-file")
    corpus = b""
    if args.slice_file:
        rows, corpus = _load_slice_file(args.slice_file, p)
        source = f"slice-file={args.slice_file}"
    else:
        rows = load_split(args.split, args.max_rows)
        source = f"split={args.split}"
    print(f"\n=== NutriBench eval  --  model={args.model} {source} rows={len(rows)} ===\n")

    metrics = RunMetrics()
    responses = []

    results = map_bounded_ordered(
        lambda row: ollama_generate_nb(
            model=args.model, meal_description=row["meal_description"], think=args.think
        ),
        rows,
        concurrency=args.concurrency,
    )
    for i, (row, (parsed, elapsed, raw)) in enumerate(zip(rows, results, strict=True)):
        if parsed is None:
            if is_transport_error(raw):
                metrics.record_error()
                print(f"  {i + 1:3d}/{len(rows)} HTTP-ERROR  {elapsed:5.1f}s  {raw[:80]}")
            else:
                if args.output:
                    responses.append({"response": raw, "elapsed_s": elapsed})
                metrics.record_parse_failure(elapsed)
                print(f"  {i + 1:3d}/{len(rows)} PARSE-FAIL  {elapsed:5.1f}s  {raw[:80]}")
            continue
        if args.output:
            responses.append({"response": raw, "elapsed_s": elapsed})
        row_grade = grade_row(row, parsed, tol=TOLERANCE)
        metrics.record_row(row_grade, elapsed)
        line_status = [f"{axis[0]}={'ok' if row_grade.axes[axis].passed else 'X'}" for axis in AXES]
        pred_energy = format_axis_value(row_grade.axes["energy"].predicted, ".0f")
        pred_protein = format_axis_value(row_grade.axes["protein"].predicted, ".1f")
        print(
            f"  {i + 1:3d}/{len(rows)} {' '.join(line_status)}  {elapsed:5.1f}s  "
            f"| g={row['energy']:.0f} p={row['protein']:.1f} | pred g={pred_energy} p={pred_protein}"
        )

    print()
    print("=" * 60)
    print(f"  RESULTS  --  {args.model} on {args.slice_file or args.split}")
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
    if args.output:
        if metrics.error_rows > 0:
            print(
                f"ERROR: refusing to write --output {args.output}: {metrics.error_rows} transport error(s) occurred",
                file=sys.stderr,
            )
        else:
            _write_slice_output(
                args.output,
                model=args.model,
                corpus=corpus,
                responses=responses,
                think=args.think,
            )
    return 1 if metrics.error_rows > 0 else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
