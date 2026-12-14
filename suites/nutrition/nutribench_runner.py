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

Splits available (under data/nutribench/):
  v1/who_meal_metric          --  WHO meals, metric units (5,532 rows)
  v1/who_meal_natural         --  WHO meals, natural language (5,532 rows)
  v1/wweia_meal_metric        --  US WWEIA meals, metric (5,532 rows)
  v1/wweia_meal_natural       --  US WWEIA meals, natural language (5,532 rows)
  v2/train                    --  v2 (24 countries, 15,617 rows)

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

# Sibling modules in this suite are imported by bare name, so the
# suite directory has to be importable when run as a script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    NB_RESPONSE_SCHEMA,
    TOLERANCE,
    RunMetrics,
    build_ollama_request,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    parse_json,
    within_tolerance,  # noqa: F401 -- backward-compatible re-export
)
from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    OLLAMA_SYSTEM_PROMPT as SYSTEM_PROMPT,
)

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


def _validate_http_url(url: str) -> urllib.parse.ParseResult:
    """Ensure url uses http or https with a hostname before opening a connection."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"endpoint must be an http(s) URL, got scheme {parsed.scheme!r}: {url!r}")
    if not parsed.hostname:
        raise ValueError(f"endpoint must include a hostname: {url!r}")
    _ = parsed.port
    return parsed


def _post_json(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: float,
) -> dict:
    """POST JSON to a validated http(s) URL using stdlib http.client."""
    parsed = _validate_http_url(url)
    target = parsed.path or "/"
    if parsed.params:
        target = f"{target};{parsed.params}"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout)
    try:
        conn.request("POST", target, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw_body = resp.read()
        if not (200 <= resp.status < 300):
            detail = raw_body.decode("utf-8", errors="replace").strip()
            msg = f"HTTP {resp.status} {resp.reason}".strip()
            if detail:
                msg = f"{msg}: {detail[:200]}"
            raise http.client.HTTPException(msg)
    finally:
        conn.close()
    return json.loads(raw_body.decode("utf-8"))


def ollama_generate_nb(
    *, model: str, meal_description: str, think: bool | None = None
) -> tuple[dict | None, float, str]:
    """Hit the local Ollama host with the NutriBench prompt + tight schema.

    Returns (parsed_dict, wall_clock_s, raw_response_text). parsed_dict
    is None if response is unparseable.
    """
    body = build_ollama_request(
        model=model,
        meal_description=meal_description,
        system_prompt=SYSTEM_PROMPT,
        response_schema=NB_RESPONSE_SCHEMA,
        num_ctx=2048,
        num_predict=200,
        think=think,
    )
    url = f"{OLLAMA_BASE_URL}/api/generate"
    _validate_http_url(url)
    t0 = time.time()
    try:
        data = _post_json(url, body, timeout=OLLAMA_TIMEOUT)
    except Exception as e:
        return None, time.time() - t0, f"http_error: {e}"
    elapsed = time.time() - t0
    text = data.get("response") or ""
    parsed = parse_json(text)
    if parsed is not None:
        return parsed, elapsed, text
    log.debug("Ollama JSON parse failed for response: %s", text[:80])
    return None, elapsed, text


def load_split(split: str, max_rows: int | None) -> list[dict]:
    import duckdb

    rel = SPLIT_PATHS.get(split)
    if not rel:
        raise ValueError(f"unknown split {split!r}; valid: {list(SPLIT_PATHS)}")
    path = NB_DATA / rel
    if not path.exists():
        raise FileNotFoundError(f"NutriBench parquet missing: {path}")
    con = duckdb.connect()
    params: list[object] = [str(path)]
    sql = (
        "SELECT meal_description, carb, fat, energy, protein "
        "FROM read_parquet(?) "
        "ORDER BY meal_description, energy, protein, carb, fat"
    )
    if max_rows and max_rows > 0:
        sql += " LIMIT ?"
        params.append(int(max_rows))
    rows = con.execute(sql, params).fetchall()
    return [
        {"meal_description": r[0], "carb": r[1], "fat": r[2], "energy": r[3], "protein": r[4]} for r in rows
    ]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=20)
    p.add_argument("--slice-file", type=Path, help="score all rows of a frozen NutriBench CSV")
    p.add_argument("--output", type=Path, help="write the raw responses for --slice-file to JSON")
    p.add_argument(
        "--no-think", dest="think", action="store_false", default=None, help="disable native thinking"
    )
    args = p.parse_args()

    if args.output and not args.slice_file:
        p.error("--output requires --slice-file")
    if args.slice_file:
        corpus = args.slice_file.read_bytes()
        reader = csv.DictReader(io.StringIO(corpus.decode("utf-8"), newline=""))
        required = {"meal_description", *(f"expected_{axis}" for axis in AXES)}
        if missing := required.difference(reader.fieldnames or []):
            p.error(f"slice file missing columns: {', '.join(sorted(missing))}")
        rows = [
            {
                "meal_description": row["meal_description"],
                **{axis: float(row[f"expected_{axis}"]) for axis in AXES},
            }
            for row in reader
        ]
        if not rows:
            p.error("slice file has no data rows")
        source = f"slice-file={args.slice_file}"
    else:
        rows = load_split(args.split, args.max_rows)
        source = f"split={args.split}"
    print(f"\n=== NutriBench eval  --  model={args.model} {source} rows={len(rows)} ===\n")

    metrics = RunMetrics()
    responses = []

    for i, row in enumerate(rows):
        parsed, elapsed, raw = ollama_generate_nb(
            model=args.model, meal_description=row["meal_description"], think=args.think
        )
        if args.output:
            responses.append({"response": raw, "elapsed_s": elapsed})
        grade = grade_row(row, parsed)
        metrics.record(grade, elapsed)
        if not grade.parsed:
            print(f"  {i + 1:3d}/{len(rows)} PARSE-FAIL  {elapsed:5.1f}s  {raw[:80]}")
            continue
        line_status = [f"{axis[0]}={'ok' if grade.axes[axis].passed else 'X'}" for axis in AXES]
        pred_energy = format_axis_value(grade.axes["energy"].predicted, ".0f")
        pred_protein = format_axis_value(grade.axes["protein"].predicted, ".1f")
        print(
            f"  {i + 1:3d}/{len(rows)} {' '.join(line_status)}  {elapsed:5.1f}s  | g={row['energy']:.0f} p={row['protein']:.1f} | pred g={pred_energy} p={pred_protein}"
        )

    print()
    print("=" * 60)
    print(f"  RESULTS  --  {args.model} on {args.slice_file or args.split}")
    print("=" * 60)
    print(f"  parse rate: {metrics.parse_rate():.1f}%  ({metrics.parsed_rows}/{metrics.total_rows})")
    for line in format_axis_summary_lines(metrics, tol=TOLERANCE):
        print(line)
    p95 = metrics.p95_latency()
    mean_lat = metrics.mean_latency()
    if p95 is not None and mean_lat is not None:
        print(f"  p95 latency: {p95:.1f}s")
        print(f"  mean latency: {mean_lat:.1f}s")
    print()
    if args.output:
        record = {
            "model": args.model,
            "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
            "responses": responses,
        }
        if args.think is not None:
            record["think"] = args.think
        args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
