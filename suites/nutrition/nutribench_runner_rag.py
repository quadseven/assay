"""NutriBench RAG variant  --  same as nutribench_runner.py + OFF context.

Hypothesis: injecting retrieved Open Food Facts products as a per-row
RAG context block lifts macro-extraction accuracy. The model can look
up real per-100g values + multiply by grams given in the meal text,
instead of guessing macros from memory.

Key difference from `nutribench_runner.py`:
  Before sending meal descriptions to the local Ollama host, `retrieve_for_rows`
  extracts food keywords across all rows up front, deduplicates normalized
  keywords, and runs chunked `off_parquet.search_many` batch retrieval
  (`BATCH_KEYWORD_CHUNK_SIZE = 512`) over the SQLite FTS5 trigram sidecar index
  to assemble per-row candidates (top-N most relevant products with non-null
  nutriments), injecting them as a `<food_candidates>` context block in the
  prompt.

Naive keyword extraction: tokenize the description, drop English
stopwords + numeric tokens, take any 1-2 word phrases that look like
food names. Could be sharper with NER but this is the L1+RAG baseline.

Usage:
    cd suites/nutrition
    OLLAMA_BASE_URL=http://localhost:11434 \\
      uv run python nutribench_runner_rag.py \\
        --model nemotron-3-nano:30b-a3b-q4_K_M \\
        --split v2 --max-rows 30
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

# Sibling modules in this suite are imported by bare name, so the
# suite directory has to be importable when run as a script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    PORTION_NORMALIZATION_PROTOCOL,
    TOLERANCE,
    RunMetrics,
    build_evidence_row,
    build_run_summary,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    is_transport_error,
    parse_json,
)
from nutribench_runner import (  # noqa: E402 -- must follow the sys.path insert above
    NB_RESPONSE_SCHEMA,
    SPLIT_PATHS,
    _active_decoding_state,
    _attach_corpus_freeze,
    _check_corpus_or_exit,
    _DecodingState,
    _extract_ollama_reasoning,
    _post_json,
    _run_rows_with_evidence,
    _set_call_evidence,
    _validate_http_url,
    load_split,
    rescore_artifact,
    write_evidence_artifact,
)
from off_parquet import search_many as off_search_many  # noqa: E402 -- must follow the sys.path insert above
from provenance import (  # noqa: E402 -- must follow the sys.path insert above
    DecodingConfig,
    add_decoding_args,
    build_provenance,
    call_with_decoding_fallback,
    decoding_config_from_args,
    make_decoding_config,
    sha256_json,
)

log = logging.getLogger("assay.nutrition.nutribench_rag")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180"))

# Top-N candidates per query keyword. Total candidates per row capped
# below to keep prompt size bounded (~3-4KB).
K_PER_KEYWORD = 4
MAX_CANDIDATES = 25
# Bounded chunk size for upfront batch queries (strictly below
# off_parquet.SEARCH_CACHE_MAXSIZE = 1024 to bound per-scan SQL array size).
BATCH_KEYWORD_CHUNK_SIZE = 512

# English stopwords + nutrition-noise words to drop during keyword
# extraction. Keeps the OFF query terms focused on actual foods.
_STOP = {
    "a",
    "an",
    "the",
    "for",
    "with",
    "and",
    "of",
    "i",
    "ate",
    "had",
    "was",
    "were",
    "have",
    "today",
    "this",
    "morning",
    "afternoon",
    "evening",
    "night",
    "dinner",
    "lunch",
    "breakfast",
    "snack",
    "meal",
    "eat",
    "eating",
    "on",
    "off",
    "in",
    "to",
    "from",
    "at",
    "into",
    "around",
    "during",
    "while",
    "as",
    "by",
    "because",
    "also",
    "just",
    "only",
    "some",
    "all",
    "my",
    "our",
    "we",
    "you",
    "your",
    "they",
    "it",
    "its",
    "he",
    "she",
    "his",
    "her",
    "that",
    "those",
    "these",
    "such",
    "no",
    "not",
    "none",
    "nothing",
    "maybe",
    "perhaps",
    "very",
    "much",
    "quite",
    "about",
    "over",
    "under",
    "between",
    "within",
    "without",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "hundred",
    "thousand",
    "plain",
    "raw",
    "cooked",
    "baked",
    "fried",
    "boiled",
    "steamed",
    "roasted",
    "grilled",
    "g",
    "gram",
    "grams",
    "kg",
    "ml",
    "l",
    "oz",
    "cup",
    "cups",
    "tbsp",
    "tsp",
    "serving",
    "servings",
    "sized",
}


def extract_food_keywords(description: str, max_keywords: int = 5) -> list[str]:
    """Heuristic: drop stopwords + numbers, take longest non-stopword
    bigrams + unigrams. Returns up to `max_keywords` candidate terms.
    """
    # Lowercase + tokenize on word boundaries
    tokens = re.findall(r"[a-zA-Z]+", description.lower())
    # Drop short tokens + stopwords
    content = [t for t in tokens if len(t) >= 3 and t not in _STOP]
    if not content:
        return []

    # Build bigrams of adjacent content tokens (often food phrases like
    # "raw sugar", "chicken breast")
    bigrams = []
    seen: set[str] = set()
    for i in range(len(content) - 1):
        bg = f"{content[i]} {content[i + 1]}"
        if bg not in seen:
            bigrams.append(bg)
            seen.add(bg)

    # Combine bigrams (preferred  --  more specific) + leftover unigrams.
    # Cap at max_keywords. Unique-by-string.
    keywords: list[str] = []
    seen2: set[str] = set()
    for k in bigrams + content:
        if k not in seen2:
            keywords.append(k)
            seen2.add(k)
        if len(keywords) >= max_keywords:
            break
    return keywords


def _assemble_candidates(keywords: Sequence[str], by_keyword: Mapping[str, Sequence]) -> list:
    seen_barcodes: set[str] = set()
    candidates: list = []
    for kw in keywords:
        for p in by_keyword.get(kw.strip().lower(), ()):
            if p.barcode and p.barcode not in seen_barcodes:
                seen_barcodes.add(p.barcode)
                candidates.append(p)
                if len(candidates) >= MAX_CANDIDATES:
                    return candidates
    return candidates


def retrieve_for_row(meal_description: str) -> tuple[list, list[str]]:
    """For one NutriBench row, derive keywords + retrieve OFF candidates.

    Returns (candidates: list[Product], keywords_used: list[str]).
    """
    keywords = extract_food_keywords(meal_description)
    if not keywords:
        return [], keywords
    by_keyword = off_search_many(keywords, k=K_PER_KEYWORD)
    return _assemble_candidates(keywords, by_keyword), keywords


_DEFAULT_RETRIEVE_FOR_ROW = retrieve_for_row


def retrieve_for_rows(
    meal_descriptions: Sequence[str],
    *,
    chunk_size: int = BATCH_KEYWORD_CHUNK_SIZE,
) -> list[tuple[list, list[str]]]:
    """Batch-retrieve OFF candidates for all rows in bounded keyword chunks.

    Extracts keywords for every row up front, deduplicates normalized keywords
    in deterministic insertion order, queries `off_search_many` in chunks of
    `chunk_size` into a run-local map (avoiding LRU cache eviction rescans on
    large splits), and assembles per-row candidates identically to
    `retrieve_for_row`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    row_keywords = [extract_food_keywords(desc) for desc in meal_descriptions]
    unique_keywords: list[str] = []
    seen: set[str] = set()
    for keywords in row_keywords:
        for kw in keywords:
            normalized = kw.strip().lower()
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique_keywords.append(normalized)

    by_keyword: dict[str, list] = {}
    for start in range(0, len(unique_keywords), chunk_size):
        chunk = unique_keywords[start : start + chunk_size]
        by_keyword.update(off_search_many(chunk, k=K_PER_KEYWORD))

    return [(_assemble_candidates(keywords, by_keyword), keywords) for keywords in row_keywords]


# no-dd-sa:python-security/prompt-injection -- offline benchmark; meal_description from frozen NutriBench parquet
def build_rag_prompt(meal_description: str, candidates) -> str:
    candidates_block = (
        "\n".join(p.to_prompt_line() for p in candidates) if candidates else "(no candidates retrieved)"
    )
    return f"""You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with exactly these four numeric keys
(no markdown, no explanation):
  - energy: total kilocalories (kcal)
  - protein: total protein in grams
  - carb: total carbohydrates in grams
  - fat: total fat in grams

{PORTION_NORMALIZATION_PROTOCOL}

REAL FOOD DATABASE  --  Open Food Facts entries to use as your reference.
Each line is `<barcode> | <name> (<brand>) | per100g: <kcal>, <protein>g
pro, <carbs>g c, <fat>g fat`. Multiply each per-100g value by the gram
weight given in the meal description to estimate the contribution.

<food_candidates>
{candidates_block}
</food_candidates>

Meal description:
{meal_description}

Return the JSON now."""


def ollama_generate_rag(
    *,
    model: str,
    meal_description: str,
    candidates,
    decoding: DecodingConfig | None = None,
    decoding_state: _DecodingState | None = None,
) -> tuple[dict | None, float, str]:
    state = _active_decoding_state(decoding_state)
    active_decoding = (
        state.get() if state is not None else (decoding if decoding is not None else make_decoding_config())
    )
    body = {
        "model": model,
        "prompt": build_rag_prompt(meal_description, candidates),
        "stream": False,
        "format": NB_RESPONSE_SCHEMA,
        "options": {
            "num_ctx": 8192,
            "num_predict": 200,
        },
    }
    url = f"{OLLAMA_BASE_URL}/api/generate"
    _validate_http_url(url)
    t0 = time.time()
    try:
        data, effective_decoding = call_with_decoding_fallback(
            lambda req: _post_json(url, req, timeout=OLLAMA_TIMEOUT),
            body,
            active_decoding,
            api="ollama",
        )
    except Exception as e:
        log.warning("RAG runner request failed: %s", e)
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
    log.debug("RAG runner JSON parse failed (raw=%r)", text[:120])
    return None, elapsed, text


def _serialize_candidate(product: object) -> dict[str, object]:
    """Serialize a retrieved Open Food Facts candidate to a JSON-compatible dict."""
    prompt_line_fn = getattr(product, "to_prompt_line", None)
    prompt_line = str(prompt_line_fn()) if callable(prompt_line_fn) else str(product)
    return {
        "name": str(getattr(product, "name", "")),
        "brand": str(getattr(product, "brand", "")),
        "barcode": str(getattr(product, "barcode", "")),
        "kcal_100g": float(getattr(product, "kcal_100g", 0.0)),
        "protein_g_100g": float(getattr(product, "protein_g_100g", 0.0)),
        "carbs_g_100g": float(getattr(product, "carbs_g_100g", 0.0)),
        "fat_g_100g": float(getattr(product, "fat_g_100g", 0.0)),
        "prompt_line": prompt_line,
    }


def _parse_args() -> argparse.Namespace:
    """Parse and validate CLI arguments for the RAG NutriBench runner."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nemotron-3-nano:30b-a3b-q4_K_M")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=20)
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write complete raw responses, retrieved candidates, and grading evidence to JSON",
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
    return args


def _record_and_print_rag_row(
    index: int,
    total: int,
    row: dict,
    candidates: Sequence[object],
    keywords: Sequence[str],
    result: tuple[dict | None, float, str],
    metrics: RunMetrics,
    candidate_counts: list[int],
    *,
    evidence: Mapping[str, object] | None = None,
    evidence_rows: list[dict[str, object]] | None = None,
) -> None:
    """Record one RAG row's metrics, evidence, and formatted progress output."""
    parsed, elapsed, raw = result
    candidate_counts.append(len(candidates))
    kw_str = "+".join(keywords[:3])[:30]
    reasoning = str(evidence.get("reasoning", "")) if evidence else ""
    retries_raw = evidence.get("retries", []) if evidence else []
    retries = list(retries_raw) if isinstance(retries_raw, list) else []
    serialized_cands = [_serialize_candidate(p) for p in candidates] if evidence_rows is not None else None

    if parsed is None:
        is_err = is_transport_error(raw)
        if is_err:
            metrics.record_error()
            label = "HTTP-ERROR"
        else:
            metrics.record_parse_failure(elapsed)
            label = "PARSE-FAIL"
        if evidence_rows is not None:
            evidence_rows.append(
                build_evidence_row(
                    index=index,
                    row=row,
                    raw_text=raw,
                    elapsed_s=elapsed,
                    reasoning=reasoning,
                    retries=retries,
                    transport_error=is_err,
                    keywords=keywords,
                    retrieved_candidates=serialized_cands,
                )
            )
        print(
            f"  {index:3d}/{total} {label}  {elapsed:5.1f}s  cand={len(candidates):2d}  kw=[{kw_str}]  {raw[:60]}"
        )
        return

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
                keywords=keywords,
                retrieved_candidates=serialized_cands,
            )
        )
    metrics.record_row(row_grade, elapsed)
    line = [f"{axis[0]}={'ok' if row_grade.axes[axis].passed else 'X'}" for axis in AXES]
    pred_energy = format_axis_value(row_grade.axes["energy"].predicted, ".0f")
    print(
        f"  {index:3d}/{total} {' '.join(line)}  {elapsed:5.1f}s  cand={len(candidates):2d}  kw=[{kw_str}]  "
        f"| g={row['energy']:.0f} pred={pred_energy}"
    )


def _print_rag_summary(
    model: str,
    split: str,
    metrics: RunMetrics,
    candidate_counts: list[int],
) -> None:
    """Print the formatted RAG results banner, candidate stats, pass rates, and latencies."""
    print()
    print("=" * 60)
    print(f"  RESULTS  --  {model} on {split} (RAG)")
    print("=" * 60)
    print(f"  parse rate: {100 * metrics.parse_rate():.1f}%  ({metrics.parsed_rows}/{metrics.total_rows})")
    if candidate_counts:
        print(
            f"  candidates per row: mean={sum(candidate_counts) / len(candidate_counts):.1f}, min={min(candidate_counts)}, max={max(candidate_counts)}"
        )
    for line in format_axis_summary_lines(metrics, tol=TOLERANCE):
        print(line)
    p95 = metrics.p95_latency()
    mean_lat = metrics.mean_latency()
    if p95 is not None and mean_lat is not None:
        print(f"  p95 latency: {p95:.1f}s")
        print(f"  mean latency: {mean_lat:.1f}s")
    print()


def main() -> int:
    args = _parse_args()
    if args.rescore is not None:
        return rescore_artifact(args.rescore, expected_runner="rag")

    corpus_verification = _check_corpus_or_exit(args.allow_unfrozen)
    if corpus_verification is None:
        return 2

    decoding_state = _DecodingState(decoding_config_from_args(args))
    initial_decoding = decoding_state.get()
    rows = load_split(args.split, args.max_rows)
    print(f"\n=== NutriBench RAG eval  --  model={args.model} split={args.split} rows={len(rows)} ===\n")

    # Preserve backwards compatibility for callers/tests that monkeypatch `retrieve_for_row`.
    if retrieve_for_row is _DEFAULT_RETRIEVE_FOR_ROW:
        retrieved = retrieve_for_rows([row["meal_description"] for row in rows])
    else:
        retrieved = [retrieve_for_row(row["meal_description"]) for row in rows]
    metrics = RunMetrics()
    candidate_counts: list[int] = []
    evidence_rows: list[dict[str, object]] | None = [] if args.output else None

    row_pairs = list(zip(rows, retrieved, strict=True))
    checkpoint_metadata = {
        "runner": "rag",
        "model": args.model,
        "split": args.split,
        "max_rows": args.max_rows,
        "temperature": initial_decoding.temperature,
        "seed": initial_decoding.seed,
        "rows": len(rows),
    }
    results_with_ev = _run_rows_with_evidence(
        rows,
        lambda idx, row: ollama_generate_rag(
            model=args.model,
            meal_description=row["meal_description"],
            candidates=retrieved[idx][0],
        ),
        concurrency=args.concurrency,
        checkpoint_path=args.checkpoint,
        checkpoint_metadata=checkpoint_metadata,
        decoding_state=decoding_state,
    )
    for i, ((row, (candidates, keywords)), (result, ev)) in enumerate(
        zip(row_pairs, results_with_ev, strict=True), start=1
    ):
        _record_and_print_rag_row(
            i,
            len(rows),
            row,
            candidates,
            keywords,
            result,
            metrics,
            candidate_counts,
            evidence=ev,
            evidence_rows=evidence_rows,
        )

    _print_rag_summary(args.model, args.split, metrics, candidate_counts)
    if args.output and evidence_rows is not None:
        provenance = _attach_corpus_freeze(
            build_provenance(
                suite="nutrition",
                model=args.model,
                decoding=decoding_state.get(),
                endpoint_url=f"{OLLAMA_BASE_URL}/api/generate",
                corpus_sha256=sha256_json(rows),
                prompt_sha256=sha256_json(
                    {"prompt_template": build_rag_prompt("", ()), "schema": NB_RESPONSE_SCHEMA}
                ),
                runner_params={
                    "runner": "rag",
                    "split": args.split,
                    "max_rows": args.max_rows,
                    "concurrency": args.concurrency,
                    "tolerance": TOLERANCE,
                    "k_per_keyword": K_PER_KEYWORD,
                    "max_candidates": MAX_CANDIDATES,
                    "num_ctx": 8192,
                    "num_predict": 200,
                    "allow_unfrozen": bool(args.allow_unfrozen),
                },
            ),
            corpus_verification,
        )
        write_evidence_artifact(
            args.output,
            runner_name="rag",
            model=args.model,
            source=f"split={args.split}",
            run_config={
                "split": args.split,
                "max_rows": args.max_rows,
                "tolerance": TOLERANCE,
                "k_per_keyword": K_PER_KEYWORD,
                "max_candidates": MAX_CANDIDATES,
                "frozen": corpus_verification.frozen,
            },
            rows=evidence_rows,
            summary=build_run_summary(metrics, candidate_counts=candidate_counts),
            provenance=provenance,
        )
    return 1 if metrics.error_rows > 0 else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
