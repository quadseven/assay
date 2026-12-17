"""NutriBench CoT variant  --  base prompt + embedded scratchpad reasoning.

Hypothesis: nutrition extraction is arithmetic-heavy (per-100g x grams =
total). Forcing the model to emit step-by-step reasoning BEFORE numerics
(via schema field ordering) trades latency for accuracy. With
`format=<schema>`, the GBNF grammar enforces the order of JSON properties,
so a `reasoning` string field placed first acts as a token-level
scratchpad the model must fill before producing the four numbers.

Schema diff vs base nutribench_runner.NB_RESPONSE_SCHEMA:
  + reasoning (string, required)  --  comes first in the property order

Prompt diff:
  + explicit "Walk through: list items, per-100g lookup, multiply,
    sum, then output totals" instructions

This isolates the CoT effect from the RAG effect  --  same model + same
data + same grader as base, only the prompt+schema change.

Usage:
    cd suites/nutrition
    OLLAMA_BASE_URL=http://localhost:11434 \\
      uv run python nutribench_runner_cot.py \\
        --model nemotron-3-nano:30b-a3b-q4_K_M \\
        --split v2 --max-rows 30
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Mapping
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
from provenance import (  # noqa: E402 -- must follow the sys.path insert above
    DecodingConfig,
    add_decoding_args,
    build_provenance,
    call_with_decoding_fallback,
    decoding_config_from_args,
    make_decoding_config,
    sha256_json,
)

log = logging.getLogger("assay.nutrition.nutribench_cot")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "300"))


COT_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        # `reasoning` first -> grammar forces it filled before numerics.
        # Acts as a token-level scratchpad.
        "reasoning": {"type": "string"},
        "energy": {"type": "number"},
        "protein": {"type": "number"},
        "carb": {"type": "number"},
        "fat": {"type": "number"},
    },
    "required": ["reasoning", "energy", "protein", "carb", "fat"],
}


COT_SYSTEM_PROMPT = f"""You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with these five fields, in this order:
  1. reasoning: short prose. Walk through:
       a. List each food item from the description with its gram weight
       b. For each item, state typical per-100g macros (kcal/protein/carb/fat)
       c. Multiply per-100g values by (grams / 100) for that item
       d. Sum across items to get totals
  2. energy: total kilocalories (kcal)  --  number only
  3. protein: total protein in grams  --  number only
  4. carb: total carbohydrates in grams  --  number only
  5. fat: total fat in grams  --  number only

{PORTION_NORMALIZATION_PROTOCOL}

Be precise. Show the arithmetic in `reasoning`. Then write the four totals.
"""


def ollama_generate_cot(
    *,
    model: str,
    meal_description: str,
    decoding: DecodingConfig | None = None,
    decoding_state: _DecodingState | None = None,
) -> tuple[dict | None, float, str]:
    state = _active_decoding_state(decoding_state)
    active_decoding = (
        state.get() if state is not None else (decoding if decoding is not None else make_decoding_config())
    )
    body = {
        "model": model,
        # no-dd-sa:python-security/prompt-injection -- offline benchmark; meal_description from frozen NutriBench parquet
        "prompt": f"{COT_SYSTEM_PROMPT}\n\nMeal description:\n{meal_description}\n\nReturn the JSON now.",
        "stream": False,
        "format": COT_RESPONSE_SCHEMA,
        "options": {
            "num_ctx": 4096,
            # CoT scratchpad eats tokens. Bump from base 200 -> 800.
            "num_predict": 800,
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
        log.warning("CoT runner request failed: %s", e)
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
    log.debug("CoT runner JSON parse failed (raw=%r)", text[:120])
    return None, elapsed, text


def _parse_args() -> argparse.Namespace:
    """Parse and validate CLI arguments for the CoT NutriBench runner."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nemotron-3-nano:30b-a3b-q4_K_M")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=20)
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write complete raw responses, reasoning, and grading evidence to JSON",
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
    p.add_argument("--show-reasoning", action="store_true", help="Print first 200 chars of reasoning per row")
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


def _load_cot_inputs(args: argparse.Namespace) -> list[dict]:
    """Load NutriBench split rows for CoT evaluation."""
    return load_split(args.split, args.max_rows)


def _record_and_print_cot_row(
    index: int,
    total: int,
    row: dict,
    result: tuple[dict | None, float, str],
    metrics: RunMetrics,
    reasoning_tokens: list[int],
    *,
    show_reasoning: bool = False,
    evidence: Mapping[str, object] | None = None,
    evidence_rows: list[dict[str, object]] | None = None,
) -> None:
    """Record one CoT row's metrics and print its formatted progress line."""
    parsed, elapsed, raw = result
    ev_reasoning = str(evidence.get("reasoning", "")) if evidence else ""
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
                        reasoning=ev_reasoning,
                        retries=retries,
                        transport_error=True,
                    )
                )
            print(f"  {index:3d}/{total} HTTP-ERROR  {elapsed:5.1f}s  {raw[:80]}")
            return
        if evidence_rows is not None:
            evidence_rows.append(
                build_evidence_row(
                    index=index,
                    row=row,
                    raw_text=raw,
                    elapsed_s=elapsed,
                    reasoning=ev_reasoning,
                    retries=retries,
                )
            )
        metrics.record_parse_failure(elapsed)
        print(f"  {index:3d}/{total} PARSE-FAIL  {elapsed:5.1f}s  {raw[:80]}")
        return

    reasoning_raw = parsed.get("reasoning")
    reasoning = reasoning_raw if isinstance(reasoning_raw, str) else ""
    stored_reasoning = reasoning if reasoning else ev_reasoning
    word_count = len(reasoning.split())
    reasoning_tokens.append(word_count)
    row_grade = grade_row(row, parsed, tol=TOLERANCE)
    if evidence_rows is not None:
        evidence_rows.append(
            build_evidence_row(
                index=index,
                row=row,
                raw_text=raw,
                elapsed_s=elapsed,
                reasoning=stored_reasoning,
                retries=retries,
                row_grade=row_grade,
            )
        )
    metrics.record_row(row_grade, elapsed)
    line = [f"{axis[0]}={'ok' if row_grade.axes[axis].passed else 'X'}" for axis in AXES]
    pred_energy = format_axis_value(row_grade.axes["energy"].predicted, ".0f")
    print(
        f"  {index:3d}/{total} {' '.join(line)}  {elapsed:5.1f}s  rsn={word_count:3d}w  "
        f"| g={row['energy']:.0f} pred={pred_energy}"
    )
    if show_reasoning:
        print(f"    +- {reasoning[:200]}")


def _print_cot_summary(
    model: str,
    split: str,
    metrics: RunMetrics,
    reasoning_tokens: list[int],
) -> None:
    """Print the formatted CoT results banner, reasoning stats, pass rates, and latencies."""
    print()
    print("=" * 60)
    print(f"  RESULTS  --  {model} on {split} (CoT)")
    print("=" * 60)
    print(f"  parse rate: {100 * metrics.parse_rate():.1f}%  ({metrics.parsed_rows}/{metrics.total_rows})")
    if reasoning_tokens:
        print(
            f"  reasoning length (words): mean={sum(reasoning_tokens) / len(reasoning_tokens):.0f}, max={max(reasoning_tokens)}"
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
        return rescore_artifact(args.rescore, expected_runner="cot")

    corpus_verification = _check_corpus_or_exit(args.allow_unfrozen)
    if corpus_verification is None:
        return 2

    decoding_state = _DecodingState(decoding_config_from_args(args))
    initial_decoding = decoding_state.get()
    rows = _load_cot_inputs(args)
    print(f"\n=== NutriBench CoT eval  --  model={args.model} split={args.split} rows={len(rows)} ===\n")

    metrics = RunMetrics()
    reasoning_tokens: list[int] = []
    evidence_rows: list[dict[str, object]] | None = [] if args.output else None
    checkpoint_metadata = {
        "runner": "cot",
        "model": args.model,
        "split": args.split,
        "max_rows": args.max_rows,
        "temperature": initial_decoding.temperature,
        "seed": initial_decoding.seed,
        "rows": len(rows),
    }
    results_with_ev = _run_rows_with_evidence(
        rows,
        lambda _idx, row: ollama_generate_cot(
            model=args.model,
            meal_description=row["meal_description"],
        ),
        concurrency=args.concurrency,
        checkpoint_path=args.checkpoint,
        checkpoint_metadata=checkpoint_metadata,
        decoding_state=decoding_state,
    )
    for i, (row, (result, ev)) in enumerate(zip(rows, results_with_ev, strict=True), start=1):
        _record_and_print_cot_row(
            i,
            len(rows),
            row,
            result,
            metrics,
            reasoning_tokens,
            show_reasoning=args.show_reasoning,
            evidence=ev,
            evidence_rows=evidence_rows,
        )

    _print_cot_summary(args.model, args.split, metrics, reasoning_tokens)
    if args.output and evidence_rows is not None:
        provenance = _attach_corpus_freeze(
            build_provenance(
                suite="nutrition",
                model=args.model,
                decoding=decoding_state.get(),
                endpoint_url=f"{OLLAMA_BASE_URL}/api/generate",
                corpus_sha256=sha256_json(rows),
                prompt_sha256=sha256_json(
                    {"system_prompt": COT_SYSTEM_PROMPT, "schema": COT_RESPONSE_SCHEMA}
                ),
                runner_params={
                    "runner": "cot",
                    "split": args.split,
                    "max_rows": args.max_rows,
                    "concurrency": args.concurrency,
                    "show_reasoning": args.show_reasoning,
                    "tolerance": TOLERANCE,
                    "num_ctx": 4096,
                    "num_predict": 800,
                    "allow_unfrozen": bool(args.allow_unfrozen),
                },
            ),
            corpus_verification,
        )
        write_evidence_artifact(
            args.output,
            runner_name="cot",
            model=args.model,
            source=f"split={args.split}",
            run_config={
                "split": args.split,
                "max_rows": args.max_rows,
                "tolerance": TOLERANCE,
                "frozen": corpus_verification.frozen,
            },
            rows=evidence_rows,
            summary=build_run_summary(metrics, reasoning_words=reasoning_tokens),
            provenance=provenance,
        )
    return 1 if metrics.error_rows > 0 else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
