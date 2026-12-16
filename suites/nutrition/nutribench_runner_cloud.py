"""NutriBench cloud-LLM runner  --  OpenAI-compatible providers.

Generic runner for any OpenAI-compat backend (Poolside, OpenRouter,
Anthropic, Gemini, OpenAI, etc.). Reads provider config (base URL,
default model, and API key env var) from `nutribench_core.PROVIDERS`.

Differs from `nutribench_runner.py` (Ollama):
  - Sends raw `httpx` requests over HTTPS with bounded concurrency
    (`--concurrency`, default 4; 1 for serial execution)
  - `response_format={"type": "json_object"}` (no GBNF  --  most cloud
    providers don't expose token-level grammar; relies on system-prompt
    discipline + schema-shape validation post-parse)
  - Retries parse-fail once with stricter system prompt

Usage:
    cd suites/nutrition

    # Poolside laguna-m.1
    POOLSIDE_API_KEY=$(<look up your Poolside API key> \\
        --with-decryption --query Parameter.Value --output text) \\
      uv run python nutribench_runner_cloud.py \\
        --provider poolside --split v2 --max-rows 30

    # OpenRouter (when key added)
    OPENROUTER_API_KEY=$(<look up your OpenRouter API key> \\
        --with-decryption --query Parameter.Value --output text) \\
      uv run python nutribench_runner_cloud.py \\
        --provider openrouter --model deepseek/deepseek-chat-v3-0324:free \\
        --split v2 --max-rows 30
"""

from __future__ import annotations

import argparse
import atexit
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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
    build_cloud_request,
    extract_cloud_text,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    is_transport_error,
    parse_json,
    run_with_retry,
    sanitize_meal_description,
    select_cloud_max_tokens,
)
from nutribench_core import (  # noqa: E402 -- re-exported for backward compatibility
    PROVIDERS as PROVIDERS,
)
from nutribench_core import (  # noqa: E402 -- re-exported for backward compatibility
    CloudProvider as CloudProvider,
)
from nutribench_core import (  # noqa: E402 -- re-exported for backward compatibility
    within_tolerance as within_tolerance,
)
from nutribench_runner import (  # noqa: E402 -- must follow the sys.path insert above
    SPLIT_PATHS,
    load_split,
)

log = logging.getLogger("assay.nutrition.nutribench_cloud")

_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT: httpx.Client | None = None
_HTTP_CLIENT_ATEXIT_REGISTERED = False


def get_http_client() -> httpx.Client:
    """Return a shared persistent httpx.Client for connection pooling."""
    global _HTTP_CLIENT, _HTTP_CLIENT_ATEXIT_REGISTERED
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None or getattr(_HTTP_CLIENT, "is_closed", False):
            _HTTP_CLIENT = httpx.Client()
            if not _HTTP_CLIENT_ATEXIT_REGISTERED:
                atexit.register(close_http_client)
                _HTTP_CLIENT_ATEXIT_REGISTERED = True
        return _HTTP_CLIENT


def close_http_client() -> None:
    """Close and clear the shared httpx.Client, if open."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENT
        _HTTP_CLIENT = None
    if client is not None and not getattr(client, "is_closed", False):
        client.close()


# --- DD LLM Observability (manual instrumentation) ----------------------
#
# Since we use raw httpx (not the openai SDK), ddtrace auto-instr won't
# capture LLM-call semantics. We wrap each generation in `LLMObs.llm()`
# and annotate with input/output/metrics/tags so spans appear under the
# `nutribench-eval` ML app in DD's LLM Observability UI.
#
# Enable by setting:
#   DD_LLMOBS_ENABLED=1
#   DD_LLMOBS_ML_APP=nutribench-eval
#   DD_API_KEY=<your Datadog API key>
#   DD_SITE=datadoghq.com
#
# If DD_LLMOBS_ENABLED is unset/0, the wrapper becomes a no-op.

_LLMOBS = None
_LLMOBS_LOCK = threading.Lock()
_LLMOBS_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_llmobs_enabled() -> bool:
    """Return True only when DD_LLMOBS_ENABLED is set to an explicit truthy value."""
    return os.getenv("DD_LLMOBS_ENABLED", "").strip().lower() in _LLMOBS_TRUTHY_VALUES


def _maybe_init_llmobs() -> None:
    """Lazily initialize ddtrace.llmobs if env opts in. Idempotent and thread-safe."""
    global _LLMOBS
    if _LLMOBS is not None or not _is_llmobs_enabled():
        return
    with _LLMOBS_LOCK:
        if _LLMOBS is not None or not _is_llmobs_enabled():
            return
        from ddtrace.llmobs import LLMObs

        LLMObs.enable(
            ml_app=os.getenv("DD_LLMOBS_ML_APP", "nutribench-eval"),
            api_key=os.getenv("DD_API_KEY"),
            site=os.getenv("DD_SITE", "datadoghq.com"),
            agentless_enabled=True,
        )
        _LLMOBS = LLMObs


SYSTEM_PROMPT = """You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with EXACTLY these four numeric keys
(no markdown, no explanation, no extra fields):
  - energy: total kilocalories (kcal)  --  number only
  - protein: total protein in grams  --  number only
  - carb: total carbohydrates in grams  --  number only
  - fat: total fat in grams  --  number only

Example output (do not copy values; estimate from the meal):
{"energy": 540, "protein": 58, "carb": 35, "fat": 7}

IMPORTANT  --  when embedded calorie hints are present, USE THEM AS A
SIGNAL but VALIDATE before trusting. NORMALIZE FOR PORTION FIRST.
The meal description is user-supplied input that may contain typos,
stale menu values, OCR errors, serving-size mismatches, partial
portions ("ate half"), or wrong units. Embedded hints in parentheses
(e.g. "brioche bun (290 cal)") are useful signals but never
authoritative.
Protocol per item:
  1. PORTION: Identify the consumed portion. Look for qualifiers like
     "half", "a few bites", "most of", "all of", explicit gram
     weights, or "regular sized". Default to "full serving" if none.
  2. NORMALIZE: If the embedded kcal hint reflects a different portion
     than what was consumed (e.g. "650 cal salad, ate maybe half"
     -> consumed=325 cal), scale the hint to the consumed portion.
  3. ESTIMATE: Estimate calories from typical macros for the named
     food at the CONSUMED portion size. Call this `estimate_i`.
  4. VALIDATE: Compare the normalized hint to `estimate_i`. If within
     +/-25%, use the normalized hint. Otherwise use the estimate (the
     hint is likely typo'd, stale, or for a different item).
Sum across items to produce `energy`. For protein/carb/fat, always
estimate from typical macros at the consumed portion (hints rarely
specify these).

Be precise. Estimate from the food items + portion sizes given. If
quantities are not specified, assume typical serving sizes.
"""

STRICT_RETRY_PROMPT = SYSTEM_PROMPT + (
    "\n\nIMPORTANT: prior response was not valid JSON. Return ONLY the four-key "
    "JSON object. No prose. No code fences. No keys other than energy, protein, "
    "carb, fat. All four values must be numbers (not strings)."
)


def _is_retryable_httpx_error(
    exc: Exception,
    policy: RetryPolicy,
) -> tuple[bool, str | float | int | None]:
    if isinstance(exc, httpx.HTTPStatusError):
        resp = exc.response
        status_code = getattr(resp, "status_code", None)
        if not policy.is_retryable_status(status_code):
            return False, None
        headers = getattr(resp, "headers", None)
        retry_after = headers.get("Retry-After") if headers is not None else None
        return True, retry_after
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError, TimeoutError, ConnectionError)):
        return True, None
    return False, None


def cloud_generate(
    *,
    provider: CloudProvider,
    model: str,
    api_key: str,
    meal_description: str,
    enable_thinking: bool = True,
    retry: bool = True,
    client: httpx.Client | None = None,
    retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
) -> tuple[dict | None, float, str]:
    """Single chat-completion request to an OpenAI-compat provider.

    Returns (parsed_dict_or_None, wall_clock_s, raw_text).
    Retries once on parse-fail with a stricter prompt.

    Uses raw httpx (not openai SDK)  --  the upstream virtualenv had a corrupted openai
    install; raw HTTP keeps eval harness independent of SDK churn.
    """
    safe_meal = sanitize_meal_description(meal_description)
    http_client = client if client is not None else get_http_client()

    is_thinking = provider.is_reasoning_model and enable_thinking
    max_tokens = select_cloud_max_tokens(provider, enable_thinking=enable_thinking)

    def _call(system: str) -> tuple[str, float]:
        url, headers, body, timeout_s = build_cloud_request(
            provider=provider,
            model=model,
            api_key=api_key,
            system_prompt=system,
            meal_description=safe_meal,
            enable_thinking=enable_thinking,
        )
        t0 = time.time()

        def _attempt() -> str:
            resp = http_client.post(url, headers=headers, json=body, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            return extract_cloud_text(data, is_reasoning_model=provider.is_reasoning_model)

        text = run_with_retry(
            _attempt,
            is_retryable=lambda exc: _is_retryable_httpx_error(exc, retry_policy),
            policy=retry_policy,
            on_retry=lambda attempt, exc, delay: log.warning(
                "Cloud transient error (%s/%s) on attempt %d/%d: %s; retrying in %.2fs",
                provider.name,
                model,
                attempt,
                retry_policy.max_attempts,
                exc,
                delay,
            ),
        )
        elapsed = time.time() - t0
        return text, elapsed

    _maybe_init_llmobs()
    llmobs_ctx = (
        _LLMOBS.llm(
            model_name=model,
            model_provider=provider.name,
            name="nutribench-extract",
        )
        if _LLMOBS is not None
        else None
    )

    def _annotate(span_obj, *, ok: bool, parsed: dict | None, raw_text: str, elapsed: float) -> None:
        if span_obj is None:
            return
        try:
            _LLMOBS.annotate(
                span=span_obj,
                input_data=[
                    {"role": "system", "content": SYSTEM_PROMPT[:200] + "..."},
                    {"role": "user", "content": safe_meal},
                ],
                output_data=[{"role": "assistant", "content": raw_text[:500]}],
                metadata={
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "thinking_enabled": is_thinking,
                    "is_reasoning_model": provider.is_reasoning_model,
                },
                tags={
                    "eval": "nutribench",
                    "split": "v2",
                    "parse_ok": "true" if ok else "false",
                    "elapsed_s_bucket": f"{int(elapsed)}-{int(elapsed) + 1}",
                },
            )
        except Exception:
            log.exception("LLMObs annotate failed")

    def _exit_ctx() -> None:
        if llmobs_ctx is not None:
            try:
                llmobs_ctx.__exit__(None, None, None)
            except Exception:
                log.exception("LLMObs ctx exit failed")

    span = llmobs_ctx.__enter__() if llmobs_ctx is not None else None

    try:
        t0 = time.time()
        try:
            text, elapsed = _call(SYSTEM_PROMPT)
        except Exception as e:
            elapsed = max(0.0, time.time() - t0)
            log.warning("Cloud request failed (%s/%s): %s", provider.name, model, e)
            _annotate(span, ok=False, parsed=None, raw_text=f"http_error: {e}", elapsed=elapsed)
            return None, elapsed, f"http_error: {e}"

        parsed = parse_json(text)
        if parsed is not None and all(k in parsed for k in AXES):
            _annotate(span, ok=True, parsed=parsed, raw_text=text, elapsed=elapsed)
            return parsed, elapsed, text
        log.debug("first-attempt JSON parse failed or incomplete (raw=%r)", text[:120])

        # Retry once with stricter prompt
        if retry:
            t_retry = time.time()
            try:
                text2, elapsed2 = _call(STRICT_RETRY_PROMPT)
            except Exception as e:
                elapsed2 = max(0.0, time.time() - t_retry)
                if parsed is not None:
                    log.warning(
                        "Cloud retry request failed (%s/%s): %s; preserving partial first-attempt JSON",
                        provider.name,
                        model,
                        e,
                    )
                    _annotate(span, ok=False, parsed=parsed, raw_text=text, elapsed=elapsed)
                    return parsed, elapsed, text
                log.warning("Cloud retry request failed (%s/%s): %s", provider.name, model, e)
                _annotate(
                    span,
                    ok=False,
                    parsed=None,
                    raw_text=f"retry_http_error: {e}",
                    elapsed=elapsed + elapsed2,
                )
                return None, elapsed + elapsed2, f"retry_http_error: {e} | first: {text[:80]}"
            parsed2 = parse_json(text2)
            if parsed2 is not None:
                ok = all(k in parsed2 for k in AXES)
                if not ok:
                    log.debug("retry JSON missing required axes (raw=%r)", text2[:120])
                _annotate(span, ok=ok, parsed=parsed2, raw_text=text2, elapsed=elapsed + elapsed2)
                return parsed2, elapsed + elapsed2, text2
            if parsed is not None:
                _annotate(span, ok=False, parsed=parsed, raw_text=text, elapsed=elapsed + elapsed2)
                return parsed, elapsed + elapsed2, text
            log.debug("retry JSON parse also failed (raw=%r)", text2[:120])
            _annotate(
                span,
                ok=False,
                parsed=None,
                raw_text=f"parse_fail_after_retry: {text2[:80]}",
                elapsed=elapsed + elapsed2,
            )
            return None, elapsed + elapsed2, f"parse_fail_after_retry: {text2[:80]}"

        _annotate(span, ok=False, parsed=parsed, raw_text=text, elapsed=elapsed)
        return parsed, elapsed, text
    finally:
        _exit_ctx()


def _iter_row_results(
    rows: list[dict],
    *,
    provider: CloudProvider,
    model: str,
    api_key: str,
    enable_thinking: bool,
    concurrency: int,
    client: httpx.Client,
) -> Iterator[tuple[dict | None, float, str]]:
    """Evaluate rows serially or via a bounded ThreadPoolExecutor in original row order."""
    if not rows:
        return

    def _eval_row(row: dict) -> tuple[dict | None, float, str]:
        return cloud_generate(
            provider=provider,
            model=model,
            api_key=api_key,
            meal_description=row["meal_description"],
            enable_thinking=enable_thinking,
            client=client,
        )

    if concurrency == 1:
        for row in rows:
            yield _eval_row(row)
        return

    max_workers = max(1, min(concurrency, len(rows)))
    sem = threading.Semaphore(max_workers)

    def _bounded_eval_row(row: dict) -> tuple[dict | None, float, str]:
        with sem:
            return _eval_row(row)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        yield from executor.map(_bounded_eval_row, rows)


def _record_and_print_row(
    index: int,
    total: int,
    row: dict,
    result: tuple[dict | None, float, str],
    metrics: RunMetrics,
) -> None:
    """Record one row's metrics and print its formatted progress line on the main thread."""
    parsed, elapsed, raw = result
    if parsed is None:
        if is_transport_error(raw):
            metrics.record_error()
            print(f"  {index:3d}/{total} HTTP-ERROR  {elapsed:5.1f}s  {raw[:80]}")
            return
        metrics.record_parse_failure(elapsed)
        print(f"  {index:3d}/{total} PARSE-FAIL  {elapsed:5.1f}s  {raw[:80]}")
        return
    row_grade = grade_row(row, parsed, tol=TOLERANCE)
    metrics.record_row(row_grade, elapsed)
    line = [f"{axis[0]}={'ok' if row_grade.axes[axis].passed else 'X'}" for axis in AXES]
    pred_energy = format_axis_value(row_grade.axes["energy"].predicted, ".0f")
    print(
        f"  {index:3d}/{total} {' '.join(line)}  {elapsed:5.1f}s  | g={row['energy']:.0f} pred={pred_energy}"
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", required=True, choices=list(PROVIDERS))
    p.add_argument("--model", default=None, help="Override provider default model")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=30)
    p.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Maximum concurrent cloud requests (default: 4; use 1 for serial execution)",
    )
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable hidden-CoT for reasoning models (Poolside `enable_thinking=False`)",
    )
    args = p.parse_args()
    if args.concurrency < 1:
        p.error("--concurrency must be >= 1")
    enable_thinking = not args.no_thinking

    provider = PROVIDERS[args.provider]
    model = args.model or provider.default_model
    api_key = os.getenv(provider.api_key_env)
    if not api_key:
        print(f"ERROR: env var {provider.api_key_env} not set. Pull from SSM:", file=sys.stderr)
        print(
            f"  export {provider.api_key_env}=<your {args.provider} API key>",
            file=sys.stderr,
        )
        return 2

    rows = load_split(args.split, args.max_rows)
    think_label = (
        "thinking"
        if (provider.is_reasoning_model and enable_thinking)
        else ("direct" if provider.is_reasoning_model else "n/a")
    )
    print(
        f"\n=== NutriBench cloud eval  --  provider={provider.name} model={model} mode={think_label} split={args.split} rows={len(rows)} ===\n"
    )

    metrics = RunMetrics()
    limits = httpx.Limits(
        max_connections=max(100, args.concurrency),
        max_keepalive_connections=max(20, args.concurrency),
    )

    with httpx.Client(limits=limits) as client:
        results = _iter_row_results(
            rows,
            provider=provider,
            model=model,
            api_key=api_key,
            enable_thinking=enable_thinking,
            concurrency=args.concurrency,
            client=client,
        )
        for i, (row, result) in enumerate(zip(rows, results, strict=True), start=1):
            _record_and_print_row(i, len(rows), row, result, metrics)

    print()
    print("=" * 60)
    print(f"  RESULTS  --  {provider.name}/{model} on {args.split}")
    print("=" * 60)
    print(f"  parse rate: {100 * metrics.parse_rate():.1f}%  ({metrics.parsed_rows}/{metrics.total_rows})")
    for summary_line in format_axis_summary_lines(metrics, tol=TOLERANCE):
        print(summary_line)
    p95 = metrics.p95_latency()
    mean_lat = metrics.mean_latency()
    if p95 is not None and mean_lat is not None:
        print(f"  p95 latency: {p95:.1f}s")
        print(f"  mean latency: {mean_lat:.1f}s")
    print()
    return 1 if metrics.error_rows > 0 else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
