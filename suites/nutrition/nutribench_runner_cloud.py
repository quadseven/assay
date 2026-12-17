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
import contextlib
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import httpx

# Sibling modules in this suite are imported by bare name, so the
# suite directory has to be importable when run as a script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from checkpoint import RunCheckpoint  # noqa: E402 -- must follow the sys.path insert above
from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    DEFAULT_RETRY_POLICY,
    PORTION_NORMALIZATION_PROTOCOL,
    TOLERANCE,
    RetryPolicy,
    RunMetrics,
    build_cloud_request,
    build_evidence_row,
    build_run_summary,
    extract_cloud_raw_content,
    extract_cloud_reasoning,
    extract_cloud_text,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    is_transport_error,
    map_bounded_ordered,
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
from nutribench_http import (  # noqa: E402 -- re-exported for backward compatibility
    close_http_client as close_http_client,
)
from nutribench_http import (  # noqa: E402 -- re-exported for backward compatibility
    get_http_client as get_http_client,
)
from nutribench_runner import (  # noqa: E402 -- must follow the sys.path insert above
    SPLIT_PATHS,
    _attach_corpus_freeze,
    _capture_call_evidence,
    _check_corpus_or_exit,
    _DecodingState,
    _record_retry_event,
    _set_call_evidence,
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

log = logging.getLogger("assay.nutrition.nutribench_cloud")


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


@contextlib.contextmanager
def llmobs_span(
    *,
    model_name: str,
    model_provider: str,
    name: str = "nutribench-extract",
) -> Iterator[Callable[..., None]]:
    """Enter an optional DD LLMObs LLM span and yield a safe annotation callback."""
    _maybe_init_llmobs()
    llmobs = _LLMOBS
    llmobs_ctx = (
        llmobs.llm(
            model_name=model_name,
            model_provider=model_provider,
            name=name,
        )
        if llmobs is not None
        else None
    )
    span = llmobs_ctx.__enter__() if llmobs_ctx is not None else None

    def _annotate(
        *,
        input_data: list[dict[str, str]],
        output_data: list[dict[str, str]],
        metadata: dict[str, object] | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        if span is None or llmobs is None:
            return
        try:
            llmobs.annotate(
                span=span,
                input_data=input_data,
                output_data=output_data,
                metadata=metadata,
                tags=tags,
            )
        except Exception:
            log.exception("LLMObs annotate failed")

    try:
        yield _annotate
    finally:
        if llmobs_ctx is not None:
            try:
                llmobs_ctx.__exit__(None, None, None)
            except Exception:
                log.exception("LLMObs ctx exit failed")


SYSTEM_PROMPT = f"""You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with EXACTLY these four numeric keys
(no markdown, no explanation, no extra fields):
  - energy: total kilocalories (kcal)  --  number only
  - protein: total protein in grams  --  number only
  - carb: total carbohydrates in grams  --  number only
  - fat: total fat in grams  --  number only

Example output (do not copy values; estimate from the meal):
{{"energy": 540, "protein": 58, "carb": 35, "fat": 7}}

{PORTION_NORMALIZATION_PROTOCOL}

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


def _has_all_axes(parsed: dict | None) -> bool:
    """Return True when parsed JSON contains all four required nutrition axes."""
    return parsed is not None and all(k in parsed for k in AXES)


def _execute_cloud_call(
    *,
    http_client: httpx.Client,
    provider: CloudProvider,
    model: str,
    api_key: str,
    system_prompt: str,
    safe_meal: str,
    enable_thinking: bool,
    retry_policy: RetryPolicy,
    decoding: DecodingConfig | None = None,
    decoding_state: _DecodingState | None = None,
) -> tuple[str, float]:
    """Build and send one cloud chat-completion request with bounded transient retries."""
    active_decoding = (
        decoding_state.get()
        if decoding_state is not None
        else (decoding if decoding is not None else make_decoding_config())
    )
    url, headers, body, timeout_s = build_cloud_request(
        provider=provider,
        model=model,
        api_key=api_key,
        system_prompt=system_prompt,
        meal_description=safe_meal,
        enable_thinking=enable_thinking,
    )
    t0 = time.time()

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
            "Cloud transient error (%s/%s) on attempt %d/%d: %s; retrying in %.2fs",
            provider.name,
            model,
            attempt,
            retry_policy.max_attempts,
            exc,
            delay,
        )

    def _send(req_body: dict[str, object]) -> tuple[str, str, str]:
        def _attempt() -> tuple[str, str, str]:
            resp = http_client.post(url, headers=headers, json=req_body, timeout=timeout_s)
            resp.raise_for_status()
            payload = resp.json()
            return (
                extract_cloud_text(payload, is_reasoning_model=provider.is_reasoning_model),
                extract_cloud_raw_content(payload),
                extract_cloud_reasoning(payload),
            )

        return run_with_retry(
            _attempt,
            is_retryable=lambda exc: _is_retryable_httpx_error(exc, retry_policy),
            policy=retry_policy,
            on_retry=_on_retry,
        )

    (text, raw_content, reasoning), effective_decoding = call_with_decoding_fallback(
        _send,
        body,
        active_decoding,
        api="openai",
    )
    if decoding_state is not None:
        effective_decoding = decoding_state.update(effective_decoding)
    _set_call_evidence("decoding", effective_decoding)
    _set_call_evidence("raw_content", raw_content)
    _set_call_evidence("reasoning", reasoning)
    _set_call_evidence("last_attempt_raw_content", raw_content)
    _set_call_evidence("last_attempt_reasoning", reasoning)
    return text, time.time() - t0


def _annotate_cloud_span(
    annotate_span: Callable[..., None],
    *,
    safe_meal: str,
    provider: CloudProvider,
    max_tokens: int,
    is_thinking: bool,
    ok: bool,
    raw_text: str,
    elapsed: float,
) -> None:
    """Attach standard NutriBench input, output, metadata, and tags to an LLMObs span."""
    annotate_span(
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


def _retry_cloud_generate(
    *,
    call_fn: Callable[[str], tuple[str, float]],
    annotate_fn: Callable[..., None],
    provider: CloudProvider,
    model: str,
    first_parsed: dict | None,
    first_text: str,
    first_elapsed: float,
    first_raw_content: str = "",
    first_reasoning: str = "",
) -> tuple[dict | None, float, str]:
    """Retry a failed or incomplete parse once with STRICT_RETRY_PROMPT."""
    retry_reason = "missing_axes" if first_parsed is not None else "parse_fail"
    t_retry = time.time()
    try:
        text2, elapsed2 = call_fn(STRICT_RETRY_PROMPT)
    except Exception as e:
        elapsed2 = max(0.0, time.time() - t_retry)
        _record_retry_event(
            {
                "kind": "parse_retry",
                "attempt": 1,
                "reason": retry_reason,
                "first_raw_text": first_text,
                "first_raw_content": first_raw_content,
                "first_reasoning": first_reasoning,
                "first_elapsed_s": first_elapsed,
                "retry_error": str(e),
                "retry_elapsed_s": elapsed2,
            }
        )
        if first_parsed is not None:
            log.warning(
                "Cloud retry request failed (%s/%s): %s; preserving partial first-attempt JSON",
                provider.name,
                model,
                e,
            )
            _set_call_evidence("raw_text", first_text)
            _set_call_evidence("raw_content", first_raw_content)
            _set_call_evidence("reasoning", first_reasoning)
            annotate_fn(ok=False, raw_text=first_text, elapsed=first_elapsed)
            return first_parsed, first_elapsed, first_text
        log.warning("Cloud retry request failed (%s/%s): %s", provider.name, model, e)
        total_elapsed = first_elapsed + elapsed2
        _set_call_evidence("raw_text", f"retry_http_error: {e}")
        _set_call_evidence("raw_content", first_raw_content)
        _set_call_evidence("reasoning", first_reasoning)
        annotate_fn(ok=False, raw_text=f"retry_http_error: {e}", elapsed=total_elapsed)
        return None, total_elapsed, f"retry_http_error: {e} | first: {first_text[:80]}"

    total_elapsed = first_elapsed + elapsed2
    _record_retry_event(
        {
            "kind": "parse_retry",
            "attempt": 1,
            "reason": retry_reason,
            "first_raw_text": first_text,
            "first_raw_content": first_raw_content,
            "first_reasoning": first_reasoning,
            "first_elapsed_s": first_elapsed,
            "retry_raw_text": text2,
            "retry_elapsed_s": elapsed2,
        }
    )
    parsed2 = parse_json(text2)
    if parsed2 is not None:
        ok = _has_all_axes(parsed2)
        if not ok:
            log.debug("retry JSON missing required axes (raw=%r)", text2[:120])
        _set_call_evidence("raw_text", text2)
        annotate_fn(ok=ok, raw_text=text2, elapsed=total_elapsed)
        return parsed2, total_elapsed, text2
    if first_parsed is not None:
        _set_call_evidence("raw_text", first_text)
        _set_call_evidence("raw_content", first_raw_content)
        _set_call_evidence("reasoning", first_reasoning)
        annotate_fn(ok=False, raw_text=first_text, elapsed=total_elapsed)
        return first_parsed, total_elapsed, first_text
    log.debug("retry JSON parse also failed (raw=%r)", text2[:120])
    _set_call_evidence("raw_text", text2)
    fail_raw = f"parse_fail_after_retry: {text2[:80]}"
    annotate_fn(ok=False, raw_text=fail_raw, elapsed=total_elapsed)
    return None, total_elapsed, fail_raw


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
    decoding: DecodingConfig | None = None,
    decoding_state: _DecodingState | None = None,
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
    local_state = decoding_state or _DecodingState(
        decoding if decoding is not None else make_decoding_config()
    )

    def _call(system: str) -> tuple[str, float]:
        return _execute_cloud_call(
            http_client=http_client,
            provider=provider,
            model=model,
            api_key=api_key,
            system_prompt=system,
            safe_meal=safe_meal,
            enable_thinking=enable_thinking,
            retry_policy=retry_policy,
            decoding_state=local_state,
        )

    with llmobs_span(
        model_name=model,
        model_provider=provider.name,
        name="nutribench-extract",
    ) as annotate_span:

        def _annotate(*, ok: bool, raw_text: str, elapsed: float) -> None:
            _annotate_cloud_span(
                annotate_span,
                safe_meal=safe_meal,
                provider=provider,
                max_tokens=max_tokens,
                is_thinking=is_thinking,
                ok=ok,
                raw_text=raw_text,
                elapsed=elapsed,
            )

        t0 = time.time()
        try:
            text, elapsed = _call(SYSTEM_PROMPT)
        except Exception as e:
            elapsed = max(0.0, time.time() - t0)
            log.warning("Cloud request failed (%s/%s): %s", provider.name, model, e)
            _set_call_evidence("raw_text", f"http_error: {e}")
            _annotate(ok=False, raw_text=f"http_error: {e}", elapsed=elapsed)
            return None, elapsed, f"http_error: {e}"

        parsed = parse_json(text)
        if _has_all_axes(parsed):
            _set_call_evidence("raw_text", text)
            _annotate(ok=True, raw_text=text, elapsed=elapsed)
            return parsed, elapsed, text
        log.debug("first-attempt JSON parse failed or incomplete (raw=%r)", text[:120])

        if retry:
            from nutribench_runner import _CALL_EVIDENCE_LOCAL

            collector = getattr(_CALL_EVIDENCE_LOCAL, "active", None)
            first_raw_content = (
                str(collector.get("last_attempt_raw_content", "")) if isinstance(collector, dict) else ""
            )
            first_reasoning = (
                str(collector.get("last_attempt_reasoning", "")) if isinstance(collector, dict) else ""
            )
            return _retry_cloud_generate(
                call_fn=_call,
                annotate_fn=_annotate,
                provider=provider,
                model=model,
                first_parsed=parsed,
                first_text=text,
                first_elapsed=elapsed,
                first_raw_content=first_raw_content,
                first_reasoning=first_reasoning,
            )

        _set_call_evidence("raw_text", text)
        _annotate(ok=False, raw_text=text, elapsed=elapsed)
        return parsed, elapsed, text


def _iter_row_results(
    rows: list[dict],
    *,
    provider: CloudProvider,
    model: str,
    api_key: str,
    enable_thinking: bool,
    concurrency: int,
    client: httpx.Client,
    checkpoint: RunCheckpoint | None = None,
    decoding_state: _DecodingState | None = None,
) -> Iterator[tuple[dict | None, float, str]]:
    """Evaluate rows serially or via a bounded ThreadPoolExecutor in original row order."""

    def _eval_row(row: dict) -> tuple[dict | None, float, str]:
        return cloud_generate(
            provider=provider,
            model=model,
            api_key=api_key,
            meal_description=row["meal_description"],
            enable_thinking=enable_thinking,
            client=client,
            decoding_state=decoding_state,
        )

    if checkpoint is None:
        return map_bounded_ordered(_eval_row, rows, concurrency=concurrency)

    indexed = list(enumerate(rows))

    def _eval_or_resume(pair: tuple[int, dict]) -> tuple[dict | None, float, str]:
        idx, row = pair
        key = str(idx)
        cached = checkpoint.get(key)
        if isinstance(cached, dict) and "raw" in cached and "elapsed" in cached:
            raw = str(cached["raw"])
            return parse_json(raw), float(cached["elapsed"]), raw
        parsed, elapsed, raw = _eval_row(row)
        if not is_transport_error(raw):
            checkpoint.record(key, {"raw": raw, "elapsed": elapsed})
        return parsed, elapsed, raw

    return map_bounded_ordered(_eval_or_resume, indexed, concurrency=concurrency)


def _iter_row_results_with_evidence(
    rows: list[dict],
    *,
    provider: CloudProvider,
    model: str,
    api_key: str,
    enable_thinking: bool,
    concurrency: int,
    client: httpx.Client,
    checkpoint: RunCheckpoint | None = None,
    decoding_state: _DecodingState | None = None,
) -> Iterator[tuple[tuple[dict | None, float, str], dict[str, object]]]:
    """Evaluate cloud rows capturing per-row raw evidence, with optional checkpoint resume."""

    def _eval_row(row: dict) -> tuple[tuple[dict | None, float, str], dict[str, object]]:
        with _capture_call_evidence() as ev:
            result = cloud_generate(
                provider=provider,
                model=model,
                api_key=api_key,
                meal_description=row["meal_description"],
                enable_thinking=enable_thinking,
                client=client,
                decoding_state=decoding_state,
            )
        return result, ev

    if checkpoint is None:
        return map_bounded_ordered(_eval_row, rows, concurrency=concurrency)

    indexed = list(enumerate(rows))

    def _eval_or_resume(
        pair: tuple[int, dict],
    ) -> tuple[tuple[dict | None, float, str], dict[str, object]]:
        idx, row = pair
        key = str(idx)
        cached = checkpoint.get(key)
        if isinstance(cached, dict) and "raw" in cached and "elapsed" in cached:
            raw = str(cached["raw"])
            ev: dict[str, object] = {
                "raw_text": str(cached.get("raw_text", raw)),
                "raw_content": str(cached.get("raw_content", "")),
                "reasoning": str(cached.get("reasoning", "")),
                "retries": list(cached.get("retries", [])) if isinstance(cached.get("retries"), list) else [],
            }
            return (parse_json(raw), float(cached["elapsed"]), raw), ev
        (parsed, elapsed, raw), ev = _eval_row(row)
        if not is_transport_error(raw):
            checkpoint.record(
                key,
                {
                    "raw": raw,
                    "raw_text": ev.get("raw_text", raw),
                    "raw_content": ev.get("raw_content", ""),
                    "reasoning": ev.get("reasoning", ""),
                    "retries": ev.get("retries", []),
                    "elapsed": elapsed,
                },
            )
        return (parsed, elapsed, raw), ev

    return map_bounded_ordered(_eval_or_resume, indexed, concurrency=concurrency)


def _record_and_print_row(
    index: int,
    total: int,
    row: dict,
    result: tuple[dict | None, float, str],
    metrics: RunMetrics,
    *,
    evidence: Mapping[str, object] | None = None,
    evidence_rows: list[dict[str, object]] | None = None,
) -> None:
    """Record one row's metrics and print its formatted progress line on the main thread."""
    parsed, elapsed, raw = result
    stored_raw_text = str(evidence.get("raw_text", raw)) if evidence else raw
    raw_content = str(evidence.get("raw_content", "")) if evidence else ""
    reasoning = str(evidence.get("reasoning", "")) if evidence else ""
    retries_raw = evidence.get("retries", []) if evidence else []
    retries = list(retries_raw) if isinstance(retries_raw, list) else []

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
                    raw_text=stored_raw_text,
                    elapsed_s=elapsed,
                    reasoning=reasoning,
                    retries=retries,
                    transport_error=is_err,
                    raw_content=raw_content,
                )
            )
        print(f"  {index:3d}/{total} {label}  {elapsed:5.1f}s  {raw[:80]}")
        return
    row_grade = grade_row(row, parsed, tol=TOLERANCE)
    if evidence_rows is not None:
        evidence_rows.append(
            build_evidence_row(
                index=index,
                row=row,
                raw_text=stored_raw_text,
                elapsed_s=elapsed,
                reasoning=reasoning,
                retries=retries,
                row_grade=row_grade,
                raw_content=raw_content,
            )
        )
    metrics.record_row(row_grade, elapsed)
    line = [f"{axis[0]}={'ok' if row_grade.axes[axis].passed else 'X'}" for axis in AXES]
    pred_energy = format_axis_value(row_grade.axes["energy"].predicted, ".0f")
    print(
        f"  {index:3d}/{total} {' '.join(line)}  {elapsed:5.1f}s  | g={row['energy']:.0f} pred={pred_energy}"
    )


def _parse_args() -> argparse.Namespace:
    """Parse and validate CLI arguments for the cloud NutriBench runner."""
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default=None, choices=list(PROVIDERS))
    p.add_argument("--model", default=None, help="Override provider default model")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=30)
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write complete raw cloud responses, reasoning, retries, and grading evidence to JSON",
    )
    p.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="offline re-grade a saved JSON evidence artifact without model calls",
    )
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
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="JSONL checkpoint file for resuming interrupted runs",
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
    if not args.rescore and not args.provider:
        p.error("--provider is required unless --rescore is set")
    try:
        decoding_config_from_args(args)
    except ValueError as exc:
        p.error(str(exc))
    return args


def _format_think_label(provider: CloudProvider, *, enable_thinking: bool) -> str:
    """Return display label for the provider's reasoning mode."""
    if not provider.is_reasoning_model:
        return "n/a"
    return "thinking" if enable_thinking else "direct"


def _print_cloud_summary(
    provider_name: str,
    model: str,
    split: str,
    metrics: RunMetrics,
) -> None:
    """Print the formatted summary banner, pass rates, and latency stats."""
    print()
    print("=" * 60)
    print(f"  RESULTS  --  {provider_name}/{model} on {split}")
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


def main() -> int:
    args = _parse_args()
    if args.rescore is not None:
        return rescore_artifact(args.rescore, expected_runner="cloud")

    corpus_verification = _check_corpus_or_exit(args.allow_unfrozen)
    if corpus_verification is None:
        return 2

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

    decoding_state = _DecodingState(decoding_config_from_args(args))
    initial_decoding = decoding_state.get()
    rows = load_split(args.split, args.max_rows)
    think_label = _format_think_label(provider, enable_thinking=enable_thinking)
    print(
        f"\n=== NutriBench cloud eval  --  provider={provider.name} model={model} mode={think_label} split={args.split} rows={len(rows)} ===\n"
    )

    metrics = RunMetrics()
    evidence_rows: list[dict[str, object]] | None = [] if args.output else None
    limits = httpx.Limits(
        max_connections=max(100, args.concurrency),
        max_keepalive_connections=max(20, args.concurrency),
    )
    checkpoint_metadata = {
        "runner": "cloud",
        "provider": provider.name,
        "model": model,
        "split": args.split,
        "enable_thinking": enable_thinking,
        "temperature": initial_decoding.temperature,
        "seed": initial_decoding.seed,
        "rows": len(rows),
    }

    with contextlib.ExitStack() as stack:
        client = stack.enter_context(httpx.Client(limits=limits))
        ckpt = (
            stack.enter_context(RunCheckpoint(args.checkpoint, metadata=checkpoint_metadata))
            if args.checkpoint is not None
            else None
        )
        results_with_ev = _iter_row_results_with_evidence(
            rows,
            provider=provider,
            model=model,
            api_key=api_key,
            enable_thinking=enable_thinking,
            concurrency=args.concurrency,
            client=client,
            checkpoint=ckpt,
            decoding_state=decoding_state,
        )
        for i, (row, (result, ev)) in enumerate(zip(rows, results_with_ev, strict=True), start=1):
            _record_and_print_row(
                i,
                len(rows),
                row,
                result,
                metrics,
                evidence=ev,
                evidence_rows=evidence_rows,
            )

    _print_cloud_summary(provider.name, model, args.split, metrics)
    if args.output and evidence_rows is not None:
        provenance = _attach_corpus_freeze(
            build_provenance(
                suite="nutrition",
                model=model,
                decoding=decoding_state.get(),
                endpoint_url=f"{provider.base_url.rstrip('/')}/chat/completions",
                corpus_sha256=sha256_json(rows),
                prompt_sha256=sha256_json(
                    {"system_prompt": SYSTEM_PROMPT, "strict_retry_prompt": STRICT_RETRY_PROMPT}
                ),
                runner_params={
                    "runner": "cloud",
                    "provider": provider.name,
                    "split": args.split,
                    "max_rows": args.max_rows,
                    "concurrency": args.concurrency,
                    "enable_thinking": enable_thinking,
                    "max_tokens": select_cloud_max_tokens(provider, enable_thinking=enable_thinking),
                    "tolerance": TOLERANCE,
                    "allow_unfrozen": bool(args.allow_unfrozen),
                },
            ),
            corpus_verification,
        )
        write_evidence_artifact(
            args.output,
            runner_name="cloud",
            model=model,
            source=f"split={args.split}",
            run_config={
                "provider": provider.name,
                "split": args.split,
                "max_rows": args.max_rows,
                "enable_thinking": enable_thinking,
                "tolerance": TOLERANCE,
                "frozen": corpus_verification.frozen,
            },
            rows=evidence_rows,
            summary=build_run_summary(metrics),
            provenance=provenance,
        )
    return 1 if metrics.error_rows > 0 else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
