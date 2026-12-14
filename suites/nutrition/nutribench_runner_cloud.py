"""NutriBench cloud-LLM runner  --  OpenAI-compatible providers.

Generic runner for any OpenAI-compat backend (Poolside, OpenRouter,
Anthropic, Together, Groq, etc.). Reads provider config (base URL +
default model + SSM key path) from a small registry below.

Differs from `nutribench_runner.py` (Ollama):
  - Uses `openai` SDK over HTTPS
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
from pathlib import Path

import httpx

# Sibling modules in this suite are imported by bare name, so the
# suite directory has to be importable when run as a script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    PROVIDERS,
    CloudProvider,
    RunMetrics,
    build_cloud_request,
    extract_cloud_text,
    format_axis_summary_lines,
    format_axis_value,
    grade_row,
    parse_json,
    select_cloud_max_tokens,
)
from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    CLOUD_STRICT_RETRY_PROMPT as STRICT_RETRY_PROMPT,
)
from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    CLOUD_SYSTEM_PROMPT as SYSTEM_PROMPT,
)
from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    strip_fences as _strip_fences,  # noqa: F401 -- backward-compatible re-export
)
from nutribench_runner import (  # noqa: E402 -- must follow the sys.path insert above
    SPLIT_PATHS,
    TOLERANCE,
    load_split,
    within_tolerance,  # noqa: F401 -- backward-compatible re-export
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
_LLMOBS_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_llmobs_enabled() -> bool:
    """Return True only when DD_LLMOBS_ENABLED is set to an explicit truthy value."""
    return os.getenv("DD_LLMOBS_ENABLED", "").strip().lower() in _LLMOBS_TRUTHY_VALUES


def _maybe_init_llmobs() -> None:
    """Lazily initialize ddtrace.llmobs if env opts in. Idempotent."""
    global _LLMOBS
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


def cloud_generate(
    *,
    provider: CloudProvider,
    model: str,
    api_key: str,
    meal_description: str,
    enable_thinking: bool = True,
    retry: bool = True,
    client: httpx.Client | None = None,
) -> tuple[dict | None, float, str]:
    """Single chat-completion request to an OpenAI-compat provider.

    Returns (parsed_dict_or_None, wall_clock_s, raw_text).
    Retries once on parse-fail with a stricter prompt.

    Uses raw httpx (not openai SDK)  --  the upstream virtualenv had a corrupted openai
    install; raw HTTP keeps eval harness independent of SDK churn.
    """
    http_client = client if client is not None else get_http_client()

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if provider.extra_headers:
        headers.update(provider.extra_headers)

    is_thinking = provider.is_reasoning_model and enable_thinking
    max_tokens = select_cloud_max_tokens(provider, enable_thinking=enable_thinking)

    def _call(system: str) -> tuple[str, float]:
        body, timeout_s = build_cloud_request(
            provider=provider,
            model=model,
            meal_description=meal_description,
            system_prompt=system,
            enable_thinking=enable_thinking,
        )
        t0 = time.time()
        resp = http_client.post(
            f"{provider.base_url}/chat/completions",
            headers=headers,
            json=body,
            timeout=timeout_s,
        )
        elapsed = time.time() - t0
        resp.raise_for_status()
        data = resp.json()
        text = extract_cloud_text(data, is_reasoning_model=provider.is_reasoning_model)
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
                    {"role": "user", "content": meal_description},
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
        try:
            text, elapsed = _call(SYSTEM_PROMPT)
        except Exception as e:
            _annotate(span, ok=False, parsed=None, raw_text=f"http_error: {e}", elapsed=0.0)
            return None, 0.0, f"http_error: {e}"

        parsed = parse_json(text)
        if parsed is not None and all(k in parsed for k in AXES):
            _annotate(span, ok=True, parsed=parsed, raw_text=text, elapsed=elapsed)
            return parsed, elapsed, text
        log.debug("first-attempt JSON parse failed; will retry")

        # Retry once with stricter prompt
        if retry:
            try:
                text2, elapsed2 = _call(STRICT_RETRY_PROMPT)
            except Exception as e:
                _annotate(span, ok=False, parsed=None, raw_text=f"retry_http_error: {e}", elapsed=elapsed)
                return None, elapsed, f"retry_http_error: {e} | first: {text[:80]}"
            parsed = parse_json(text2)
            if parsed is not None and all(k in parsed for k in AXES):
                _annotate(span, ok=True, parsed=parsed, raw_text=text2, elapsed=elapsed + elapsed2)
                return parsed, elapsed + elapsed2, text2
            log.debug("retry JSON parse also failed")
            _annotate(
                span,
                ok=False,
                parsed=None,
                raw_text=f"parse_fail_after_retry: {text2[:80]}",
                elapsed=elapsed + elapsed2,
            )
            return None, elapsed + elapsed2, f"parse_fail_after_retry: {text2[:80]}"

        _annotate(span, ok=False, parsed=None, raw_text=text, elapsed=elapsed)
        return None, elapsed, text
    finally:
        _exit_ctx()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", required=True, choices=list(PROVIDERS))
    p.add_argument("--model", default=None, help="Override provider default model")
    p.add_argument("--split", default="v2", choices=list(SPLIT_PATHS))
    p.add_argument("--max-rows", type=int, default=30)
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable hidden-CoT for reasoning models (Poolside `enable_thinking=False`)",
    )
    args = p.parse_args()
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

    with httpx.Client() as client:
        for i, row in enumerate(rows):
            parsed, elapsed, raw = cloud_generate(
                provider=provider,
                model=model,
                api_key=api_key,
                meal_description=row["meal_description"],
                enable_thinking=enable_thinking,
                client=client,
            )
            grade = grade_row(row, parsed)
            metrics.record(grade, elapsed)
            if not grade.parsed:
                print(f"  {i + 1:3d}/{len(rows)} PARSE-FAIL  {elapsed:5.1f}s  {raw[:80]}")
                continue
            line = [f"{axis[0]}={'ok' if grade.axes[axis].passed else 'X'}" for axis in AXES]
            pred_energy = format_axis_value(grade.axes["energy"].predicted, ".0f")
            print(
                f"  {i + 1:3d}/{len(rows)} {' '.join(line)}  {elapsed:5.1f}s  | g={row['energy']:.0f} pred={pred_energy}"
            )

    print()
    print("=" * 60)
    print(f"  RESULTS  --  {provider.name}/{model} on {args.split}")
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
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
