"""Promptfoo Python custom provider for NutriBench eval.

Promptfoo invokes `call_api(prompt, options, context)` once per (provider,
test-case) cell. We dispatch to either:
  - the local Ollama host  (provider config: kind=ollama, base_url, model)
  - Poolside / OpenRouter / Anthropic (provider config: kind=cloud,
    provider name, model, optional thinking toggle)

Returns the model's raw text  --  promptfoo's assertion stage parses it.
DD LLM Obs spans emitted via the shared `llmobs_span()` helper in
`nutribench_runner_cloud.py`.

Promptfoo provider config example (in promptfooconfig_nutribench_5cell.yaml):

    providers:
      - id: 'python:nutribench_provider.py'
        label: 'nemotron-3-nano:30b-a3b-q4_K_M (local)'
        config:
          kind: ollama
          model: nemotron-3-nano:30b-a3b-q4_K_M
          base_url: http://localhost:11434
      - id: 'python:nutribench_provider.py'
        label: 'poolside xs.2 thinking'
        config:
          kind: cloud
          provider: poolside
          model: poolside/laguna-xs.2
          thinking: true
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import httpx

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from nutribench_core import (  # noqa: E402 -- must follow the sys.path insert above
    AXES,
    PROVIDERS,
    build_cloud_request,
    extract_cloud_text,
    parse_json,
)
from nutribench_runner import (  # noqa: E402 -- must follow the sys.path insert above
    NB_RESPONSE_SCHEMA,
    _post_json,
    _validate_http_url,
)
from nutribench_runner import (  # noqa: E402 -- must follow the sys.path insert above
    SYSTEM_PROMPT as OLLAMA_SYSTEM_PROMPT,
)
from nutribench_runner_cloud import (  # noqa: E402 -- must follow the sys.path insert above
    SYSTEM_PROMPT as CLOUD_SYSTEM_PROMPT,
)
from nutribench_runner_cloud import (  # noqa: E402 -- must follow the sys.path insert above
    get_http_client,
    llmobs_span,
)


def _ollama_call(*, base_url: str, model: str, meal: str, think: bool | None = None) -> tuple[str, float]:
    """Hit the local Ollama host with NB_RESPONSE_SCHEMA + JSON-mode."""
    body: dict[str, object] = {
        "model": model,
        # no-dd-sa:python-security/prompt-injection -- offline benchmark; meal from frozen NutriBench parquet via promptfoo test rows
        "prompt": f"{OLLAMA_SYSTEM_PROMPT}\n\nMeal description:\n{meal}\n\nReturn the JSON now.",
        "stream": False,
        "format": NB_RESPONSE_SCHEMA,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 200},
    }
    if think is not None:
        body["think"] = think
    url = f"{base_url.rstrip('/')}/api/generate"
    _validate_http_url(url)
    t0 = time.time()
    data = _post_json(url, body, timeout=180)
    return (data.get("response") if isinstance(data, dict) else None) or "", time.time() - t0


def _cloud_call(
    *,
    provider_name: str,
    model: str,
    meal: str,
    thinking: bool,
    client: httpx.Client | None = None,
) -> tuple[str, float]:
    """Hit OpenAI-compat cloud provider via raw httpx."""
    http_client = client if client is not None else get_http_client()

    p = PROVIDERS[provider_name]
    api_key = os.getenv(p.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing env {p.api_key_env}")

    url, headers, body, timeout_s = build_cloud_request(
        provider=p,
        model=model,
        api_key=api_key,
        system_prompt=CLOUD_SYSTEM_PROMPT,
        meal_description=meal,
        enable_thinking=thinking,
    )

    t0 = time.time()
    resp = http_client.post(url, headers=headers, json=body, timeout=timeout_s)
    elapsed = time.time() - t0
    resp.raise_for_status()
    data = resp.json()
    return extract_cloud_text(data, is_reasoning_model=p.is_reasoning_model), elapsed


# Persistent across worker lifetime  --  log DD-LLMObs init once per worker.
_DD_INIT_LOGGED = False


def _dispatch_provider_call(kind: str, cfg: dict, meal: str) -> tuple[str, float]:
    """Dispatch a single Promptfoo call to either Ollama or a cloud provider."""
    if kind == "ollama":
        think_raw = cfg.get("think")
        think = bool(think_raw) if think_raw is not None else None
        return _ollama_call(
            base_url=cfg.get("base_url") or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=cfg["model"],
            meal=meal,
            think=think,
        )
    return _cloud_call(
        provider_name=cfg["provider"],
        model=cfg["model"],
        meal=meal,
        thinking=bool(cfg.get("thinking", False)),
    )


def call_api(prompt: str, options: dict, context: dict) -> dict:
    """Promptfoo entrypoint. `prompt` ignored (we build our own).
    `options.config` carries the provider-config dict from YAML.
    `context.vars.meal_description` is the test-case meal text.
    """
    global _DD_INIT_LOGGED
    cfg = (options or {}).get("config") or {}
    vars_ = (context or {}).get("vars") or {}
    meal = vars_.get("meal_description") or vars_.get("meal") or ""

    if not meal:
        return {"error": "missing meal_description in test vars"}

    kind = cfg.get("kind")
    if kind not in ("ollama", "cloud"):
        return {"error": f"unknown kind: {kind}"}

    if not _DD_INIT_LOGGED:
        # one-shot diagnostic so we can confirm DD env vars made it
        # through promptfoo's worker spawn
        print(
            f"[DD-OBS] DD_LLMOBS_ENABLED={os.getenv('DD_LLMOBS_ENABLED')!r} "
            f"DD_LLMOBS_ML_APP={os.getenv('DD_LLMOBS_ML_APP')!r} "
            f"DD_API_KEY_set={bool(os.getenv('DD_API_KEY'))}",
            file=sys.stderr,
        )
        _DD_INIT_LOGGED = True

    model_provider = "ollama" if kind == "ollama" else str(cfg.get("provider") or "")
    model_name = str(cfg.get("model") or "")
    system_prompt = OLLAMA_SYSTEM_PROMPT if kind == "ollama" else CLOUD_SYSTEM_PROMPT
    prompt_input = [
        {"role": "system", "content": system_prompt[:200] + "..."},
        {"role": "user", "content": meal},
    ]
    base_metadata: dict[str, object] = {"kind": kind}
    if kind == "cloud":
        base_metadata["thinking_enabled"] = bool(cfg.get("thinking", False))
    elif cfg.get("think") is not None:
        base_metadata["think"] = bool(cfg.get("think"))

    with llmobs_span(
        model_name=model_name,
        model_provider=model_provider,
        name="nutribench-extract",
    ) as annotate:
        t0 = time.time()
        try:
            text, elapsed = _dispatch_provider_call(kind, cfg, meal)
        except Exception as e:
            elapsed = max(0.0, time.time() - t0)
            err_str = str(e)
            annotate(
                input_data=prompt_input,
                output_data=[{"role": "assistant", "content": f"error: {err_str}"[:500]}],
                metadata={**base_metadata, "elapsed_s": elapsed, "error": err_str},
                tags={
                    "eval": "nutribench",
                    "source": "promptfoo",
                    "kind": kind,
                    "parse_ok": "false",
                    "error": "true",
                    "elapsed_s_bucket": f"{int(elapsed)}-{int(elapsed) + 1}",
                },
            )
            return {"error": err_str}

        parsed = parse_json(text)
        parse_ok = parsed is not None and all(k in parsed for k in AXES)
        annotate(
            input_data=prompt_input,
            output_data=[{"role": "assistant", "content": text[:500]}],
            metadata={**base_metadata, "elapsed_s": elapsed},
            tags={
                "eval": "nutribench",
                "source": "promptfoo",
                "kind": kind,
                "parse_ok": "true" if parse_ok else "false",
                "elapsed_s_bucket": f"{int(elapsed)}-{int(elapsed) + 1}",
            },
        )

    return {
        "output": text,
        "tokenUsage": {},
        "metadata": {"elapsed_s": elapsed},
    }
