"""Promptfoo Python custom provider for NutriBench eval.

Promptfoo invokes `call_api(prompt, options, context)` once per (provider,
test-case) cell. We dispatch to either:
  - the local Ollama host  (provider config: kind=ollama, base_url, model)
  - Poolside / OpenRouter / Anthropic (provider config: kind=cloud,
    provider name, model, optional thinking toggle)

Returns the model's raw text  --  promptfoo's assertion stage parses it.
DD LLM Obs spans emitted via the same `_maybe_init_llmobs()` shared with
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
    build_cloud_request,
    build_ollama_request,
    extract_cloud_text,
)
from nutribench_runner import (  # noqa: E402 -- must follow the sys.path insert above
    NB_RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
    _post_json,
    _validate_http_url,
)
from nutribench_runner_cloud import (  # noqa: E402 -- must follow the sys.path insert above
    PROVIDERS,
    _maybe_init_llmobs,
    _strip_fences,
    get_http_client,
)
from nutribench_runner_cloud import (  # noqa: E402 -- must follow the sys.path insert above
    SYSTEM_PROMPT as CLOUD_SYSTEM_PROMPT,
)


def _ollama_call(*, base_url: str, model: str, meal: str, think: bool | None = None) -> tuple[str, float]:
    """Hit the local Ollama host with NB_RESPONSE_SCHEMA + JSON-mode."""
    body = build_ollama_request(
        model=model,
        meal_description=meal,
        system_prompt=SYSTEM_PROMPT,
        response_schema=NB_RESPONSE_SCHEMA,
        num_ctx=2048,
        num_predict=200,
        think=think,
    )
    url = f"{base_url.rstrip('/')}/api/generate"
    _validate_http_url(url)
    t0 = time.time()
    data = _post_json(url, body, timeout=180)
    return data.get("response") or "", time.time() - t0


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

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if p.extra_headers:
        headers.update(p.extra_headers)

    body, timeout_s = build_cloud_request(
        provider=p,
        model=model,
        meal_description=meal,
        system_prompt=CLOUD_SYSTEM_PROMPT,
        enable_thinking=thinking,
    )

    t0 = time.time()
    resp = http_client.post(f"{p.base_url}/chat/completions", headers=headers, json=body, timeout=timeout_s)
    elapsed = time.time() - t0
    resp.raise_for_status()
    data = resp.json()
    text = extract_cloud_text(data, is_reasoning_model=p.is_reasoning_model)
    return _strip_fences(text), elapsed


# Persistent across worker lifetime  --  log DD-LLMObs init once per worker.
_DD_INIT_LOGGED = False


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

    _maybe_init_llmobs()

    try:
        if cfg.get("kind") == "ollama":
            think_opt = cfg.get("think")
            text, elapsed = _ollama_call(
                base_url=cfg.get("base_url") or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                model=cfg["model"],
                meal=meal,
                think=bool(think_opt) if think_opt is not None else None,
            )
        elif cfg.get("kind") == "cloud":
            text, elapsed = _cloud_call(
                provider_name=cfg["provider"],
                model=cfg["model"],
                meal=meal,
                thinking=bool(cfg.get("thinking", False)),
            )
        else:
            return {"error": f"unknown kind: {cfg.get('kind')}"}
    except Exception as e:
        return {"error": str(e)}

    return {
        "output": text,
        "tokenUsage": {},
        "metadata": {"elapsed_s": elapsed},
    }
