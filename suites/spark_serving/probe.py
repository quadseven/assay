"""Fire the contract probes at a served endpoint and report verdicts + speed.

The thin IO seam. Every decision about what a response MEANS lives in
`contracts.py` (pure, unit-tested); this module only performs requests and
hands bodies over. Keeping the split means the rules that decide a published
number are testable without a node, and this file can stay obvious.

Run against any OpenAI-compatible endpoint:

    python probe.py --url http://<node-a>:8000 --model <served-id>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from collections.abc import Callable, Sequence

import httpx
from contracts import (
    CONTRACT_VERSION,
    Verdict,
    holds_context,
    holds_json_object,
    holds_tool_calling,
    holds_vision,
    qualifies,
)

ALL_CONTRACTS: tuple[str, ...] = ("json_object", "tool_calling", "vision", "context")
_CONTEXT_SENTINEL = "SPARK-CTX-7F3A9C2E"
_DEFAULT_TRIALS = 3
_DEFAULT_CONTEXT_TOKENS = 8192

_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from disk",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def _resolve_contracts(contracts: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and normalize requested contracts in canonical execution order."""
    if contracts is None:
        return ALL_CONTRACTS
    if isinstance(contracts, str):
        raise ValueError("contracts must be a sequence of contract names, not a string")
    if not contracts:
        raise ValueError("contracts must be non-empty")
    unknown = [name for name in contracts if name not in ALL_CONTRACTS]
    if unknown:
        valid = ", ".join(ALL_CONTRACTS)
        raise ValueError(f"unknown contract(s): {', '.join(unknown)} (valid: {valid})")
    requested = set(contracts)
    return tuple(name for name in ALL_CONTRACTS if name in requested)


def _parse_contracts_arg(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated --contracts CLI argument."""
    if not raw.strip():
        raise ValueError("contracts must be non-empty")
    return _resolve_contracts([part.strip() for part in raw.split(",")])


def _post(
    url: str,
    body: dict,
    timeout: float = 180.0,
    *,
    client: httpx.Client | None = None,
) -> dict:
    # Enforce http(s) on caller-supplied --url so a stray argument cannot
    # reach non-HTTP transports.
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"refusing a non-http(s) URL: {url!r}")
    if client is not None:
        response = client.post(url, json=body, timeout=timeout)
        response.raise_for_status()
        return response.json()
    with httpx.Client() as temp_client:
        response = temp_client.post(url, json=body, timeout=timeout)
        response.raise_for_status()
        return response.json()


def _red_png_data_uri() -> str:
    """A solid red PNG, generated rather than committed.

    Generated so the vision probe cannot silently rot into testing a
    corrupted blob: an earlier hand-typed PNG here produced
    "Failed to load image", which reads exactly like a model that cannot
    see rather than a bad fixture.
    """
    from PIL import Image

    img = Image.new("RGB", (64, 64), (255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _build_context_prompt(context_tokens: int, sentinel: str = _CONTEXT_SENTINEL) -> str:
    """Build a deterministic long prompt (~context_tokens) with a mid-context sentinel."""
    # Each filler line is ~60 chars (~15 tokens at ~4 chars/token).
    line_tokens = 15
    filler_lines = max(2, context_tokens // line_tokens)
    mid = filler_lines // 2
    lines = [
        "Read the following log archive carefully and locate the sentinel token.",
        *(f"Record {i:05d}: routine archival filler text for context verification." for i in range(mid)),
        f"IMPORTANT SENTINEL TOKEN: {sentinel}",
        *(
            f"Record {i:05d}: routine archival filler text for context verification."
            for i in range(mid, filler_lines)
        ),
        "Reply with ONLY the exact sentinel token from the text above, with no extra text.",
    ]
    return "\n".join(lines)


def _run_contract_call(name: str, fn: Callable[[], Verdict]) -> Verdict:
    """Execute one contract call, recording non-transient 4xx refusals as held=False.

    Transient HTTP errors (408, 429, 5xx) and transport/host errors propagate so
    an unreachable or crashing endpoint is not misrecorded as a model refusal.
    """
    try:
        return fn()
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        if not (400 <= code < 500) or code in (408, 429):
            raise
        return Verdict(name, False, f"{type(e).__name__}: {str(e)[:70]}")


def _aggregate_trials(name: str, verdicts: list[Verdict]) -> Verdict:
    """Combine repeated trial verdicts into one strict contract Verdict."""
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v.held)
    if total == 0:
        return Verdict(name, False, "0/0 trials passed")
    if passed == total:
        return Verdict(name, True, f"{passed}/{total} trials passed ({verdicts[-1].detail})")
    failures = [f"trial {idx}: {v.detail}" for idx, v in enumerate(verdicts, start=1) if not v.held]
    summary = "; ".join(failures[:2])
    return Verdict(name, False, f"{passed}/{total} trials passed; {summary}")


def _call_json_object(chat: str, model: str, client: httpx.Client) -> Verdict:
    return holds_json_object(
        _post(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": 'Reply with JSON only: {"findings": []}'}],
                "max_tokens": 2000,
                "response_format": {"type": "json_object"},
            },
            client=client,
        )
    )


def _call_tool_calling(chat: str, model: str, client: httpx.Client) -> Verdict:
    return holds_tool_calling(
        _post(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": "Read the file /etc/hostname using the tool."}],
                "tools": [_TOOL],
                "max_tokens": 2000,
            },
            client=client,
        ),
        expected_name="read_file",
        required_args=("path",),
    )


def _call_vision(chat: str, model: str, red_png: str, client: httpx.Client) -> Verdict:
    return holds_vision(
        _post(
            chat,
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "What color is this image? Reply with one word.",
                            },
                            {"type": "image_url", "image_url": {"url": red_png}},
                        ],
                    }
                ],
                "max_tokens": 2000,
            },
            client=client,
        ),
        "red",
    )


def _call_context(chat: str, model: str, context_prompt: str, client: httpx.Client) -> Verdict:
    return holds_context(
        _post(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": context_prompt}],
                "max_tokens": 2000,
            },
            client=client,
        ),
        _CONTEXT_SENTINEL,
    )


def _run_contract_trials(
    name: str,
    call_fn: Callable[[], Verdict],
    trials: int,
    fail_fast: bool,
) -> tuple[list[Verdict], float]:
    verdicts: list[Verdict] = []
    elapsed_total = 0.0
    for _ in range(trials):
        t = time.monotonic()
        verdict = _run_contract_call(name, call_fn)
        elapsed_total += time.monotonic() - t
        verdicts.append(verdict)
        if fail_fast and not verdict.held:
            break
    return verdicts, elapsed_total


def _measure_decode(chat: str, model: str, client: httpx.Client) -> tuple[float | None, int]:
    """Measure throughput on a generation long enough for decode to dominate prefill."""
    t = time.monotonic()
    body = _post(
        chat,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Write a Python function that reverses a linked list. Explain each step.",
                }
            ],
            "max_tokens": 600,
        },
        client=client,
    )
    elapsed = time.monotonic() - t
    out_tokens = (body.get("usage") or {}).get("completion_tokens") or 0
    decode_tok_s = round(out_tokens / elapsed, 1) if elapsed and out_tokens else None
    return decode_tok_s, out_tokens


def _make_contract_callable(
    name: str,
    chat: str,
    model: str,
    context_tokens: int,
    client: httpx.Client,
) -> Callable[[], Verdict]:
    if name == "json_object":
        return lambda: _call_json_object(chat, model, client)
    if name == "tool_calling":
        return lambda: _call_tool_calling(chat, model, client)
    if name == "vision":
        # Built OUTSIDE _run_contract_call on purpose: a probe host without
        # Pillow must abort the probe, not record "vision: held=False" against
        # the model. The except only exists for the SERVER refusing the image.
        red_png = _red_png_data_uri()
        return lambda: _call_vision(chat, model, red_png, client)
    context_prompt = _build_context_prompt(context_tokens)
    return lambda: _call_context(chat, model, context_prompt, client)


def probe(
    base_url: str,
    model: str,
    *,
    trials: int = _DEFAULT_TRIALS,
    context_tokens: int = _DEFAULT_CONTEXT_TOKENS,
    fail_fast: bool = True,
    contracts: Sequence[str] | None = None,
) -> dict:
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if context_tokens < 1:
        raise ValueError(f"context_tokens must be >= 1, got {context_tokens}")
    selected = _resolve_contracts(contracts)

    chat = f"{base_url.rstrip('/')}/v1/chat/completions"
    results: list[Verdict] = []
    timings: dict[str, float | int | None] = {}
    any_failed = False

    with httpx.Client() as client:
        for name in selected:
            call_fn = _make_contract_callable(name, chat, model, context_tokens, client)
            verdicts, elapsed_total = _run_contract_trials(name, call_fn, trials, fail_fast)
            aggregated = _aggregate_trials(name, verdicts)
            results.append(aggregated)
            timings[f"{name}_s"] = round(elapsed_total / len(verdicts), 2)
            if not aggregated.held:
                any_failed = True
                if fail_fast:
                    break

        if fail_fast and any_failed:
            timings["decode_tok_s"] = None
            timings["decode_tokens"] = 0
        else:
            decode_tok_s, decode_tokens = _measure_decode(chat, model, client)
            timings["decode_tok_s"] = decode_tok_s
            timings["decode_tokens"] = decode_tokens

    full_suite_ran = len(selected) == len(ALL_CONTRACTS) and len(results) == len(ALL_CONTRACTS)
    return {
        "contract_version": CONTRACT_VERSION,
        "model": model,
        "url": base_url,
        "trials": trials,
        "context_tokens": context_tokens,
        "qualifies": full_suite_ran and qualifies(results),
        "contracts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in results],
        "timings": timings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trials", type=int, default=_DEFAULT_TRIALS)
    ap.add_argument("--context-tokens", type=int, default=_DEFAULT_CONTEXT_TOKENS)
    ap.add_argument(
        "--fail-fast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop remaining trials/contracts and skip decode after any failure (default: true).",
    )
    ap.add_argument(
        "--contracts",
        default=None,
        help=f"Comma-separated subset of contracts to run ({', '.join(ALL_CONTRACTS)}).",
    )
    args = ap.parse_args(argv)
    if args.trials < 1:
        ap.error("--trials must be >= 1")
    if args.context_tokens < 1:
        ap.error("--context-tokens must be >= 1")
    selected_contracts: tuple[str, ...] | None = None
    if args.contracts is not None:
        try:
            selected_contracts = _parse_contracts_arg(args.contracts)
        except ValueError as e:
            ap.error(str(e))
    print(
        json.dumps(
            probe(
                args.url,
                args.model,
                trials=args.trials,
                context_tokens=args.context_tokens,
                fail_fast=args.fail_fast,
                contracts=selected_contracts,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
