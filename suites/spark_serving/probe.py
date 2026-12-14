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
import urllib.error
import urllib.request
from collections.abc import Callable

from contracts import (
    CONTRACT_VERSION,
    Verdict,
    holds_context,
    holds_json_object,
    holds_tool_calling,
    holds_vision,
    qualifies,
)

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


def _post(url: str, body: dict, timeout: float = 180.0) -> dict:
    # ruff S310: urlopen accepts file:// and custom schemes. The endpoint is
    # caller-supplied (--url), so enforce the scheme rather than asserting it
    # in a comment -- a stray argument must not be able to read local files.
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"refusing a non-http(s) URL: {url!r}")
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 -- scheme checked above
        return json.loads(r.read().decode())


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
    except urllib.error.HTTPError as e:
        if not (400 <= e.code < 500) or e.code in (408, 429):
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


def probe(
    base_url: str,
    model: str,
    *,
    trials: int = _DEFAULT_TRIALS,
    context_tokens: int = _DEFAULT_CONTEXT_TOKENS,
) -> dict:
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if context_tokens < 1:
        raise ValueError(f"context_tokens must be >= 1, got {context_tokens}")

    chat = f"{base_url.rstrip('/')}/v1/chat/completions"
    context_prompt = _build_context_prompt(context_tokens)
    red_png: str | None = None

    trial_verdicts: dict[str, list[Verdict]] = {
        "json_object": [],
        "tool_calling": [],
        "vision": [],
        "context": [],
    }
    elapsed_totals: dict[str, float] = {name: 0.0 for name in trial_verdicts}

    for _ in range(trials):
        t = time.monotonic()
        trial_verdicts["json_object"].append(
            _run_contract_call(
                "json_object",
                lambda: holds_json_object(
                    _post(
                        chat,
                        {
                            "model": model,
                            "messages": [
                                {"role": "user", "content": 'Reply with JSON only: {"findings": []}'}
                            ],
                            "max_tokens": 2000,
                            "response_format": {"type": "json_object"},
                        },
                    )
                ),
            )
        )
        elapsed_totals["json_object"] += time.monotonic() - t

        t = time.monotonic()
        trial_verdicts["tool_calling"].append(
            _run_contract_call(
                "tool_calling",
                lambda: holds_tool_calling(
                    _post(
                        chat,
                        {
                            "model": model,
                            "messages": [
                                {"role": "user", "content": "Read the file /etc/hostname using the tool."}
                            ],
                            "tools": [_TOOL],
                            "max_tokens": 2000,
                        },
                    ),
                    expected_name="read_file",
                    required_args=("path",),
                ),
            )
        )
        elapsed_totals["tool_calling"] += time.monotonic() - t

        # Built OUTSIDE _run_contract_call on purpose: a probe host without
        # Pillow must abort the probe, not record "vision: held=False" against
        # the model. The except only exists for the SERVER refusing the image.
        if red_png is None:
            red_png = _red_png_data_uri()
        t = time.monotonic()
        trial_verdicts["vision"].append(
            _run_contract_call(
                "vision",
                lambda png=red_png: holds_vision(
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
                                        {"type": "image_url", "image_url": {"url": png}},
                                    ],
                                }
                            ],
                            "max_tokens": 2000,
                        },
                    ),
                    "red",
                ),
            )
        )
        elapsed_totals["vision"] += time.monotonic() - t

        t = time.monotonic()
        trial_verdicts["context"].append(
            _run_contract_call(
                "context",
                lambda: holds_context(
                    _post(
                        chat,
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": context_prompt}],
                            "max_tokens": 2000,
                        },
                    ),
                    _CONTEXT_SENTINEL,
                ),
            )
        )
        elapsed_totals["context"] += time.monotonic() - t

    results = [_aggregate_trials(name, verdicts) for name, verdicts in trial_verdicts.items()]
    timings: dict[str, float | int | None] = {
        f"{name}_s": round(total / trials, 2) for name, total in elapsed_totals.items()
    }

    # Throughput on a generation long enough for decode to dominate prefill.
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
    )
    elapsed = time.monotonic() - t
    out_tokens = (body.get("usage") or {}).get("completion_tokens") or 0
    timings["decode_tok_s"] = round(out_tokens / elapsed, 1) if elapsed and out_tokens else None
    timings["decode_tokens"] = out_tokens

    return {
        "contract_version": CONTRACT_VERSION,
        "model": model,
        "url": base_url,
        "trials": trials,
        "context_tokens": context_tokens,
        "qualifies": qualifies(results),
        "contracts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in results],
        "timings": timings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trials", type=int, default=_DEFAULT_TRIALS)
    ap.add_argument("--context-tokens", type=int, default=_DEFAULT_CONTEXT_TOKENS)
    args = ap.parse_args(argv)
    if args.trials < 1:
        ap.error("--trials must be >= 1")
    if args.context_tokens < 1:
        ap.error("--context-tokens must be >= 1")
    print(
        json.dumps(
            probe(args.url, args.model, trials=args.trials, context_tokens=args.context_tokens),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
