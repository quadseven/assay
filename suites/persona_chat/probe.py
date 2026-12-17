"""Fire the persona prompts at a served endpoint and report verdicts + speed.

The thin IO seam, mirroring spark_serving/probe.py. Every decision about what
a response MEANS lives in `persona_contracts.py` (pure, unit-tested); this module only
performs requests and hands bodies over.

    python probe.py --url http://<node>:<port> --model <served-id>

Latency is reported per prompt and is a FIRST-CLASS result, not a footnote:
the real consumer runs this at a concurrency ceiling with typing simulation in
front of it, so a reply that arrives late is a reply the player has already
walked away from. A model can hold all four contracts and still be unusable
here on time alone.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import persona_contracts as contracts
import persona_prompts as prompts

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import exec_pool  # noqa: E402
from checkpoint import RunCheckpoint  # noqa: E402
from http_client import validate_http_url  # noqa: E402

_DEFAULT_WORKERS = 1


class ProbeResponseError(RuntimeError):
    """The endpoint returned an HTTP 200 response that is not a valid completion."""


def _resolve_prompts(selected: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and normalize requested prompts in canonical execution order."""
    canonical = tuple(prompts.PROMPTS)
    if selected is None:
        return canonical
    if isinstance(selected, str):
        raise ValueError("prompts must be a sequence of prompt names, not a string")
    if not selected:
        raise ValueError("prompts must be non-empty")
    unknown = [name for name in selected if name not in prompts.PROMPTS]
    if unknown:
        valid = ", ".join(canonical)
        raise ValueError(f"unknown prompt(s): {', '.join(unknown)} (valid: {valid})")
    requested = set(selected)
    return tuple(name for name in canonical if name in requested)


def _parse_prompts_arg(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated --prompts CLI argument."""
    if not raw.strip():
        raise ValueError("prompts must be non-empty")
    return _resolve_prompts([part.strip() for part in raw.split(",")])


def _http_endpoint(url: str) -> str:
    """The endpoint, if it is a valid http(s) URL. The URL comes from the
    operator's command line; refusing file: and custom schemes keeps requests
    from reading local files or speaking something other than HTTP."""
    validate_http_url(url)
    return url.rstrip("/")


def ask(
    url: str,
    model: str,
    prompt: str,
    *,
    timeout: float = 180.0,
    max_tokens: int = 400,
    client: httpx.Client | None = None,
) -> tuple[str, float, dict]:
    """One OpenAI-compatible chat completion.

    Returns (reply, seconds, diagnosis). `diagnosis` exists because an empty
    `content` has two very different causes and scoring them the same would
    publish a lie:

      - the model genuinely said nothing, or
      - the model is still THINKING. A reasoning model streams deliberation
        into `reasoning` and leaves `content` empty until it finishes; hit the
        token cap first and you get an empty string and a full bill.
        Measured here: one candidate returned `content=""`,
        `finish_reason="length"` and 400/400 completion tokens, all of them
        reasoning.

    The second is not a quality result, it is a budget artifact -- but it IS a
    real property for this role, because a chat module sends a bounded request
    and would receive exactly that silence.
    """
    endpoint = f"{_http_endpoint(url)}/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
    }
    start = time.monotonic()
    if client is not None:
        resp = client.post(endpoint, json=body, timeout=timeout)
        resp.raise_for_status()
        raw = resp.content
    else:
        with httpx.Client() as tmp_client:
            resp = tmp_client.post(endpoint, json=body, timeout=timeout)
            resp.raise_for_status()
            raw = resp.content
    elapsed = time.monotonic() - start
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProbeResponseError(f"endpoint returned non-JSON response: {exc}") from exc
    if not isinstance(payload, dict):
        raise ProbeResponseError(f"endpoint returned non-object JSON payload: {type(payload).__name__}")
    error = payload.get("error")
    if error:
        if isinstance(error, dict):
            detail = error.get("message") or json.dumps(error, sort_keys=True)
        else:
            detail = str(error)
        raise ProbeResponseError(f"endpoint returned error payload: {detail}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProbeResponseError(
            f"endpoint response missing non-empty choices list (got {type(choices).__name__})"
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ProbeResponseError(
            f"endpoint response choices[0] must be a JSON object, got {type(choice).__name__}"
        )
    msg = choice.get("message")
    if not isinstance(msg, dict):
        raise ProbeResponseError(
            f"endpoint response choices[0].message must be a JSON object, got {type(msg).__name__}"
        )
    raw_content = msg.get("content")
    if raw_content is not None and not isinstance(raw_content, str):
        raise ProbeResponseError(
            "endpoint response choices[0].message.content must be a string or null, "
            f"got {type(raw_content).__name__}"
        )
    content = raw_content or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    raw_usage = payload.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    diagnosis = {
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_chars": len(reasoning),
        "thinking_overrun": bool(
            not content.strip() and reasoning and choice.get("finish_reason") == "length"
        ),
    }
    return content, elapsed, diagnosis


def _build_summary(
    prompt_results: Sequence[dict],
    selected_prompts: Sequence[str],
    *,
    total_prompts: int | None = None,
) -> dict:
    """Assemble the run summary from prompt outcomes and requested scope."""
    total = len(prompts.PROMPTS) if total_prompts is None else total_prompts
    errors = sum(1 for p in prompt_results if "error" in p)
    evaluated = len(prompt_results) - errors
    qualified = sum(1 for p in prompt_results if "error" not in p and p.get("qualifies") is True)
    timed = [p["seconds"] for p in prompt_results if "seconds" in p]
    aborted_early = len(prompt_results) < len(selected_prompts)
    full_suite_ran = len(selected_prompts) == total and evaluated == total and errors == 0
    qualifies = full_suite_ran and qualified == total
    return {
        "qualify": f"{qualified}/{evaluated}",
        "qualifies": qualifies,
        "full_suite_ran": full_suite_ran,
        "aborted_early": aborted_early,
        "total_prompts": total,
        "selected_prompts": len(selected_prompts),
        "evaluated": evaluated,
        "errors": errors,
        "mean_s": round(sum(timed) / len(timed), 2) if timed else None,
        "max_s": max(timed) if timed else None,
    }


def _run_prompt(
    name: str,
    *,
    url: str,
    model: str,
    timeout: float,
    max_tokens: int,
    max_chars: int,
    client: httpx.Client,
) -> dict:
    """Send one persona prompt and grade the reply or record a probe/transport error."""
    try:
        reply, elapsed, diagnosis = ask(
            url,
            model,
            prompts.build(name),
            timeout=timeout,
            max_tokens=max_tokens,
            client=client,
        )
    except (ProbeResponseError, httpx.HTTPError, TimeoutError, OSError) as e:
        return {"name": name, "qualifies": None, "error": f"{type(e).__name__}: {e}"}
    verdicts = contracts.grade(reply, max_chars=max_chars)
    ok = contracts.qualifies(verdicts)
    return {
        "name": name,
        "qualifies": ok,
        "seconds": round(elapsed, 2),
        "diagnosis": diagnosis,
        "reply": reply.strip()[:400],
        "verdicts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in verdicts],
    }


def _run_prompts(
    selected_prompts: Sequence[str],
    *,
    url: str,
    model: str,
    timeout: float,
    max_tokens: int,
    max_chars: int,
    workers: int,
    fail_fast: bool,
    checkpoint_path: Path | None = None,
) -> list[dict]:
    """Execute selected persona prompts with bounded workers and optional checkpoint resume."""
    should_stop = (lambda entry: "error" in entry or not entry["qualifies"]) if fail_fast else None
    checkpoint_metadata = {
        "suite": "persona_chat",
        "model": model,
        "url": url,
        "max_chars": max_chars,
        "max_tokens": max_tokens,
        "prompts": list(selected_prompts),
    }
    with contextlib.ExitStack() as stack:
        client = stack.enter_context(httpx.Client())
        ckpt = (
            stack.enter_context(RunCheckpoint(checkpoint_path, metadata=checkpoint_metadata))
            if checkpoint_path is not None
            else None
        )

        def _eval_prompt(name: str) -> dict:
            if ckpt is not None:
                cached = ckpt.get(name)
                if (
                    isinstance(cached, dict)
                    and cached.get("name") == name
                    and "error" not in cached
                    and "qualifies" in cached
                ):
                    return dict(cached)
            entry = _run_prompt(
                name,
                url=url,
                model=model,
                timeout=timeout,
                max_tokens=max_tokens,
                max_chars=max_chars,
                client=client,
            )
            if ckpt is not None and "error" not in entry:
                ckpt.record(name, entry)
            return entry

        return exec_pool.map_bounded(
            selected_prompts,
            _eval_prompt,
            max_workers=workers,
            fail_fast=fail_fast,
            should_stop=should_stop,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-chars", type=int, default=320)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=1200,
        help="generous by default: a reasoning model must be allowed to finish "
        "thinking, or an empty content field is measured as a bad answer when "
        "it is really an unfinished one",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-prompt request timeout in seconds (default: 180.0).",
    )
    ap.add_argument(
        "--fail-fast",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stop remaining prompts after the first contract failure or probe/transport error.",
    )
    ap.add_argument(
        "--prompts",
        default=None,
        help=f"Comma-separated subset of prompts to run ({', '.join(prompts.PROMPTS)}).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=_DEFAULT_WORKERS,
        help="Maximum concurrent prompt requests (default: 1).",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="JSONL checkpoint file for resuming interrupted runs.",
    )
    args = ap.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be a finite number > 0")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    selected_prompts = tuple(prompts.PROMPTS)
    if args.prompts is not None:
        try:
            selected_prompts = _parse_prompts_arg(args.prompts)
        except ValueError as e:
            ap.error(str(e))

    prompt_results = _run_prompts(
        selected_prompts,
        url=args.url,
        model=args.model,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        max_chars=args.max_chars,
        workers=args.workers,
        fail_fast=args.fail_fast,
        checkpoint_path=args.checkpoint,
    )

    report: dict = {"model": args.model, "url": args.url, "prompts": prompt_results}
    report["summary"] = _build_summary(report["prompts"], selected_prompts)
    print(json.dumps(report, indent=2))
    return 1 if report["summary"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
