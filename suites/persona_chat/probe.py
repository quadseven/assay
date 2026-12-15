"""Fire the persona prompts at a served endpoint and report verdicts + speed.

The thin IO seam, mirroring spark_serving/probe.py. Every decision about what
a response MEANS lives in `contracts.py` (pure, unit-tested); this module only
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
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import persona_contracts as contracts
import persona_prompts as prompts


class ProbeResponseError(RuntimeError):
    """The endpoint returned an HTTP 200 response that is not a valid completion."""


def _http_endpoint(url: str) -> str:
    """The endpoint, if it is http(s). The URL comes from the operator's command
    line; refusing file: and custom schemes keeps urlopen from reading local
    files or speaking something other than HTTP."""
    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in ("http", "https"):
        raise ValueError(f"endpoint must be an http(s) URL, got scheme {scheme!r}: {url!r}")
    return url.rstrip("/")


def ask(
    url: str, model: str, prompt: str, *, timeout: float = 180.0, max_tokens: int = 400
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
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode()
    req = urllib.request.Request(  # noqa: S310 - scheme checked by _http_endpoint
        f"{_http_endpoint(url)}/v1/chat/completions",
        data=body,
        headers={"content-type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme checked above
        raw = resp.read()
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
    args = ap.parse_args(argv)

    report: dict = {"model": args.model, "url": args.url, "prompts": []}
    qualified = 0
    errors = 0
    for name in prompts.PROMPTS:
        try:
            reply, elapsed, diagnosis = ask(
                args.url, args.model, prompts.build(name), max_tokens=args.max_tokens
            )
        except (ProbeResponseError, urllib.error.URLError, TimeoutError, OSError) as e:
            errors += 1
            report["prompts"].append({"name": name, "qualifies": None, "error": f"{type(e).__name__}: {e}"})
            continue
        verdicts = contracts.grade(reply, max_chars=args.max_chars)
        ok = contracts.qualifies(verdicts)
        qualified += ok
        report["prompts"].append(
            {
                "name": name,
                "qualifies": ok,
                "seconds": round(elapsed, 2),
                "diagnosis": diagnosis,
                "reply": reply.strip()[:400],
                "verdicts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in verdicts],
            }
        )

    evaluated = len(prompts.PROMPTS) - errors
    timed = [p["seconds"] for p in report["prompts"] if "seconds" in p]
    report["summary"] = {
        "qualify": f"{qualified}/{evaluated}",
        "evaluated": evaluated,
        "errors": errors,
        "mean_s": round(sum(timed) / len(timed), 2) if timed else None,
        "max_s": max(timed) if timed else None,
    }
    print(json.dumps(report, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
