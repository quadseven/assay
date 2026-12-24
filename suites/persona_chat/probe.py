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
import contextvars
import difflib
import json
import math
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import persona_contracts as contracts
import persona_prompts as prompts

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_freeze  # noqa: E402
import exec_pool  # noqa: E402
from checkpoint import RunCheckpoint  # noqa: E402
from http_client import validate_http_url  # noqa: E402
from provenance import (  # noqa: E402
    DecodingConfig,
    add_decoding_args,
    build_provenance,
    call_with_decoding_fallback,
    decoding_config_from_args,
    degrade_decoding_config,
    make_decoding_config,
    sha256_json,
)

_DEFAULT_WORKERS = 1
_DEFAULT_MAX_CHARS = 320
_DEFAULT_MAX_TOKENS = 1200
_EVIDENCE_SCHEMA_VERSION = 1
_RAW_EVIDENCE_SINK: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_persona_chat_raw_evidence_sink", default=None
)
_ACTIVE_DECODING: contextvars.ContextVar[DecodingConfig | None] = contextvars.ContextVar(
    "_persona_chat_active_decoding", default=None
)


class _DecodingTracker:
    """Thread-safe holder that monotonically merges provider decoding fallbacks."""

    def __init__(self, decoding: DecodingConfig) -> None:
        self._lock = threading.Lock()
        self._decoding = decoding

    @property
    def current(self) -> DecodingConfig:
        with self._lock:
            return self._decoding

    def update(self, effective: DecodingConfig) -> None:
        with self._lock:
            cur = self._decoding
            if effective == cur:
                return
            unsupported: list[str] = []
            if cur.seed_applied and not effective.seed_applied:
                unsupported.append("seed")
            if cur.temperature_applied and not effective.temperature_applied:
                unsupported.append("temperature")
            if unsupported:
                self._decoding = degrade_decoding_config(
                    cur,
                    unsupported_params=unsupported,
                    reason=effective.reason or "provider rejected decoding parameter",
                )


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


def _parse_completion_payload(payload: Any) -> tuple[str, str, dict[str, Any]]:
    """Validate an OpenAI chat completion payload and return (content, reasoning, diagnosis)."""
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
    diagnosis: dict[str, Any] = {
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_chars": len(reasoning),
        "thinking_overrun": bool(
            not content.strip() and reasoning and choice.get("finish_reason") == "length"
        ),
    }
    return content, reasoning, diagnosis


def ask(
    url: str,
    model: str,
    prompt: str,
    *,
    timeout: float = 180.0,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    client: httpx.Client | None = None,
    decoding: DecodingConfig | None = None,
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
    active_decoding = decoding if decoding is not None else (_ACTIVE_DECODING.get() or make_decoding_config())
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
    }
    start = time.monotonic()
    with contextlib.ExitStack() as stack:
        http_client = client if client is not None else stack.enter_context(httpx.Client())

        def _send(req_body: dict[str, Any]) -> bytes:
            resp = http_client.post(endpoint, json=req_body, timeout=timeout)
            resp.raise_for_status()
            return resp.content

        raw, effective_decoding = call_with_decoding_fallback(_send, body, active_decoding, api="openai")
    elapsed = time.monotonic() - start
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProbeResponseError(f"endpoint returned non-JSON response: {exc}") from exc
    content, reasoning, diagnosis = _parse_completion_payload(payload)
    sink = _RAW_EVIDENCE_SINK.get()
    if sink is not None:
        sink["payload"] = payload
        sink["reasoning"] = reasoning
        sink["decoding"] = effective_decoding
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
    decoding_tracker: _DecodingTracker | None = None,
) -> dict:
    """Send one persona prompt and grade the reply or record a probe/transport error."""
    raw_evidence: dict[str, Any] = {}
    sink_token = _RAW_EVIDENCE_SINK.set(raw_evidence)
    decoding_token = _ACTIVE_DECODING.set(decoding_tracker.current) if decoding_tracker is not None else None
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
    finally:
        if decoding_token is not None:
            _ACTIVE_DECODING.reset(decoding_token)
        _RAW_EVIDENCE_SINK.reset(sink_token)
    effective = raw_evidence.get("decoding")
    if decoding_tracker is not None and isinstance(effective, DecodingConfig):
        decoding_tracker.update(effective)
    verdicts = contracts.grade(reply, max_chars=max_chars)
    ok = contracts.qualifies(verdicts)
    return {
        "name": name,
        "qualifies": ok,
        "seconds": round(elapsed, 2),
        "diagnosis": diagnosis,
        "reply": reply,
        "reasoning": raw_evidence.get("reasoning", ""),
        "payload": raw_evidence.get("payload"),
        "verdicts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in verdicts],
    }


def _stdout_prompt_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the compact stdout representation of one prompt result without raw payload blobs."""
    if "error" in entry:
        return {"name": entry["name"], "qualifies": entry["qualifies"], "error": entry["error"]}
    return {
        "name": entry["name"],
        "qualifies": entry["qualifies"],
        "seconds": entry["seconds"],
        "diagnosis": entry["diagnosis"],
        "reply": str(entry["reply"]).strip(),
        "verdicts": entry["verdicts"],
    }


def _verify_corpus(
    *,
    allow_unfrozen: bool = False,
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
) -> corpus_freeze.VerificationResult:
    """Verify the frozen persona_chat corpus sidecar unless `--allow-unfrozen` is set."""
    return corpus_freeze.verify_corpus(
        "persona_chat",
        manifest_path=manifest_path,
        repo_root=repo_root,
        allow_unfrozen=allow_unfrozen,
    )


def _write_evidence(
    out_path: Path | str,
    *,
    model: str,
    url: str,
    prompt_results: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    selected_prompts: Sequence[str],
    max_chars: int,
    max_tokens: int,
    fail_fast: bool,
    provenance: Mapping[str, Any] | None = None,
    frozen: bool = True,
) -> None:
    """Persist complete untruncated raw evidence and run summary to JSON."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    document: dict[str, Any] = {
        "schema_version": _EVIDENCE_SCHEMA_VERSION,
        "suite": "persona_chat",
        "model": model,
        "url": url,
        "frozen": frozen,
        "run_config": {
            "max_chars": max_chars,
            "max_tokens": max_tokens,
            "selected_prompts": list(selected_prompts),
            "fail_fast": fail_fast,
        },
        "prompts": [dict(entry) for entry in prompt_results],
        "summary": dict(summary),
    }
    if provenance is not None:
        document["provenance"] = dict(provenance)
    target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _parse_rescore_run_config(stored: Mapping[str, Any]) -> tuple[int, tuple[str, ...] | None]:
    """Extract and validate `max_chars` and `selected_prompts` from stored `run_config`."""
    run_config = stored.get("run_config")
    max_chars = _DEFAULT_MAX_CHARS
    selected_prompts: tuple[str, ...] | None = None
    if not isinstance(run_config, Mapping):
        return max_chars, selected_prompts
    raw_max_chars = run_config.get("max_chars")
    if raw_max_chars is not None:
        if isinstance(raw_max_chars, bool) or not isinstance(raw_max_chars, int) or raw_max_chars < 1:
            raise ValueError(f"invalid run_config.max_chars: {raw_max_chars!r}")
        max_chars = raw_max_chars
    raw_selected = run_config.get("selected_prompts")
    if raw_selected is not None:
        if not isinstance(raw_selected, list):
            raise ValueError("run_config.selected_prompts must be a list")
        selected_prompts = _resolve_prompts(raw_selected)
    return max_chars, selected_prompts


def _extract_prompt_reply(name: str, entry: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Extract `(reply, diagnosis)` from a stored prompt entry's payload or reply field."""
    raw_payload = entry.get("payload")
    if raw_payload is not None:
        if not isinstance(raw_payload, dict):
            raise ValueError(f"prompt entry {name!r} has non-object 'payload'")
        reply, _reasoning, diagnosis = _parse_completion_payload(raw_payload)
        return reply, diagnosis
    raw_reply = entry.get("reply")
    if not isinstance(raw_reply, str):
        raise ValueError(f"prompt entry {name!r} is missing string 'reply'")
    return raw_reply, None


def _rescore_prompt_entry(
    idx: int,
    entry: Any,
    *,
    max_chars: int,
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Re-grade one stored prompt entry and return `(name, summary_entry, recomputed_item, stored_item)`."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"prompt entry {idx} must be an object")
    name = entry.get("name")
    if not isinstance(name, str) or name not in prompts.PROMPTS:
        raise ValueError(f"prompt entry {idx} has invalid prompt name {name!r}")

    if "error" in entry:
        err_entry = {"name": name, "qualifies": None, "error": entry["error"]}
        stored_err = {"name": name, "qualifies": entry.get("qualifies"), "error": entry.get("error")}
        return name, err_entry, err_entry, stored_err

    reply, recomputed_diagnosis = _extract_prompt_reply(name, entry)
    verdicts = contracts.grade(reply, max_chars=max_chars)
    ok = contracts.qualifies(verdicts)
    summary_entry: dict[str, Any] = {"name": name, "qualifies": ok}
    seconds = entry.get("seconds")
    if seconds is not None and not isinstance(seconds, bool) and isinstance(seconds, (int, float)):
        summary_entry["seconds"] = seconds

    recomputed_item: dict[str, Any] = {
        "name": name,
        "qualifies": ok,
        "verdicts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in verdicts],
    }
    stored_item: dict[str, Any] = {
        "name": name,
        "qualifies": entry.get("qualifies"),
        "verdicts": entry.get("verdicts"),
    }
    if recomputed_diagnosis is not None:
        recomputed_item["diagnosis"] = recomputed_diagnosis
        stored_item["diagnosis"] = entry.get("diagnosis")
    return name, summary_entry, recomputed_item, stored_item


def rescore_data(stored: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Offline re-grade a parsed raw evidence document using ``persona_contracts.py``.

    Returns ``(recomputed, stored_comparable)`` dicts suitable for equality
    checking and diff reporting.
    """
    if not isinstance(stored, Mapping):
        raise ValueError("stored evidence must be a JSON object")
    stored_summary = stored.get("summary")
    if not isinstance(stored_summary, Mapping):
        raise ValueError("stored evidence is missing 'summary' object")
    raw_prompts = stored.get("prompts")
    if not isinstance(raw_prompts, list):
        raise ValueError("stored evidence is missing 'prompts' list")

    max_chars, selected_prompts = _parse_rescore_run_config(stored)
    recomputed_for_summary: list[dict[str, Any]] = []
    recomputed_prompts: list[dict[str, Any]] = []
    stored_prompts: list[dict[str, Any]] = []
    seen_names: list[str] = []

    for idx, entry in enumerate(raw_prompts):
        name, summary_entry, recomputed_item, stored_item = _rescore_prompt_entry(
            idx, entry, max_chars=max_chars
        )
        seen_names.append(name)
        recomputed_for_summary.append(summary_entry)
        recomputed_prompts.append(recomputed_item)
        stored_prompts.append(stored_item)

    if selected_prompts is None:
        selected_prompts = _resolve_prompts(seen_names) if seen_names else ()

    recomputed = {
        "summary": _build_summary(recomputed_for_summary, selected_prompts),
        "prompts": recomputed_prompts,
    }
    stored_comparable = {
        "summary": dict(stored_summary),
        "prompts": stored_prompts,
    }
    return recomputed, stored_comparable


def rescore(path: Path | str) -> int:
    """Load a raw evidence JSON file, re-grade every prompt offline, and compare summaries."""
    evidence_path = Path(path)
    try:
        stored = json.loads(evidence_path.read_text(encoding="utf-8"))
        recomputed, stored_comparable = rescore_data(stored)
    except (OSError, json.JSONDecodeError, ProbeResponseError, ValueError, KeyError, TypeError) as exc:
        print(f"failed to rescore {evidence_path}: {exc}", file=sys.stderr)
        return 1

    if recomputed != stored_comparable:
        diff = "".join(
            difflib.unified_diff(
                json.dumps(stored_comparable, indent=2, sort_keys=True).splitlines(keepends=True),
                json.dumps(recomputed, indent=2, sort_keys=True).splitlines(keepends=True),
                fromfile="stored",
                tofile="recomputed",
            )
        )
        print(f"stored summary does not match offline re-grade:\n{diff}", file=sys.stderr)
        return 1

    print(json.dumps(recomputed, indent=2))
    return 0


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
    decoding: DecodingConfig | None = None,
    decoding_out: list[DecodingConfig] | None = None,
) -> list[dict]:
    """Execute selected persona prompts with bounded workers and optional checkpoint resume."""
    should_stop = (lambda entry: "error" in entry or not entry["qualifies"]) if fail_fast else None
    active_decoding = decoding if decoding is not None else make_decoding_config()
    tracker = _DecodingTracker(active_decoding)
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
                decoding_tracker=tracker,
            )
            if ckpt is not None and "error" not in entry:
                ckpt.record(name, entry)
            return entry

        results = exec_pool.map_bounded(
            selected_prompts,
            _eval_prompt,
            max_workers=workers,
            fail_fast=fail_fast,
            should_stop=should_stop,
        )
    if decoding_out is not None:
        decoding_out.append(tracker.current)
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for persona_chat probe."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=lambda prog: argparse.HelpFormatter(prog, width=120),
    )
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-chars", type=int, default=_DEFAULT_MAX_CHARS)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=_DEFAULT_MAX_TOKENS,
        help="generous by default: a reasoning model must be allowed to finish "
        "thinking, or an empty content field is measured as a bad answer when "
        "it is really an unfinished one",
    )
    add_decoding_args(ap)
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
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write complete raw evidence (untruncated reply, reasoning, payload, and summary) JSON to this path.",
    )
    ap.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="Re-grade a stored raw evidence JSON file offline and exit non-zero on summary mismatch.",
    )
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        default=False,
        help="Allow running when suites/persona_chat/corpus.sha256 is missing or drifted (records frozen=false).",
    )
    return ap


def _validate_rescore_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject live-run flags that cannot be combined with `--rescore`."""
    if args.out is not None:
        ap.error("--out cannot be used with --rescore")
    if args.url is not None or args.model is not None:
        ap.error("--url and --model cannot be used with --rescore")
    if args.checkpoint is not None:
        ap.error("--checkpoint cannot be used with --rescore")
    if args.prompts is not None:
        ap.error("--prompts cannot be used with --rescore")
    if args.allow_unfrozen:
        ap.error("--allow-unfrozen cannot be used with --rescore")


def _validate_live_args(
    ap: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[tuple[str, ...], DecodingConfig]:
    """Validate live-run CLI arguments and return `(selected_prompts, decoding_config)`."""
    if not args.url or not args.model:
        ap.error("--url and --model are required unless --rescore is specified")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be a finite number > 0")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    try:
        decoding = decoding_config_from_args(args)
    except ValueError as e:
        ap.error(str(e))
    if args.prompts is None:
        return tuple(prompts.PROMPTS), decoding
    try:
        return _parse_prompts_arg(args.prompts), decoding
    except ValueError as e:
        ap.error(str(e))


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    if args.rescore is not None:
        _validate_rescore_args(ap, args)
        return rescore(args.rescore)
    selected_prompts, decoding = _validate_live_args(ap, args)
    try:
        corpus_verification = _verify_corpus(allow_unfrozen=args.allow_unfrozen)
    except (corpus_freeze.CorpusFreezeError, corpus_freeze.ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    decoding_out: list[DecodingConfig] = []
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
        decoding=decoding,
        decoding_out=decoding_out,
    )
    effective_decoding = decoding_out[-1] if decoding_out else decoding
    prompt_sha256 = sha256_json({name: prompts.build(name) for name in selected_prompts})
    provenance = build_provenance(
        suite="persona_chat",
        model=args.model,
        decoding=effective_decoding,
        endpoint_url=args.url,
        prompt_sha256=prompt_sha256,
        runner_params={
            "max_tokens": args.max_tokens,
            "max_chars": args.max_chars,
            "timeout": args.timeout,
            "workers": args.workers,
            "fail_fast": args.fail_fast,
            "selected_prompts": list(selected_prompts),
            "allow_unfrozen": bool(args.allow_unfrozen),
        },
    )
    provenance["frozen"] = corpus_verification.frozen
    provenance["corpus_freeze"] = corpus_verification.to_dict()

    summary = _build_summary(prompt_results, selected_prompts)
    if args.out is not None:
        _write_evidence(
            args.out,
            model=args.model,
            url=args.url,
            prompt_results=prompt_results,
            summary=summary,
            selected_prompts=selected_prompts,
            max_chars=args.max_chars,
            max_tokens=args.max_tokens,
            fail_fast=args.fail_fast,
            provenance=provenance,
            frozen=corpus_verification.frozen,
        )
    report: dict = {
        "model": args.model,
        "url": args.url,
        "frozen": corpus_verification.frozen,
        "prompts": [_stdout_prompt_entry(p) for p in prompt_results],
        "summary": summary,
        "provenance": provenance,
    }
    print(json.dumps(report, indent=2))
    return 1 if report["summary"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
