"""Run the review_quality corpus against OpenCode Go chat-completions models.

    OPENCODE_GO_API_KEY=... python rq_runner.py --reps 2 [--models a,b] [--historical] [--out results/DATE]
    python rq_runner.py --rows results/DATE/rows.json     # re-summarize a stored run, no model calls
    python rq_runner.py --rows results/DATE/rows.json --chain-out chain.json   # also write the chain as JSON

The request shape is what a reviewer sends: a JSON-only system prompt, the diff
as the user message, max_tokens 8192, a hard 45 s total deadline per call.
Cost is computed from the provider's reported token usage and the docs' list
prices (uncached input: review prompts are different every time). Every run
ends with the chain `rq_recommend` derives from the measured rows.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import email.utils
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC
from pathlib import Path

import httpx
import rq_corpus
import rq_grade
import rq_history
import rq_labeled_grade
import rq_recommend

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import gh_client  # noqa: E402
from checkpoint import RunCheckpoint  # noqa: E402
from http_client import validate_http_url  # noqa: E402

URL = "https://opencode.ai/zen/go/v1/chat/completions"
TIMEOUT_S = 45.0
CORPUS_VERSIONS = ("v1", "v2")
QUALITY_STATUSES = ("ok", "empty", "bad_json")
TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
RETRY_MAX_ATTEMPTS = 4
RETRY_BASE_DELAY_S = 0.5
RETRY_MAX_DELAY_S = 8.0
_WARMUP_MAX_ATTEMPTS: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "_WARMUP_MAX_ATTEMPTS", default=None
)
SYSTEM = (
    'You review code diffs. Reply ONLY with JSON {"findings":[{"path":str,"line":int,"rule":str,'
    '"severity":"low|medium|high|critical","message":str}]}. Report real bugs; empty list only if there are none.'
)
LABELED_SYSTEM = (
    "You judge whether a pull-request review comment should be acted on or declined. "
    'Reply ONLY with JSON {"verdict":"acted_on|declined","reason":str}.'
)
# name -> (model id, extra body, $/M input, $/M output, Go monthly limit $).
# A None price is not yet known: such a model runs only with --price NAME=IN,OUT,LIMIT.
MODELS: dict[str, tuple[str, dict, float | None, float | None, float | None]] = {
    "deepseek-v4.1-flash (think off)": (
        "deepseek-v4.1-flash",
        {"thinking": {"type": "disabled"}},
        0.15,
        0.60,
        60,
    ),
    "deepseek-v4.1-flash (think on)": ("deepseek-v4.1-flash", {}, 0.15, 0.60, 60),
    "mimo-v2.6-flash (think off)": ("mimo-v2.6-flash", {"thinking": {"type": "disabled"}}, 0.14, 0.28, 60),
    "mimo-v2.5 (think off)": ("mimo-v2.5", {"thinking": {"type": "disabled"}}, 0.14, 0.28, 60),
    "glm-5.3-flash": ("glm-5.3-flash", {}, 0.15, 0.50, 60),
    "glm-5.2": ("glm-5.2", {}, 1.40, 4.40, 60),
    "kimi-k2.7-code": ("kimi-k2.7-code", {}, 0.95, 4.00, 60),
    "hy3": ("hy3", {"response_format": None}, 0.14, 0.58, 60),
    "longcat-2.0": ("longcat-2.0", {}, 0.30, 1.20, 60),
    "qwen3.8-flash": ("qwen3.8-flash", {}, None, None, 60),
    "longcat-2.5-preview-free": ("longcat-2.5-preview-free", {}, 0.0, 0.0, None),
}


async def _async_sleep(delay: float) -> None:
    """Default async sleep helper for retry backoff (injectable in tests)."""
    await asyncio.sleep(delay)


def _parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into delay seconds."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        pass
    else:
        return max(0.0, numeric) if math.isfinite(numeric) else None
    try:
        dt = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    current = time.time() if now is None else now
    delta = dt.timestamp() - current
    return max(0.0, delta) if math.isfinite(delta) else None


def _retry_delay(
    attempt: int,
    retry_after: str | None,
    *,
    base_delay_s: float,
    max_delay_s: float,
) -> float:
    """Compute bounded backoff delay in seconds after a 1-indexed failed attempt."""
    parsed = _parse_retry_after(retry_after)
    if parsed is not None:
        return min(parsed, max_delay_s)
    return min(base_delay_s * (2 ** max(0, attempt - 1)), max_delay_s)


def _build_request(key: str, model: str, extra: dict, diff: str, system: str) -> tuple[dict, dict]:
    """Build the chat-completions JSON body and HTTP headers for one call."""
    body = {
        "model": model,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": diff}],
    }
    for k, v in extra.items():  # a None value removes a default field (hy3 rejects response_format)
        if v is None:
            body.pop(k, None)
        else:
            body[k] = v
    headers = {"x-opencode-session": str(uuid.uuid4()), "user-agent": "assay-review-quality/1"}
    if key:  # a self-hosted endpoint may need none; an empty bearer is an illegal header
        headers["authorization"] = f"Bearer {key}"
    return body, headers


def _parse_response(resp: httpx.Response, seconds: float) -> dict:
    """Parse an HTTP 200 chat-completions response into text, latency, and token usage."""
    try:
        data = resp.json()
    except ValueError as exc:
        return {"failure": "error", "detail": f"bad json response: {type(exc).__name__}", "seconds": seconds}
    if not isinstance(data, dict):
        return {"failure": "error", "detail": "invalid response payload", "seconds": seconds}
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return {"failure": "error", "detail": "missing choices", "seconds": seconds}
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict):
        return {"failure": "error", "detail": "missing message", "seconds": seconds}
    content = message.get("content")
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        return {"failure": "error", "detail": "invalid message content", "seconds": seconds}
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    return {
        "text": text,
        "seconds": seconds,
        "in_tok": usage.get("prompt_tokens"),
        "out_tok": usage.get("completion_tokens"),
    }


async def call(
    client: httpx.AsyncClient,
    key: str,
    model: str,
    extra: dict,
    diff: str,
    system: str = SYSTEM,
    *,
    max_attempts: int | None = None,
    base_delay_s: float = RETRY_BASE_DELAY_S,
    max_delay_s: float = RETRY_MAX_DELAY_S,
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
) -> dict:
    """Send one chat-completions request with bounded retry on transient HTTP/network errors.

    Retries transient HTTP statuses (429, 500, 502, 503, 504) and `httpx.TransportError`
    with capped exponential backoff and `Retry-After` handling. Never retries timeouts
    (`TimeoutError` / `httpx.TimeoutException`) or non-429 4xx client errors.
    """
    validate_http_url(URL)
    body, headers = _build_request(key, model, extra, diff, system)
    configured = max_attempts if max_attempts is not None else _WARMUP_MAX_ATTEMPTS.get()
    attempts = max(1, RETRY_MAX_ATTEMPTS if configured is None else configured)
    sleep = _async_sleep if sleep_fn is None else sleep_fn
    for attempt in range(1, attempts + 1):
        start = time.monotonic()
        try:
            resp = await asyncio.wait_for(client.post(URL, json=body, headers=headers), TIMEOUT_S)
        except (TimeoutError, httpx.TimeoutException):
            return {"failure": "timeout", "seconds": round(time.monotonic() - start, 1)}
        except httpx.TransportError as exc:
            seconds = round(time.monotonic() - start, 1)
            if attempt >= attempts:
                return {"failure": "error", "detail": type(exc).__name__, "seconds": seconds}
            delay = _retry_delay(attempt, None, base_delay_s=base_delay_s, max_delay_s=max_delay_s)
            if delay > 0:
                await sleep(delay)
            continue
        except httpx.HTTPError as exc:
            return {
                "failure": "error",
                "detail": type(exc).__name__,
                "seconds": round(time.monotonic() - start, 1),
            }
        seconds = round(time.monotonic() - start, 1)
        if resp.status_code in TRANSIENT_HTTP_STATUS_CODES and attempt < attempts:
            delay = _retry_delay(
                attempt,
                resp.headers.get("Retry-After"),
                base_delay_s=base_delay_s,
                max_delay_s=max_delay_s,
            )
            if delay > 0:
                await sleep(delay)
            continue
        if resp.status_code != 200:
            return {"failure": "error", "detail": f"HTTP {resp.status_code}", "seconds": seconds}
        return _parse_response(resp, seconds)
    raise AssertionError("unreachable")  # pragma: no cover


def _checkpoint_key(name: str, case_id: str, rep: int) -> str:
    """Return the deterministic checkpoint key for a ``(model, case_id, rep)`` item."""
    return json.dumps([name, case_id, rep], separators=(",", ":"))


def _checkpoint_metadata(
    *,
    models: Sequence[str],
    reps: int,
    cases: Sequence[rq_corpus.Case],
    corpus_version: str,
    system: str,
    url: str,
) -> dict[str, object]:
    """Build deterministic run metadata for ``RunCheckpoint`` validation."""
    return {
        "suite": "review_quality",
        "url": url,
        "models": list(models),
        "reps": reps,
        "corpus_version": corpus_version,
        "cases": [c.case_id for c in cases],
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
    }


def _load_cached_row(ckpt: RunCheckpoint | None, name: str, case_id: str, rep: int) -> dict | None:
    """Return a cached completed row from ``ckpt``, or ``None`` if absent or a transport error."""
    if ckpt is None:
        return None
    cached = ckpt.get(_checkpoint_key(name, case_id, rep))
    if not isinstance(cached, dict):
        return None
    if cached.get("status") == "error":
        return None
    if cached.get("model") != name or cached.get("case") != case_id or cached.get("rep") != rep:
        return None
    return dict(cached)


async def run(
    models: list[str],
    reps: int,
    concurrency: int,
    key: str,
    cases: list[rq_corpus.Case],
    system: str = SYSTEM,
    warmup: bool = False,
    corpus_version: str = "v1",
    checkpoint: Path | str | None = None,
) -> list[dict]:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if corpus_version not in CORPUS_VERSIONS:
        raise ValueError(f"unknown corpus version: {corpus_version!r}")
    sem = asyncio.Semaphore(concurrency)

    with contextlib.ExitStack() as stack:
        ckpt: RunCheckpoint | None = None
        if checkpoint is not None:
            meta = _checkpoint_metadata(
                models=models,
                reps=reps,
                cases=cases,
                corpus_version=corpus_version,
                system=system,
                url=URL,
            )
            ckpt = stack.enter_context(RunCheckpoint(checkpoint, metadata=meta))

        async def one(name: str, case: rq_corpus.Case, rep: int) -> dict:
            cached = _load_cached_row(ckpt, name, case.case_id, rep)
            if cached is not None:
                return cached
            model, extra, p_in, p_out, _limit = MODELS[name]
            async with sem:
                out = await call(client, key, model, extra, case.diff, system)
            g = rq_grade.grade(
                out.get("text"),
                has_bug=case.has_bug,
                path=case.path,
                line=case.line,
                keywords=case.keywords,
                failure=out.get("failure"),
                locations=case.locations,
                whole_pr=case.whole_pr,
                version=corpus_version,
            )
            cost = ((out.get("in_tok") or 0) * p_in + (out.get("out_tok") or 0) * p_out) / 1e6
            row = {
                "model": name,
                "case": case.case_id,
                "kind": case.kind,
                "size": case.size,
                "rep": rep,
                "corpus_version": corpus_version,
                "status": g.status,
                "caught": g.caught,
                "fp": g.false_positives,
                "findings": g.findings,
                "seconds": out["seconds"],
                "in_tok": out.get("in_tok"),
                "out_tok": out.get("out_tok"),
                "cost": cost,
                "detail": out.get("detail"),
            }
            if ckpt is not None and row["status"] != "error":
                ckpt.record(_checkpoint_key(name, case.case_id, rep), row)
            return row

        async with httpx.AsyncClient(timeout=TIMEOUT_S + 5) as client:
            if warmup:
                warm_models = [
                    m
                    for m in models
                    if any(
                        _load_cached_row(ckpt, m, c.case_id, r) is None for c in cases for r in range(reps)
                    )
                ]
                if warm_models:
                    await _warm(warm_models, key, system, concurrency, client=client, sem=sem)
            rows = await asyncio.gather(*(one(m, c, r) for m in models for c in cases for r in range(reps)))
    return list(rows)


BUCKETS = (*rq_corpus.SIZES, rq_history.SIZE)


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else float("nan")


def _rate(rows: list[dict], test) -> float:
    return sum(1 for r in rows if test(r)) / len(rows) if rows else float("nan")


def _summarize_one(name: str, size: str, sub: list[dict]) -> dict:
    """Aggregate one (model, size) bucket, excluding transport errors and timeouts from quality denominators."""
    evaluable = [r for r in sub if r["status"] in QUALITY_STATUSES]
    bug = [r for r in evaluable if r["kind"] != "clean"]
    clean = [r for r in evaluable if r["kind"] == "clean"]
    answered = [r for r in sub if r["status"] in ("ok", "empty")]
    cost = statistics.mean(r["cost"] for r in answered) if answered else float("nan")
    limit = MODELS.get(name, (name, {}, None, None, None))[4]
    seconds = [r["seconds"] for r in answered]
    return {
        "model": name,
        "size": size,
        "n": len(sub),
        "catch": _rate(bug, lambda r: r["caught"]),
        "empty_on_bug": _rate(bug, lambda r: r["status"] == "empty"),
        "fp_clean": _rate(clean, lambda r: r["fp"] > 0),
        "timeout": _rate(sub, lambda r: r["status"] == "timeout"),
        "bad_json": _rate(sub, lambda r: r["status"] == "bad_json"),
        "transport_error": _rate(sub, lambda r: r["status"] == "error"),
        "p50": _pct(seconds, 0.5),
        "p95": _pct(seconds, 0.95),
        "cost": cost,
        "reviews_per_month": (limit / cost) if (limit and cost == cost and cost > 0) else None,
    }


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for name in sorted({r["model"] for r in rows}):
        for size in BUCKETS:
            sub = [r for r in rows if r["model"] == name and r["size"] == size]
            if sub:
                out.append(_summarize_one(name, size, sub))
    return out


def render(summary: list[dict]) -> str:
    head = "| model | size | n | catch | empty on bug | FP on clean | timeout | bad_json | transport_error | p50 s | p95 s | $/review | reviews/mo (Go) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"

    def f(x: float) -> str:
        return "-" if x != x else f"{x:.0%}"

    lines = [
        f"| {s['model']} | {s['size']} | {s['n']} | {f(s['catch'])} | {f(s['empty_on_bug'])} | {f(s['fp_clean'])} | {f(s['timeout'])} | {f(s.get('bad_json', float('nan')))} | {f(s.get('transport_error', float('nan')))} | {s['p50']:.1f} | {s['p95']:.1f} | "
        f"{'-' if s['cost'] != s['cost'] else format(s['cost'], '.4f')} | {'unlimited' if s['reviews_per_month'] is None and free_models([s['model']]) else ('-' if s['reviews_per_month'] is None else format(s['reviews_per_month'], ',.0f'))} |"
        for s in summary
    ]
    return head + "\n".join(lines) + "\n"


def estimate_plan_share(
    models: list[str], reps: int, cases: list[rq_corpus.Case], out_tokens: int = 500
) -> tuple[float, float]:
    """(list-price dollars, share of the OpenCode Go plan allowance) for a planned run.

    The allowances are counted per model as spend / that model's monthly limit and
    pooled, so a run costs `dollars / limit` of the plan whichever model it hits.
    The 5-hour cap is 20% of the pool: a full sweep can lock a live reviewer out.
    """
    dollars = share = 0.0
    for name in models:
        _model, _extra, p_in, p_out, limit = MODELS[name]
        for case in cases:
            cost = (len(case.diff) / rq_corpus.CHARS_PER_TOKEN * p_in + out_tokens * p_out) / 1e6 * reps
            dollars += cost
            share += cost / limit if limit else 0.0
    return dollars, share


def _report_warm_result(name: str, res: object) -> None:
    if isinstance(res, BaseException) and not isinstance(res, Exception):
        raise res
    if isinstance(res, Exception):
        tb = "".join(traceback.format_exception(type(res), res, res.__traceback__))
        print(f"warmup error ({name}):\n{tb}", file=sys.stderr, end="")
    elif isinstance(res, dict) and res.get("failure"):
        detail = res.get("detail")
        msg = f"{res['failure']} ({detail})" if detail else res["failure"]
        print(f"warmup warning ({name}): {msg}", file=sys.stderr)


async def _warm(
    names: list[str],
    key: str,
    system: str,
    concurrency: int = 4,
    *,
    client: httpx.AsyncClient | None = None,
    sem: asyncio.Semaphore | None = None,
) -> None:
    """One unscored call per model so a cold load is not scored as latency."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if not names:
        return
    probe = rq_corpus.build_case("off_by_one", "10k").diff
    # When `sem` is passed (e.g. from `run`), it overrides `concurrency`;
    # `concurrency` is used when `_warm` is called standalone.
    limit = sem if sem is not None else asyncio.Semaphore(concurrency)

    async def _run_probes(active_client: httpx.AsyncClient) -> None:
        async def one(name: str) -> dict:
            model, extra, *_ = MODELS[name]
            async with limit:
                token = _WARMUP_MAX_ATTEMPTS.set(1)
                try:
                    return await call(active_client, key, model, extra, probe, system)
                finally:
                    _WARMUP_MAX_ATTEMPTS.reset(token)

        results = await asyncio.gather(*(one(name) for name in names), return_exceptions=True)
        for name, res in zip(names, results, strict=True):
            _report_warm_result(name, res)

    if client is not None:
        await _run_probes(client)
    else:
        async with httpx.AsyncClient(timeout=TIMEOUT_S + 5) as owned_client:
            await _run_probes(owned_client)


def apply_prices(overrides: list[str]) -> None:
    """Set `NAME=IN,OUT,LIMIT` ($/M input, $/M output, monthly limit $) on known models."""
    for item in overrides:
        name, _, numbers = item.partition("=")
        if name not in MODELS:
            raise SystemExit(f"--price: unknown model {name!r}")
        p_in, p_out, limit = (float(x) for x in numbers.split(","))
        model, extra, *_ = MODELS[name]
        MODELS[name] = (model, extra, p_in, p_out, limit)


def unpriced(names: list[str]) -> list[str]:
    return [n for n in names if MODELS[n][2] is None or MODELS[n][3] is None]


def free_models(names: list[str]) -> set[str]:
    """Models with no plan limit: a free tier (or a self-hosted endpoint) that can vanish."""
    return {n for n in names if MODELS.get(n, ("", {}, 0, 0, None))[4] is None}


def chain_spec(rec: rq_recommend.Recommendation) -> list[dict]:
    """Each place of the chain, primary first, as the request a reviewer sends.

    `extra` merges into the request body; a null value removes that field (hy3
    answers HTTP 400 whenever `response_format` is sent).
    """
    specs = []
    for n in rec.chain:
        spec = MODELS.get(n)
        model, extra = (spec[0], spec[1]) if spec is not None else (n, {})
        specs.append({"name": n, "model": model, "extra": extra})
    return specs


def load_corpus(corpus_version: str, sizes: Sequence[str]) -> list[rq_corpus.Case]:
    """Build synthetic cases for `corpus_version`, verifying the v2 sidecar digest before filtering."""
    if corpus_version not in CORPUS_VERSIONS:
        raise ValueError(f"unknown corpus version: {corpus_version!r}")
    if corpus_version == "v2":
        full_cases = rq_corpus.build_corpus_v2()
        rq_corpus.verify_v2_digest(full_cases)
    else:
        full_cases = rq_corpus.build_corpus()
    return [c for c in full_cases if c.size in sizes]


def load_rows(path: Path) -> list[dict]:
    """Load stored run rows from a JSON array file or newline-delimited JSONL file."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        if text.startswith("["):
            data = json.loads(text)
            if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
                raise SystemExit(f"--rows: expected a JSON array of row objects in {path}")
            return data
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except ValueError as exc:
        raise SystemExit(f"--rows: invalid JSON in {path}: {exc}") from exc
    if not all(isinstance(r, dict) for r in rows):
        raise SystemExit(f"--rows: expected JSON objects in {path}")
    return rows


def _row_version(row: dict) -> str | None:
    """Extract the corpus version signal from one row, rejecting unknown or conflicting metadata."""
    explicit = row.get("corpus_version")
    if explicit is not None and explicit not in CORPUS_VERSIONS:
        raise ValueError(f"unknown corpus_version in rows: {explicit!r}")
    case_id = str(row.get("case") or "")
    if case_id.startswith("v2-"):
        inferred = "v2"
    elif case_id and not case_id.startswith("hist-"):
        inferred = "v1"
    else:
        inferred = None
    if explicit is not None and inferred is not None and explicit != inferred:
        raise ValueError(f"conflicting row metadata: corpus_version={explicit!r}, case={case_id!r}")
    return explicit or inferred


def infer_corpus_version(rows: Sequence[dict]) -> str:
    """Infer `v1` or `v2` from stored rows, raising ValueError on mixed or conflicting versions."""
    versions = {ver for row in rows if (ver := _row_version(row)) is not None}
    if len(versions) > 1:
        raise ValueError("mixed corpus versions in rows (v1 and v2); pass --corpus-version explicitly")
    return next(iter(versions), "v1")


def resolve_rows_version(rows: Sequence[dict], explicit_version: str | None = None) -> str:
    """Resolve the policy version for `--rows`, inferring from rows unless explicitly forced."""
    if explicit_version is not None:
        if explicit_version not in CORPUS_VERSIONS:
            raise ValueError(f"unknown corpus version: {explicit_version!r}")
        return explicit_version
    return infer_corpus_version(rows)


def _transport_error_count(rows: Sequence[dict]) -> int:
    """Count rows that failed with a transport or HTTP error (`status == 'error'`)."""
    return sum(1 for r in rows if r.get("status") == "error")


def report(rows: list[dict], chain_out: str = "", policy: str = "v1") -> str:
    """The per-model table, then the recommended chain derived from it.

    With `chain_out`, the chain is also written there as JSON for a reviewer's
    configuration; no file is written when no chain qualifies or when any row
    ended with `status == "error"`.
    """
    summary = summarize(rows)
    transport_errors = _transport_error_count(rows)
    if chain_out and transport_errors > 0:
        print(
            f"ERROR: refusing to write --chain-out {chain_out}: {transport_errors} transport error(s) occurred",
            file=sys.stderr,
        )
    try:
        rec = rq_recommend.recommend(summary, free_models([s["model"] for s in summary]), policy=policy)
    except rq_recommend.NoChain as exc:
        return render(summary) + "\n" + f"no recommendation: {exc}\n"
    if chain_out and transport_errors == 0:
        Path(chain_out).write_text(json.dumps({"chain": chain_spec(rec)}, indent=1) + "\n")
    return render(summary) + "\n" + rq_recommend.render(rec, summary)


def _format_labeled_prompt(row: dict) -> str:
    """Format one labeled review-comment case for verdict triage without leaking ground truth."""
    return (
        f"Change kind: {row['change_kind']}\n"
        f"Intent: {row['intent']}\n"
        f"Review comment: {row['review_comment']}\n\n"
        f"Diff:\n{row['diff']}"
    )


def estimate_labeled_plan_share(
    models: list[str], reps: int, labeled_rows: Sequence[dict], out_tokens: int = 200
) -> tuple[float, float]:
    """Estimate (list-price dollars, plan allowance share) for the labeled review-comment slice."""
    dollars = share = 0.0
    for name in models:
        _model, _extra, p_in, p_out, limit = MODELS[name]
        for item in labeled_rows:
            prompt = _format_labeled_prompt(item)
            cost = (len(prompt) / rq_corpus.CHARS_PER_TOKEN * p_in + out_tokens * p_out) / 1e6 * reps
            dollars += cost
            share += cost / limit if limit else 0.0
    return dollars, share


async def run_labeled(
    models: list[str],
    reps: int,
    concurrency: int,
    key: str,
    labeled_rows: Sequence[dict],
    system: str = LABELED_SYSTEM,
) -> list[dict]:
    """Evaluate models on verified labeled review-comment rows and grade verdicts with rq_labeled_grade."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    sem = asyncio.Semaphore(concurrency)

    async def one(name: str, item: dict, rep: int) -> dict:
        model, extra, p_in, p_out, _limit = MODELS[name]
        prompt = _format_labeled_prompt(item)
        async with sem:
            out = await call(client, key, model, extra, prompt, system)
        g = rq_labeled_grade.grade_verdict(
            out.get("text"),
            expected=item["judgment"],
            failure=out.get("failure"),
        )
        cost = ((out.get("in_tok") or 0) * p_in + (out.get("out_tok") or 0) * p_out) / 1e6
        return {
            "model": name,
            "row_id": item["row_id"],
            "change_kind": item["change_kind"],
            "rep": rep,
            "status": g.status,
            "expected": g.expected,
            "predicted": g.predicted,
            "correct": g.correct,
            "seconds": out["seconds"],
            "in_tok": out.get("in_tok"),
            "out_tok": out.get("out_tok"),
            "cost": cost,
            "detail": out.get("detail"),
        }

    async with httpx.AsyncClient(timeout=TIMEOUT_S + 5) as client:
        rows = await asyncio.gather(
            *(one(m, item, r) for m in models for item in labeled_rows for r in range(reps))
        )
    return list(rows)


def _fmt_opt_pct(value: float | None) -> str:
    """Format an optional rate as a whole-number percentage, or '-' when undefined."""
    return "-" if value is None else f"{value:.0%}"


def render_labeled_report(labeled_results: list[dict], *, label_source: str = "") -> str:
    """Render a separate Markdown section with overall and per-kind labeled-comment metrics."""
    models = sorted({str(r["model"]) for r in labeled_results})
    overall_lines = [
        "| model | n | evaluated | accuracy | precision | recall | bad_json | timeout | transport_error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    kind_lines = [
        "| model | change_kind | n | evaluated | accuracy | precision | recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in models:
        sub = [r for r in labeled_results if r["model"] == name]
        scored = rq_labeled_grade.score_rows(sub)
        ov = scored.overall
        overall_lines.append(
            f"| {name} | {ov.total} | {ov.evaluated} | {_fmt_opt_pct(ov.accuracy)} | "
            f"{_fmt_opt_pct(ov.precision)} | {_fmt_opt_pct(ov.recall)} | "
            f"{ov.bad_json} | {ov.timeouts} | {ov.errors} |"
        )
        for kind, metrics in scored.by_kind.items():
            kind_lines.append(
                f"| {name} | {kind} | {metrics.total} | {metrics.evaluated} | "
                f"{_fmt_opt_pct(metrics.accuracy)} | {_fmt_opt_pct(metrics.precision)} | "
                f"{_fmt_opt_pct(metrics.recall)} |"
            )

    header = ["## Labeled review comments"]
    if label_source:
        header.append(f"label_source: `{label_source}`")
    return "\n".join([*header, "", *overall_lines, "", "### Per change_kind", "", *kind_lines, ""])


def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument(
        "--max-plan-share",
        type=float,
        default=0.05,
        help="refuse a run expected to use more than this share of the plan allowance (5-hour cap is 0.20)",
    )
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--base-url",
        default="",
        help="OpenAI-compatible chat-completions URL for a self-hosted endpoint (e.g. a GPU gateway); "
        "with --models naming the served model ids. Such models are free, so no plan-share check applies.",
    )
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S, help="hard per-call deadline in seconds")
    ap.add_argument(
        "--corpus-version",
        choices=CORPUS_VERSIONS,
        default=None,
        help="corpus, grading, and recommendation version (default: v1; inferred from rows in --rows mode unless set)",
    )
    ap.add_argument(
        "--sizes", default=",".join(rq_corpus.SIZES), help="comma list of corpus sizes to run (10k,40k)"
    )
    ap.add_argument(
        "--historical",
        action="store_true",
        help="also run the real pull requests of suites/pr_review/cases.json (diffs read with gh)",
    )
    ap.add_argument(
        "--labeled-comments",
        action="store_true",
        help="also evaluate models on suites/review_quality/labeled_review_comments.json after verifying its metadata digest",
    )
    ap.add_argument(
        "--gh-workers",
        type=int,
        default=gh_client.DEFAULT_WORKERS,
        help="concurrent GitHub reads in --historical mode (default %(default)s)",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass GitHub disk cache reads and refresh cached entries",
    )
    ap.add_argument(
        "--price",
        action="append",
        default=[],
        help="NAME=IN,OUT,LIMIT list prices for a model whose price is not recorded here",
    )
    ap.add_argument("--rows", default="", help="re-summarize a stored rows.json instead of calling models")
    ap.add_argument(
        "--chain-out",
        default="",
        help="also write the recommended chain (wire model ids and request extras, primary first) as JSON",
    )
    ap.add_argument(
        "--warmup", action="store_true", help="send one unscored call per model first (cold model loads)"
    )
    ap.add_argument(
        "--system-file",
        default="",
        help="use this file as the system prompt (e.g. a reviewer's real prompt, kept out of this repo)",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="JSONL checkpoint file for resuming interrupted runs",
    )
    args = ap.parse_args()
    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.gh_workers < 1:
        ap.error("--gh-workers must be >= 1")
    return args


def _check_plan(
    names: list[str],
    reps: int,
    cases: list[rq_corpus.Case],
    max_share: float,
    labeled_rows: Sequence[dict] = (),
) -> None:
    missing = unpriced(names)
    if missing:
        raise SystemExit(
            f"refusing: no list price recorded for {', '.join(missing)}; pass --price NAME=IN,OUT,LIMIT"
        )
    dollars, share = estimate_plan_share(names, reps, cases)
    if labeled_rows:
        labeled_dollars, labeled_share = estimate_labeled_plan_share(names, reps, labeled_rows)
        dollars += labeled_dollars
        share += labeled_share
    print(f"planned: ~${dollars:.2f} list price, ~{share:.1%} of the plan allowance (5-hour cap 20%)")
    if share > max_share:
        raise SystemExit(
            f"refusing: {share:.1%} exceeds --max-plan-share {max_share:.0%}; use fewer models/reps or a key that no live reviewer shares"
        )


def _write_run_outputs(
    out_dir: str,
    rows: list[dict],
    text: str,
    labeled_results: list[dict] | None = None,
) -> None:
    """Write run artifacts (`rows.json`, `summary.md`, and optional `labeled_rows.json`)."""
    if not out_dir:
        return
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "rows.json").write_text(json.dumps(rows, indent=1))
    (target / "summary.md").write_text(text)
    if labeled_results is not None:
        (target / "labeled_rows.json").write_text(json.dumps(labeled_results, indent=1))


def main() -> int:
    global URL, TIMEOUT_S
    args = _args()
    if args.rows:
        rows = load_rows(Path(args.rows))
        try:
            policy = resolve_rows_version(rows, args.corpus_version)
        except ValueError as exc:
            raise SystemExit(f"--rows: {exc}") from exc
        print(report(rows, args.chain_out, policy=policy))
        return 1 if _transport_error_count(rows) > 0 else 0
    corpus_version = args.corpus_version or "v1"
    TIMEOUT_S = args.timeout
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.base_url:
        validate_http_url(args.base_url)
        URL = args.base_url
        for served in names:
            MODELS.setdefault(served, (served, {}, 0.0, 0.0, None))
    apply_prices(args.price)
    key = os.environ.get("OPENCODE_GO_API_KEY", "") if args.base_url else os.environ["OPENCODE_GO_API_KEY"]
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    cases = load_corpus(corpus_version, sizes)
    if args.historical:
        cases += rq_history.load_cases(gh_workers=args.gh_workers, no_cache=args.no_cache)
    labeled_cases: list[dict] = []
    labeled_meta: dict = {}
    if args.labeled_comments:
        labeled_cases, labeled_meta = rq_labeled_grade.load_verified_corpus()
    if labeled_cases:
        _check_plan(names, args.reps, cases, args.max_plan_share, labeled_cases)
    else:
        _check_plan(names, args.reps, cases, args.max_plan_share)
    system = Path(args.system_file).read_text() if args.system_file else SYSTEM
    rows = asyncio.run(
        run(
            names,
            args.reps,
            args.concurrency,
            key,
            cases,
            system,
            warmup=args.warmup,
            corpus_version=corpus_version,
            checkpoint=args.checkpoint,
        )
    )
    text = report(rows, args.chain_out, policy=corpus_version)
    labeled_results: list[dict] | None = None
    if args.labeled_comments:
        labeled_results = asyncio.run(run_labeled(names, args.reps, args.concurrency, key, labeled_cases))
        text += "\n" + render_labeled_report(
            labeled_results,
            label_source=str(labeled_meta.get("label_source") or ""),
        )
    print(text)
    _write_run_outputs(args.out, rows, text, labeled_results=labeled_results)
    errors = _transport_error_count(rows) + _transport_error_count(labeled_results or [])
    return 1 if errors > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
