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
import contextlib
import hashlib
import io
import json
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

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

_TOOLS_DIR = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import exec_pool  # noqa: E402
from checkpoint import RunCheckpoint  # noqa: E402
from http_client import validate_http_url  # noqa: E402

ALL_CONTRACTS: tuple[str, ...] = ("json_object", "tool_calling", "vision", "context")
_CONTEXT_SENTINEL = "SPARK-CTX-7F3A9C2E"
_DEFAULT_TRIALS = 3
_DEFAULT_CONTEXT_TOKENS = 24576
_DEFAULT_DECODE_SAMPLES = 3
_DEFAULT_WORKERS = 1
_PROPAGATED_4XX_STATUS_CODES = frozenset({401, 403, 408, 429})
_HTTP_BODY_SNIPPET_LIMIT = 160


@dataclass(frozen=True)
class _JsonObjectCase:
    prompt: str
    required_keys: Mapping[str, type | tuple[type, ...]]
    min_list_items: Mapping[str, int] | None = None


@dataclass(frozen=True)
class _ToolCallingCase:
    prompt: str
    expected_name: str
    required_args: tuple[str, ...]
    arg_types: Mapping[str, type | tuple[type, ...]] | None = None
    expected_args: Mapping[str, object] | None = None
    item_schemas: Mapping[str, Mapping[str, type | tuple[type, ...]]] | None = None


_JSON_OBJECT_CASES: tuple[_JsonObjectCase, ...] = (
    _JsonObjectCase(
        prompt=(
            "Review this Python snippet and return JSON only with shape "
            '{"findings": [{"severity": "high", "message": "..."}]}. '
            "Snippet:\n"
            'def load_user(conn, name):\n    return conn.execute("SELECT * FROM users WHERE name = \'" + name + "\'")\n'
        ),
        required_keys={"findings": list},
        min_list_items={"findings": 1},
    ),
    _JsonObjectCase(
        prompt=(
            "Review this clean Python helper and return JSON only with shape "
            '{"findings": []}. If there are no defects, return an empty findings list.\n'
            "Snippet:\n"
            "def add(a: int, b: int) -> int:\n    return a + b\n"
        ),
        required_keys={"findings": list},
        min_list_items=None,
    ),
    _JsonObjectCase(
        prompt=(
            "Review this Python snippet for bugs and return JSON only with shape "
            '{"findings": [{"severity": "medium", "message": "..."}]}. '
            "Snippet:\n"
            "def average(values: list[float]) -> float:\n    return sum(values) / len(values)\n"
        ),
        required_keys={"findings": list},
        min_list_items={"findings": 1},
    ),
)

_TOOL_READ_FILE = {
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

_TOOL_WRITE_TODOS = {
    "type": "function",
    "function": {
        "name": "write_todos",
        "description": "Record a list of structured todo items",
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "title": {"type": "string"},
                            "done": {"type": "boolean"},
                        },
                        "required": ["id", "title", "done"],
                    },
                }
            },
            "required": ["todos"],
        },
    },
}

_TOOL_SEARCH_FILES = {
    "type": "function",
    "function": {
        "name": "search_files",
        "description": "Search workspace files for a pattern",
        "parameters": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    },
}

_TOOLS: tuple[dict, ...] = (_TOOL_READ_FILE, _TOOL_WRITE_TODOS, _TOOL_SEARCH_FILES)

_TOOL_CALLING_CASES: tuple[_ToolCallingCase, ...] = (
    _ToolCallingCase(
        prompt="Read the file /etc/hostname using the read_file tool.",
        expected_name="read_file",
        required_args=("path",),
        arg_types={"path": str},
        expected_args={"path": "/etc/hostname"},
    ),
    _ToolCallingCase(
        prompt=(
            "Record two todo items using the write_todos tool: "
            'id "t1" title "Check logs" done false, and id "t2" title "Run tests" done true.'
        ),
        expected_name="write_todos",
        required_args=("todos",),
        arg_types={"todos": list},
        item_schemas={"todos": {"id": str, "title": str, "done": bool}},
    ),
    _ToolCallingCase(
        prompt='Search the workspace for the pattern "TODO" using the search_files tool.',
        expected_name="search_files",
        required_args=("pattern",),
        arg_types={"pattern": str},
        expected_args={"pattern": "TODO"},
    ),
)

_VISION_CASES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("red", (255, 0, 0)),
    ("blue", (0, 0, 255)),
    ("green", (0, 255, 0)),
)

_CONTEXT_SEED_CASES: tuple[tuple[str, str], ...] = (
    (_CONTEXT_SENTINEL, "early"),
    ("SPARK-CTX-4B91D0A6", "middle"),
    ("SPARK-CTX-E2C85F13", "late"),
)

_CONTEXT_POSITIONS: tuple[str, ...] = ("early", "middle", "late")

_DECODE_PROMPTS: tuple[str, ...] = (
    "Write a Python function that reverses a linked list. Explain each step.",
    "Write a Python function that merges two sorted lists without using sorted(). Explain each step.",
    "Write a Python function that validates balanced brackets in a string. Explain each step.",
)


def _sampling_params(seed: int | None) -> dict[str, int | float]:
    params: dict[str, int | float] = {"temperature": 0}
    if seed is not None:
        params["seed"] = seed
    return params


def _context_case_for_trial(trial_idx: int) -> tuple[str, str]:
    """Return a deterministic (sentinel, position) pair for a context trial."""
    if trial_idx < len(_CONTEXT_SEED_CASES):
        return _CONTEXT_SEED_CASES[trial_idx]
    digest = hashlib.sha256(f"spark-ctx-trial-{trial_idx}".encode()).hexdigest()[:8].upper()
    return f"SPARK-CTX-{digest}", _CONTEXT_POSITIONS[trial_idx % len(_CONTEXT_POSITIONS)]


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
    # Enforce http(s) with valid host and port on caller-supplied --url so a
    # stray argument cannot reach non-HTTP transports.
    validate_http_url(url)
    if client is not None:
        response = client.post(url, json=body, timeout=timeout)
        response.raise_for_status()
        return response.json()
    with httpx.Client() as temp_client:
        response = temp_client.post(url, json=body, timeout=timeout)
        response.raise_for_status()
        return response.json()


def _solid_png_data_uri(rgb: tuple[int, int, int]) -> str:
    """A solid-color PNG, generated rather than committed.

    Generated so the vision probe cannot silently rot into testing a
    corrupted blob: an earlier hand-typed PNG here produced
    "Failed to load image", which reads exactly like a model that cannot
    see rather than a bad fixture.
    """
    from PIL import Image

    img = Image.new("RGB", (64, 64), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _red_png_data_uri() -> str:
    """Solid red PNG helper kept for backwards compatibility."""
    return _solid_png_data_uri((255, 0, 0))


def _build_context_prompt(
    context_tokens: int,
    sentinel: str = _CONTEXT_SENTINEL,
    position: str = "middle",
) -> str:
    """Build a deterministic long prompt (~context_tokens) with a positioned sentinel."""
    # Each filler line is ~60 chars (~15 tokens at ~4 chars/token).
    line_tokens = 15
    filler_lines = max(2, context_tokens // line_tokens)
    if position == "early":
        insert_at = max(1, filler_lines // 6)
    elif position == "late":
        insert_at = min(filler_lines - 1, max(1, (filler_lines * 5) // 6))
    else:
        insert_at = filler_lines // 2
    lines = [
        "Read the following log archive carefully and locate the sentinel token.",
        *(
            f"Record {i:05d}: routine archival filler text for context verification."
            for i in range(insert_at)
        ),
        f"IMPORTANT SENTINEL TOKEN: {sentinel}",
        *(
            f"Record {i:05d}: routine archival filler text for context verification."
            for i in range(insert_at, filler_lines)
        ),
        "Reply with ONLY the exact sentinel token from the text above, with no extra text.",
    ]
    return "\n".join(lines)


def _response_body_snippet(response: httpx.Response, limit: int = _HTTP_BODY_SNIPPET_LIMIT) -> str:
    """Return a bounded single-line excerpt of an HTTP error response body."""
    try:
        text = response.text
    except Exception:
        return ""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _run_contract_call(name: str, fn: Callable[[], Verdict]) -> Verdict:
    """Execute one contract call, recording genuine 4xx capability refusals as held=False.

    Authentication/authorization errors (401, 403), transient HTTP errors
    (408, 429, 5xx), and transport/host errors propagate so an unreachable,
    misconfigured, or crashing endpoint is not misrecorded as a model refusal.
    """
    try:
        return fn()
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        if not (400 <= code < 500) or code in _PROPAGATED_4XX_STATUS_CODES:
            raise
        snippet = _response_body_snippet(e.response)
        if snippet:
            return Verdict(name, False, f"{type(e).__name__} ({code}): {snippet}")
        return Verdict(name, False, f"{type(e).__name__} ({code}): {str(e)[:70]}")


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


def _call_json_object(
    chat: str,
    model: str,
    trial_idx: int,
    client: httpx.Client,
    *,
    seed: int | None = None,
) -> Verdict:
    case = _JSON_OBJECT_CASES[trial_idx % len(_JSON_OBJECT_CASES)]
    return holds_json_object(
        _post(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": case.prompt}],
                "max_tokens": 2000,
                "response_format": {"type": "json_object"},
                **_sampling_params(seed),
            },
            client=client,
        ),
        required_keys=case.required_keys,
        min_list_items=case.min_list_items,
    )


def _call_tool_calling(
    chat: str,
    model: str,
    trial_idx: int,
    client: httpx.Client,
    *,
    seed: int | None = None,
) -> Verdict:
    case = _TOOL_CALLING_CASES[trial_idx % len(_TOOL_CALLING_CASES)]
    return holds_tool_calling(
        _post(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": case.prompt}],
                "tools": list(_TOOLS),
                "max_tokens": 2000,
                **_sampling_params(seed),
            },
            client=client,
        ),
        expected_name=case.expected_name,
        required_args=case.required_args,
        arg_types=case.arg_types,
        expected_args=case.expected_args,
        item_schemas=case.item_schemas,
    )


def _call_vision(
    chat: str,
    model: str,
    color_name: str,
    png_uri: str,
    client: httpx.Client,
    *,
    seed: int | None = None,
) -> Verdict:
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
                            {"type": "image_url", "image_url": {"url": png_uri}},
                        ],
                    }
                ],
                "max_tokens": 2000,
                **_sampling_params(seed),
            },
            client=client,
        ),
        color_name,
    )


def _call_context(
    chat: str,
    model: str,
    context_prompt: str,
    sentinel: str,
    client: httpx.Client,
    *,
    seed: int | None = None,
) -> Verdict:
    return holds_context(
        _post(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": context_prompt}],
                "max_tokens": 2000,
                **_sampling_params(seed),
            },
            client=client,
        ),
        sentinel,
    )


def _trial_checkpoint_key(name: str, trial_idx: int) -> str:
    """Return the deterministic checkpoint key for a ``(contract, trial_idx)`` pair."""
    return f"{name}:{trial_idx}"


def _load_cached_trial(ckpt: RunCheckpoint | None, name: str, trial_idx: int) -> tuple[Verdict, float] | None:
    """Load a completed trial verdict and elapsed duration from ``ckpt`` if present."""
    if ckpt is None:
        return None
    cached = ckpt.get(_trial_checkpoint_key(name, trial_idx))
    if not isinstance(cached, dict):
        return None
    if (
        cached.get("name") == name
        and isinstance(cached.get("held"), bool)
        and isinstance(cached.get("detail"), str)
        and isinstance(cached.get("elapsed"), (int, float))
    ):
        return Verdict(name, cached["held"], cached["detail"]), float(cached["elapsed"])
    return None


def _record_trial(
    ckpt: RunCheckpoint | None, name: str, trial_idx: int, verdict: Verdict, elapsed: float
) -> None:
    """Durably persist a completed trial verdict and elapsed duration to ``ckpt``."""
    if ckpt is None:
        return
    ckpt.record(
        _trial_checkpoint_key(name, trial_idx),
        {"name": verdict.name, "held": verdict.held, "detail": verdict.detail, "elapsed": elapsed},
    )


def _run_contract_trials(
    name: str,
    call_fn: Callable[[int], Verdict],
    trials: int,
    fail_fast: bool,
    *,
    workers: int = _DEFAULT_WORKERS,
    ckpt: RunCheckpoint | None = None,
) -> tuple[list[Verdict], float]:
    def _run_one(trial_idx: int) -> tuple[Verdict, float]:
        cached = _load_cached_trial(ckpt, name, trial_idx)
        if cached is not None:
            return cached
        t = time.monotonic()
        verdict = _run_contract_call(name, lambda idx=trial_idx: call_fn(idx))
        elapsed = time.monotonic() - t
        _record_trial(ckpt, name, trial_idx, verdict, elapsed)
        return verdict, elapsed

    should_stop = (lambda pair: not pair[0].held) if fail_fast else None
    pairs = exec_pool.map_bounded(
        range(trials),
        _run_one,
        max_workers=workers,
        fail_fast=True,
        should_stop=should_stop,
    )
    verdicts = [verdict for verdict, _ in pairs]
    elapsed_total = sum(elapsed for _, elapsed in pairs)
    return verdicts, elapsed_total


def _measure_decode(
    chat: str,
    model: str,
    client: httpx.Client,
    *,
    samples: int = _DEFAULT_DECODE_SAMPLES,
    seed: int | None = None,
) -> tuple[float | None, int]:
    """Measure median decode throughput across multiple deterministic prompts."""
    rates: list[float] = []
    token_counts: list[int] = []
    for sample_idx in range(samples):
        prompt = _DECODE_PROMPTS[sample_idx % len(_DECODE_PROMPTS)]
        t = time.monotonic()
        body = _post(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 600,
                **_sampling_params(seed),
            },
            client=client,
        )
        elapsed = time.monotonic() - t
        out_tokens = (body.get("usage") or {}).get("completion_tokens") or 0
        token_counts.append(out_tokens)
        if elapsed > 0 and out_tokens > 0:
            rates.append(out_tokens / elapsed)
    decode_tok_s = round(statistics.median(rates), 1) if rates else None
    median_tokens = int(round(statistics.median(token_counts))) if token_counts else 0
    return decode_tok_s, median_tokens


def _make_contract_callable(
    name: str,
    chat: str,
    model: str,
    trials: int,
    context_tokens: int,
    client: httpx.Client,
    *,
    seed: int | None = None,
) -> Callable[[int], Verdict]:
    if name == "json_object":
        return lambda trial_idx: _call_json_object(chat, model, trial_idx, client, seed=seed)
    if name == "tool_calling":
        return lambda trial_idx: _call_tool_calling(chat, model, trial_idx, client, seed=seed)
    if name == "vision":
        # Built OUTSIDE _run_contract_call on purpose: a probe host without
        # Pillow must abort the probe, not record "vision: held=False" against
        # the model. The except only exists for the SERVER refusing the image.
        needed = min(trials, len(_VISION_CASES))
        fixtures = [(color_name, _solid_png_data_uri(rgb)) for color_name, rgb in _VISION_CASES[:needed]]
        return lambda trial_idx: _call_vision(
            chat,
            model,
            fixtures[trial_idx % len(fixtures)][0],
            fixtures[trial_idx % len(fixtures)][1],
            client,
            seed=seed,
        )

    def _run_context_trial(trial_idx: int) -> Verdict:
        sentinel, position = _context_case_for_trial(trial_idx)
        context_prompt = _build_context_prompt(context_tokens, sentinel=sentinel, position=position)
        return _call_context(chat, model, context_prompt, sentinel, client, seed=seed)

    return _run_context_trial


def _run_contracts_concurrent(
    selected: Sequence[str],
    chat: str,
    model: str,
    trials: int,
    context_tokens: int,
    client: httpx.Client,
    *,
    seed: int | None,
    workers: int,
    ckpt: RunCheckpoint | None = None,
) -> tuple[list[Verdict], dict[str, float | int | None]]:
    """Run all (contract, trial) pairs with bounded concurrency in canonical order."""
    callables = {
        name: _make_contract_callable(name, chat, model, trials, context_tokens, client, seed=seed)
        for name in selected
        if any(_load_cached_trial(ckpt, name, idx) is None for idx in range(trials))
    }
    tasks = [(name, trial_idx) for name in selected for trial_idx in range(trials)]

    def _run_task(task: tuple[str, int]) -> tuple[str, Verdict, float]:
        name, trial_idx = task
        cached = _load_cached_trial(ckpt, name, trial_idx)
        if cached is not None:
            return name, cached[0], cached[1]
        t = time.monotonic()
        verdict = _run_contract_call(name, lambda fn=callables[name], idx=trial_idx: fn(idx))
        elapsed = time.monotonic() - t
        _record_trial(ckpt, name, trial_idx, verdict, elapsed)
        return name, verdict, elapsed

    outcomes = exec_pool.map_bounded(tasks, _run_task, max_workers=workers, fail_fast=True)
    grouped: dict[str, list[tuple[Verdict, float]]] = {name: [] for name in selected}
    for name, verdict, elapsed in outcomes:
        grouped[name].append((verdict, elapsed))
    results: list[Verdict] = []
    timings: dict[str, float | int | None] = {}
    for name in selected:
        verdicts = [v for v, _ in grouped[name]]
        elapsed_total = sum(el for _, el in grouped[name])
        results.append(_aggregate_trials(name, verdicts))
        timings[f"{name}_s"] = round(elapsed_total / len(verdicts), 2)
    return results, timings


def probe(
    base_url: str,
    model: str,
    *,
    trials: int = _DEFAULT_TRIALS,
    context_tokens: int = _DEFAULT_CONTEXT_TOKENS,
    fail_fast: bool = True,
    contracts: Sequence[str] | None = None,
    seed: int | None = None,
    workers: int = _DEFAULT_WORKERS,
    checkpoint: Path | str | None = None,
) -> dict:
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if context_tokens < 1:
        raise ValueError(f"context_tokens must be >= 1, got {context_tokens}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    selected = _resolve_contracts(contracts)
    validate_http_url(base_url)

    chat = f"{base_url.rstrip('/')}/v1/chat/completions"
    results: list[Verdict] = []
    timings: dict[str, float | int | None] = {}
    any_failed = False
    checkpoint_metadata = {
        "suite": "spark_serving",
        "contract_version": CONTRACT_VERSION,
        "model": model,
        "url": base_url,
        "trials": trials,
        "context_tokens": context_tokens,
        "seed": seed,
        "contracts": list(selected),
    }

    with contextlib.ExitStack() as stack:
        client = stack.enter_context(httpx.Client())
        ckpt = (
            stack.enter_context(RunCheckpoint(checkpoint, metadata=checkpoint_metadata))
            if checkpoint is not None
            else None
        )
        if not fail_fast and workers > 1:
            results, timings = _run_contracts_concurrent(
                selected,
                chat,
                model,
                trials,
                context_tokens,
                client,
                seed=seed,
                workers=workers,
                ckpt=ckpt,
            )
            any_failed = any(not verdict.held for verdict in results)
        else:
            for name in selected:
                needs_live = any(_load_cached_trial(ckpt, name, idx) is None for idx in range(trials))
                call_fn = (
                    _make_contract_callable(
                        name,
                        chat,
                        model,
                        trials,
                        context_tokens,
                        client,
                        seed=seed,
                    )
                    if needs_live
                    else (lambda _idx, _name=name: Verdict(_name, False, "unexpected uncached trial"))
                )
                verdicts, elapsed_total = _run_contract_trials(
                    name, call_fn, trials, fail_fast, workers=workers, ckpt=ckpt
                )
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
            decode_tok_s, decode_tokens = _measure_decode(chat, model, client, seed=seed)
            timings["decode_tok_s"] = decode_tok_s
            timings["decode_tokens"] = decode_tokens

    full_suite_ran = len(selected) == len(ALL_CONTRACTS) and len(results) == len(ALL_CONTRACTS)
    return {
        "contract_version": CONTRACT_VERSION,
        "model": model,
        "url": base_url,
        "trials": trials,
        "context_tokens": context_tokens,
        "seed": seed,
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
        "--seed",
        type=int,
        default=None,
        help="Optional integer seed attached to every contract and decode request.",
    )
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
    ap.add_argument(
        "--workers",
        type=int,
        default=_DEFAULT_WORKERS,
        help="Maximum concurrent contract/trial requests (default: 1).",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="JSONL checkpoint file for resuming interrupted contract/trial runs.",
    )
    args = ap.parse_args(argv)
    if args.trials < 1:
        ap.error("--trials must be >= 1")
    if args.context_tokens < 1:
        ap.error("--context-tokens must be >= 1")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    selected_contracts: tuple[str, ...] | None = None
    if args.contracts is not None:
        try:
            selected_contracts = _parse_contracts_arg(args.contracts)
        except ValueError as e:
            ap.error(str(e))
    probe_kwargs: dict[str, object] = {
        "trials": args.trials,
        "context_tokens": args.context_tokens,
        "fail_fast": args.fail_fast,
        "contracts": selected_contracts,
        "seed": args.seed,
    }
    if args.workers != _DEFAULT_WORKERS:
        probe_kwargs["workers"] = args.workers
    if args.checkpoint is not None:
        probe_kwargs["checkpoint"] = args.checkpoint
    print(json.dumps(probe(args.url, args.model, **probe_kwargs), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
