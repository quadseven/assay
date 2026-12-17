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
import difflib
import hashlib
import io
import json
import statistics
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

import corpus_freeze  # noqa: E402
import exec_pool  # noqa: E402
from checkpoint import RunCheckpoint  # noqa: E402
from http_client import validate_http_url  # noqa: E402
from provenance import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DecodingConfig,
    add_decoding_args,
    build_provenance,
    call_with_decoding_fallback,
    decoding_config_from_args,
    degrade_decoding_config,
    make_decoding_config,
    sha256_json,
)

ALL_CONTRACTS: tuple[str, ...] = ("json_object", "tool_calling", "vision", "context")
_CONTEXT_SENTINEL = "SPARK-CTX-7F3A9C2E"
_DEFAULT_TRIALS = 3
_DEFAULT_CONTEXT_TOKENS = 24576
_DEFAULT_DECODE_SAMPLES = 3
_DEFAULT_WORKERS = 1
_PROPAGATED_4XX_STATUS_CODES = frozenset({401, 403, 408, 429})
_HTTP_BODY_SNIPPET_LIMIT = 160
_EVIDENCE_SCHEMA_VERSION = 1

_TYPE_NAME_MAP: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
}
_TYPE_TO_NAME: dict[type, str] = {tp: name for name, tp in _TYPE_NAME_MAP.items()}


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


def _prompt_sha256(selected: Sequence[str], context_tokens: int) -> str:
    """Return a deterministic SHA-256 digest of the probe prompts and tool schemas."""
    return sha256_json(
        {
            "contract_version": CONTRACT_VERSION,
            "selected_contracts": list(selected),
            "context_tokens": context_tokens,
            "json_object_prompts": [case.prompt for case in _JSON_OBJECT_CASES],
            "tool_calling_prompts": [case.prompt for case in _TOOL_CALLING_CASES],
            "tools": list(_TOOLS),
            "vision_cases": [[name, list(rgb)] for name, rgb in _VISION_CASES],
            "context_seed_cases": [[sentinel, pos] for sentinel, pos in _CONTEXT_SEED_CASES],
            "decode_prompts": list(_DECODE_PROMPTS),
        }
    )


def _post_with_decoding(
    chat: str,
    payload: Mapping[str, Any],
    client: httpx.Client,
    *,
    decoding: _DecodingTracker | DecodingConfig | None = None,
    seed: int | None = DEFAULT_SEED,
) -> dict[str, Any]:
    """Send an OpenAI chat-completions request with decoding controls and provider fallback."""
    tracker = decoding if isinstance(decoding, _DecodingTracker) else None
    active = (
        tracker.current
        if tracker is not None
        else (
            decoding
            if isinstance(decoding, DecodingConfig)
            else make_decoding_config(seed=seed, allow_nondeterministic=seed is None)
        )
    )
    body, effective = call_with_decoding_fallback(
        lambda req: _post(chat, req, client=client),
        payload,
        active,
        api="openai",
    )
    if tracker is not None:
        tracker.update(effective)
    return body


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


def _compact_snippet(text: str, limit: int = _HTTP_BODY_SNIPPET_LIMIT) -> str:
    """Return a bounded single-line excerpt of a response body string."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _response_body_snippet(response: httpx.Response, limit: int = _HTTP_BODY_SNIPPET_LIMIT) -> str:
    """Return a bounded single-line excerpt of an HTTP error response body."""
    try:
        text = response.text
    except Exception:
        return ""
    return _compact_snippet(text, limit=limit)


def _serialize_type_spec(spec: type | tuple[type, ...]) -> str | list[str]:
    if isinstance(spec, tuple):
        return [_TYPE_TO_NAME[t] for t in spec]
    return _TYPE_TO_NAME[spec]


def _deserialize_type_spec(spec: object) -> type | tuple[type, ...]:
    if isinstance(spec, str):
        if spec not in _TYPE_NAME_MAP:
            raise ValueError(f"unknown type spec: {spec!r}")
        return _TYPE_NAME_MAP[spec]
    if isinstance(spec, list) and spec:
        types: list[type] = []
        for item in spec:
            if not isinstance(item, str) or item not in _TYPE_NAME_MAP:
                raise ValueError(f"unknown type spec element: {item!r}")
            types.append(_TYPE_NAME_MAP[item])
        return tuple(types)
    raise ValueError(f"invalid type spec: {spec!r}")


def _serialize_type_mapping(
    mapping: Mapping[str, type | tuple[type, ...]] | None,
) -> dict[str, str | list[str]] | None:
    if mapping is None:
        return None
    return {k: _serialize_type_spec(v) for k, v in mapping.items()}


def _deserialize_type_mapping(
    mapping: object,
) -> dict[str, type | tuple[type, ...]] | None:
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise ValueError(f"expected type mapping, got {type(mapping).__name__}")
    return {str(k): _deserialize_type_spec(v) for k, v in mapping.items()}


def _grade_http_error(
    name: str,
    status_code: int,
    raw_body: str | None,
    error_type: str,
    error_message: str,
) -> Verdict:
    """Purely grade a recorded 4xx capability refusal from its raw HTTP response."""
    snippet = _compact_snippet(raw_body) if raw_body else ""
    if snippet:
        return Verdict(name, False, f"{error_type} ({status_code}): {snippet}")
    return Verdict(name, False, f"{error_type} ({status_code}): {error_message[:70]}")


def _grade_trial_error(name: str, trial: Mapping[str, Any], error: object) -> Verdict:
    """Re-grade a persisted HTTP error trial record."""
    if not isinstance(error, Mapping):
        raise ValueError(f"invalid error record for {name!r}")
    status_code = error.get("status_code", trial.get("status_code"))
    if not isinstance(status_code, int):
        raise ValueError(f"missing integer status_code in error record for {name!r}")
    error_type = str(error.get("type") or "HTTPStatusError")
    error_message = str(error.get("message") or "")
    raw_body = trial.get("raw_body")
    if raw_body is not None and not isinstance(raw_body, str):
        raw_body = str(raw_body)
    return _grade_http_error(name, status_code, raw_body, error_type, error_message)


def _grade_json_object_evidence(body: dict[str, Any], grade_params: Mapping[str, Any]) -> Verdict:
    """Re-grade a persisted `json_object` trial."""
    required_keys = _deserialize_type_mapping(grade_params.get("required_keys"))
    min_list_items = grade_params.get("min_list_items")
    if min_list_items is not None and not isinstance(min_list_items, Mapping):
        raise ValueError("min_list_items must be a mapping or None")
    return holds_json_object(body, required_keys=required_keys, min_list_items=min_list_items)


def _deserialize_item_schemas(
    raw_item_schemas: object,
) -> dict[str, dict[str, type | tuple[type, ...]]] | None:
    """Deserialize persisted `item_schemas` mapping for `tool_calling` re-grading."""
    if raw_item_schemas is None:
        return None
    if not isinstance(raw_item_schemas, Mapping):
        raise ValueError("item_schemas must be a mapping or None")
    item_schemas: dict[str, dict[str, type | tuple[type, ...]]] = {}
    for key, schema in raw_item_schemas.items():
        deserialized = _deserialize_type_mapping(schema)
        if deserialized is None:
            raise ValueError(f"item_schemas[{key!r}] must be a mapping")
        item_schemas[str(key)] = deserialized
    return item_schemas


def _grade_tool_calling_evidence(body: dict[str, Any], grade_params: Mapping[str, Any]) -> Verdict:
    """Re-grade a persisted `tool_calling` trial."""
    raw_required = grade_params.get("required_args", ())
    if not isinstance(raw_required, list | tuple):
        raise ValueError("required_args must be a sequence")
    expected_args = grade_params.get("expected_args")
    if expected_args is not None and not isinstance(expected_args, Mapping):
        raise ValueError("expected_args must be a mapping or None")
    return holds_tool_calling(
        body,
        expected_name=grade_params.get("expected_name"),
        required_args=tuple(raw_required),
        arg_types=_deserialize_type_mapping(grade_params.get("arg_types")),
        expected_args=expected_args,
        item_schemas=_deserialize_item_schemas(grade_params.get("item_schemas")),
    )


def _grade_trial_evidence(trial: Mapping[str, Any]) -> Verdict:
    """Purely re-grade a single persisted trial evidence record via ``contracts.py``."""
    name = trial.get("contract")
    if not isinstance(name, str) or name not in ALL_CONTRACTS:
        raise ValueError(f"unknown contract in trial evidence: {name!r}")

    error = trial.get("error")
    if error is not None:
        return _grade_trial_error(name, trial, error)

    body = trial.get("response_body")
    if not isinstance(body, dict):
        raise ValueError(f"missing response_body dict for {name!r} trial {trial.get('trial_idx')!r}")
    grade_params = trial.get("grade_params")
    if not isinstance(grade_params, Mapping):
        raise ValueError(f"missing grade_params mapping for {name!r} trial {trial.get('trial_idx')!r}")

    if name == "json_object":
        return _grade_json_object_evidence(body, grade_params)
    if name == "tool_calling":
        return _grade_tool_calling_evidence(body, grade_params)
    if name == "vision":
        expected_substring = grade_params.get("expected_substring")
        if not isinstance(expected_substring, str):
            raise ValueError("vision grade_params missing expected_substring")
        return holds_vision(body, expected_substring)

    expected_sentinel = grade_params.get("expected_sentinel")
    if not isinstance(expected_sentinel, str):
        raise ValueError("context grade_params missing expected_sentinel")
    return holds_context(body, expected_sentinel)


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


def _run_trial_with_evidence(
    name: str,
    trial_idx: int,
    fn: Callable[[], tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[Verdict, dict[str, Any]]:
    """Execute one trial, capturing complete raw response/error evidence and grading it."""
    try:
        body, grade_params = fn()
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        if not (400 <= code < 500) or code in _PROPAGATED_4XX_STATUS_CODES:
            raise
        try:
            raw_text = e.response.text
        except Exception:
            raw_text = ""
        parsed_err: dict[str, Any] | None = None
        if raw_text:
            try:
                maybe_json = json.loads(raw_text)
                if isinstance(maybe_json, dict):
                    parsed_err = maybe_json
            except json.JSONDecodeError:
                parsed_err = None
        evidence: dict[str, Any] = {
            "contract": name,
            "trial_idx": trial_idx,
            "status_code": code,
            "response_body": parsed_err,
            "raw_body": raw_text,
            "error": {
                "type": type(e).__name__,
                "status_code": code,
                "message": str(e),
            },
            "grade_params": None,
        }
        verdict = _grade_trial_evidence(evidence)
        return verdict, evidence

    evidence = {
        "contract": name,
        "trial_idx": trial_idx,
        "status_code": 200,
        "response_body": body,
        "raw_body": None,
        "error": None,
        "grade_params": grade_params,
    }
    verdict = _grade_trial_evidence(evidence)
    return verdict, evidence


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


def _fetch_json_object(
    chat: str,
    model: str,
    trial_idx: int,
    client: httpx.Client,
    *,
    seed: int | None = DEFAULT_SEED,
    decoding: _DecodingTracker | DecodingConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    case = _JSON_OBJECT_CASES[trial_idx % len(_JSON_OBJECT_CASES)]
    body = _post_with_decoding(
        chat,
        {
            "model": model,
            "messages": [{"role": "user", "content": case.prompt}],
            "max_tokens": 2000,
            "response_format": {"type": "json_object"},
        },
        client=client,
        decoding=decoding,
        seed=seed,
    )
    grade_params: dict[str, Any] = {
        "required_keys": _serialize_type_mapping(case.required_keys),
        "min_list_items": dict(case.min_list_items) if case.min_list_items is not None else None,
    }
    return body, grade_params


def _fetch_tool_calling(
    chat: str,
    model: str,
    trial_idx: int,
    client: httpx.Client,
    *,
    seed: int | None = DEFAULT_SEED,
    decoding: _DecodingTracker | DecodingConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    case = _TOOL_CALLING_CASES[trial_idx % len(_TOOL_CALLING_CASES)]
    body = _post_with_decoding(
        chat,
        {
            "model": model,
            "messages": [{"role": "user", "content": case.prompt}],
            "tools": list(_TOOLS),
            "max_tokens": 2000,
        },
        client=client,
        decoding=decoding,
        seed=seed,
    )
    grade_params: dict[str, Any] = {
        "expected_name": case.expected_name,
        "required_args": list(case.required_args),
        "arg_types": _serialize_type_mapping(case.arg_types),
        "expected_args": dict(case.expected_args) if case.expected_args is not None else None,
        "item_schemas": (
            {k: _serialize_type_mapping(v) for k, v in case.item_schemas.items()}
            if case.item_schemas is not None
            else None
        ),
    }
    return body, grade_params


def _fetch_vision(
    chat: str,
    model: str,
    color_name: str,
    png_uri: str,
    client: httpx.Client,
    *,
    seed: int | None = DEFAULT_SEED,
    decoding: _DecodingTracker | DecodingConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    body = _post_with_decoding(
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
        },
        client=client,
        decoding=decoding,
        seed=seed,
    )
    return body, {"expected_substring": color_name}


def _fetch_context(
    chat: str,
    model: str,
    context_prompt: str,
    sentinel: str,
    position: str,
    client: httpx.Client,
    *,
    seed: int | None = DEFAULT_SEED,
    decoding: _DecodingTracker | DecodingConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    body = _post_with_decoding(
        chat,
        {
            "model": model,
            "messages": [{"role": "user", "content": context_prompt}],
            "max_tokens": 2000,
        },
        client=client,
        decoding=decoding,
        seed=seed,
    )
    return body, {"expected_sentinel": sentinel, "position": position}


def _trial_checkpoint_key(name: str, trial_idx: int) -> str:
    """Return the deterministic checkpoint key for a ``(contract, trial_idx)`` pair."""
    return f"{name}:{trial_idx}"


def _load_cached_trial(
    ckpt: RunCheckpoint | None, name: str, trial_idx: int
) -> tuple[Verdict, float, dict[str, Any] | None] | None:
    """Load a completed trial verdict, elapsed duration, and optional evidence from ``ckpt``."""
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
        raw_evidence = cached.get("evidence")
        evidence = raw_evidence if isinstance(raw_evidence, dict) else None
        return Verdict(name, cached["held"], cached["detail"]), float(cached["elapsed"]), evidence
    return None


def _record_trial(
    ckpt: RunCheckpoint | None,
    name: str,
    trial_idx: int,
    verdict: Verdict,
    elapsed: float,
    evidence: dict[str, Any] | None = None,
) -> None:
    """Durably persist a completed trial verdict, elapsed duration, and evidence to ``ckpt``."""
    if ckpt is None:
        return
    entry: dict[str, Any] = {
        "name": verdict.name,
        "held": verdict.held,
        "detail": verdict.detail,
        "elapsed": elapsed,
    }
    if evidence is not None:
        entry["evidence"] = evidence
    ckpt.record(_trial_checkpoint_key(name, trial_idx), entry)


def _run_contract_trials(
    name: str,
    fetch_fn: Callable[[int], tuple[dict[str, Any], dict[str, Any]]],
    trials: int,
    fail_fast: bool,
    *,
    workers: int = _DEFAULT_WORKERS,
    ckpt: RunCheckpoint | None = None,
) -> tuple[list[Verdict], float, list[dict[str, Any]]]:
    def _run_one(trial_idx: int) -> tuple[Verdict, float, dict[str, Any] | None]:
        cached = _load_cached_trial(ckpt, name, trial_idx)
        if cached is not None:
            return cached
        t = time.monotonic()
        verdict, evidence = _run_trial_with_evidence(name, trial_idx, lambda idx=trial_idx: fetch_fn(idx))
        elapsed = time.monotonic() - t
        evidence["elapsed"] = elapsed
        _record_trial(ckpt, name, trial_idx, verdict, elapsed, evidence)
        return verdict, elapsed, evidence

    should_stop = (lambda triple: not triple[0].held) if fail_fast else None
    triples = exec_pool.map_bounded(
        range(trials),
        _run_one,
        max_workers=workers,
        fail_fast=True,
        should_stop=should_stop,
    )
    verdicts = [verdict for verdict, _, _ in triples]
    elapsed_total = sum(elapsed for _, elapsed, _ in triples)
    evidences = [ev for _, _, ev in triples if ev is not None]
    return verdicts, elapsed_total, evidences


def _measure_decode(
    chat: str,
    model: str,
    client: httpx.Client,
    *,
    samples: int = _DEFAULT_DECODE_SAMPLES,
    seed: int | None = DEFAULT_SEED,
    decoding: _DecodingTracker | DecodingConfig | None = None,
) -> tuple[float | None, int, list[dict[str, Any]]]:
    """Measure median decode throughput across multiple deterministic prompts."""
    rates: list[float] = []
    token_counts: list[int] = []
    decode_samples: list[dict[str, Any]] = []
    for sample_idx in range(samples):
        prompt = _DECODE_PROMPTS[sample_idx % len(_DECODE_PROMPTS)]
        t = time.monotonic()
        body = _post_with_decoding(
            chat,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 600,
            },
            client=client,
            decoding=decoding,
            seed=seed,
        )
        elapsed = time.monotonic() - t
        out_tokens = (body.get("usage") or {}).get("completion_tokens") or 0
        token_counts.append(out_tokens)
        if elapsed > 0 and out_tokens > 0:
            rates.append(out_tokens / elapsed)
        decode_samples.append(
            {
                "sample_idx": sample_idx,
                "status_code": 200,
                "response_body": body,
                "elapsed": elapsed,
            }
        )
    decode_tok_s = round(statistics.median(rates), 1) if rates else None
    median_tokens = int(round(statistics.median(token_counts))) if token_counts else 0
    return decode_tok_s, median_tokens, decode_samples


def _make_contract_fetcher(
    name: str,
    chat: str,
    model: str,
    trials: int,
    context_tokens: int,
    client: httpx.Client,
    *,
    seed: int | None = DEFAULT_SEED,
    decoding: _DecodingTracker | DecodingConfig | None = None,
) -> Callable[[int], tuple[dict[str, Any], dict[str, Any]]]:
    if name == "json_object":
        return lambda trial_idx: _fetch_json_object(
            chat, model, trial_idx, client, seed=seed, decoding=decoding
        )
    if name == "tool_calling":
        return lambda trial_idx: _fetch_tool_calling(
            chat, model, trial_idx, client, seed=seed, decoding=decoding
        )
    if name == "vision":
        # Built OUTSIDE _run_trial_with_evidence on purpose: a probe host without
        # Pillow must abort the probe, not record "vision: held=False" against
        # the model. The except only exists for the SERVER refusing the image.
        needed = min(trials, len(_VISION_CASES))
        fixtures = [(color_name, _solid_png_data_uri(rgb)) for color_name, rgb in _VISION_CASES[:needed]]
        return lambda trial_idx: _fetch_vision(
            chat,
            model,
            fixtures[trial_idx % len(fixtures)][0],
            fixtures[trial_idx % len(fixtures)][1],
            client,
            seed=seed,
            decoding=decoding,
        )

    def _run_context_trial(trial_idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
        sentinel, position = _context_case_for_trial(trial_idx)
        context_prompt = _build_context_prompt(context_tokens, sentinel=sentinel, position=position)
        return _fetch_context(
            chat, model, context_prompt, sentinel, position, client, seed=seed, decoding=decoding
        )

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
    decoding: _DecodingTracker | DecodingConfig | None = None,
    workers: int,
    ckpt: RunCheckpoint | None = None,
) -> tuple[list[Verdict], dict[str, float | int | None], list[dict[str, Any]]]:
    """Run all (contract, trial) pairs with bounded concurrency in canonical order."""
    fetchers = {
        name: _make_contract_fetcher(
            name, chat, model, trials, context_tokens, client, seed=seed, decoding=decoding
        )
        for name in selected
        if any(_load_cached_trial(ckpt, name, idx) is None for idx in range(trials))
    }
    tasks = [(name, trial_idx) for name in selected for trial_idx in range(trials)]

    def _run_task(task: tuple[str, int]) -> tuple[str, Verdict, float, dict[str, Any] | None]:
        name, trial_idx = task
        cached = _load_cached_trial(ckpt, name, trial_idx)
        if cached is not None:
            return name, cached[0], cached[1], cached[2]
        t = time.monotonic()
        verdict, evidence = _run_trial_with_evidence(
            name, trial_idx, lambda fn=fetchers[name], idx=trial_idx: fn(idx)
        )
        elapsed = time.monotonic() - t
        evidence["elapsed"] = elapsed
        _record_trial(ckpt, name, trial_idx, verdict, elapsed, evidence)
        return name, verdict, elapsed, evidence

    outcomes = exec_pool.map_bounded(tasks, _run_task, max_workers=workers, fail_fast=True)
    grouped: dict[str, list[tuple[Verdict, float, dict[str, Any] | None]]] = {name: [] for name in selected}
    for name, verdict, elapsed, evidence in outcomes:
        grouped[name].append((verdict, elapsed, evidence))
    results: list[Verdict] = []
    timings: dict[str, float | int | None] = {}
    all_evidence: list[dict[str, Any]] = []
    for name in selected:
        verdicts = [v for v, _, _ in grouped[name]]
        elapsed_total = sum(el for _, el, _ in grouped[name])
        all_evidence.extend(ev for _, _, ev in grouped[name] if ev is not None)
        results.append(_aggregate_trials(name, verdicts))
        timings[f"{name}_s"] = round(elapsed_total / len(verdicts), 2)
    return results, timings, all_evidence


def _verify_corpus(
    *,
    allow_unfrozen: bool = False,
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
) -> corpus_freeze.VerificationResult:
    """Verify the frozen spark_serving corpus sidecar unless `--allow-unfrozen` is set."""
    return corpus_freeze.verify_corpus(
        "spark_serving",
        manifest_path=manifest_path,
        repo_root=repo_root,
        allow_unfrozen=allow_unfrozen,
    )


def _write_probe_evidence(
    out: Path | str,
    *,
    summary: Mapping[str, Any],
    provenance: Mapping[str, Any],
    selected: Sequence[str],
    fail_fast: bool,
    trials: int,
    context_tokens: int,
    seed: int | None,
    trial_evidence: Sequence[Mapping[str, Any]],
    decode_samples: Sequence[Mapping[str, Any]],
    frozen: bool = True,
) -> None:
    """Persist complete raw OpenAI API evidence, summary, and provenance to JSON."""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": _EVIDENCE_SCHEMA_VERSION,
        "suite": "spark_serving",
        "frozen": frozen,
        "provenance": dict(provenance),
        "summary": dict(summary),
        "run_config": {
            "selected_contracts": list(selected),
            "fail_fast": fail_fast,
            "trials": trials,
            "context_tokens": context_tokens,
            "seed": seed,
        },
        "trials": list(trial_evidence),
        "decode_samples": list(decode_samples),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def probe(
    base_url: str,
    model: str,
    *,
    trials: int = _DEFAULT_TRIALS,
    context_tokens: int = _DEFAULT_CONTEXT_TOKENS,
    fail_fast: bool = True,
    contracts: Sequence[str] | None = None,
    seed: int | None = DEFAULT_SEED,
    temperature: float = DEFAULT_TEMPERATURE,
    allow_nondeterministic: bool = False,
    workers: int = _DEFAULT_WORKERS,
    checkpoint: Path | str | None = None,
    out: Path | str | None = None,
    allow_unfrozen: bool = False,
    corpus_verification: corpus_freeze.VerificationResult | None = None,
) -> dict:
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if context_tokens < 1:
        raise ValueError(f"context_tokens must be >= 1, got {context_tokens}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    selected = _resolve_contracts(contracts)
    validate_http_url(base_url)
    verification = (
        corpus_verification
        if corpus_verification is not None
        else _verify_corpus(allow_unfrozen=allow_unfrozen)
    )
    decoding_config = make_decoding_config(
        temperature=temperature,
        seed=seed,
        allow_nondeterministic=allow_nondeterministic,
    )
    tracker = _DecodingTracker(decoding_config)

    chat = f"{base_url.rstrip('/')}/v1/chat/completions"
    results: list[Verdict] = []
    timings: dict[str, float | int | None] = {}
    trial_evidence: list[dict[str, Any]] = []
    decode_samples: list[dict[str, Any]] = []
    any_failed = False
    checkpoint_metadata = {
        "suite": "spark_serving",
        "contract_version": CONTRACT_VERSION,
        "model": model,
        "url": base_url,
        "trials": trials,
        "context_tokens": context_tokens,
        "seed": seed,
        "temperature": decoding_config.temperature,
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
            results, timings, trial_evidence = _run_contracts_concurrent(
                selected,
                chat,
                model,
                trials,
                context_tokens,
                client,
                seed=seed,
                decoding=tracker,
                workers=workers,
                ckpt=ckpt,
            )
            any_failed = any(not verdict.held for verdict in results)
        else:
            for name in selected:
                needs_live = any(_load_cached_trial(ckpt, name, idx) is None for idx in range(trials))
                fetch_fn = (
                    _make_contract_fetcher(
                        name,
                        chat,
                        model,
                        trials,
                        context_tokens,
                        client,
                        seed=seed,
                        decoding=tracker,
                    )
                    if needs_live
                    else (lambda _idx, _name=name: ({}, {}))
                )
                verdicts, elapsed_total, evidences = _run_contract_trials(
                    name, fetch_fn, trials, fail_fast, workers=workers, ckpt=ckpt
                )
                trial_evidence.extend(evidences)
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
            decode_tok_s, decode_tokens, decode_samples = _measure_decode(
                chat, model, client, seed=seed, decoding=tracker
            )
            timings["decode_tok_s"] = decode_tok_s
            timings["decode_tokens"] = decode_tokens

    full_suite_ran = len(selected) == len(ALL_CONTRACTS) and len(results) == len(ALL_CONTRACTS)
    provenance = build_provenance(
        suite="spark_serving",
        model=model,
        decoding=tracker.current,
        endpoint_url=base_url,
        prompt_sha256=_prompt_sha256(selected, context_tokens),
        runner_params={
            "contract_version": CONTRACT_VERSION,
            "trials": trials,
            "context_tokens": context_tokens,
            "fail_fast": fail_fast,
            "contracts": list(selected),
            "workers": workers,
            "allow_unfrozen": bool(allow_unfrozen),
        },
    )
    provenance["frozen"] = verification.frozen
    provenance["corpus_freeze"] = verification.to_dict()
    summary = {
        "contract_version": CONTRACT_VERSION,
        "model": model,
        "url": base_url,
        "trials": trials,
        "context_tokens": context_tokens,
        "seed": seed,
        "frozen": verification.frozen,
        "qualifies": full_suite_ran and qualifies(results),
        "contracts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in results],
        "timings": timings,
        "provenance": provenance,
    }
    if out is not None:
        _write_probe_evidence(
            out,
            summary=summary,
            provenance=provenance,
            selected=selected,
            fail_fast=fail_fast,
            trials=trials,
            context_tokens=context_tokens,
            seed=seed,
            trial_evidence=trial_evidence,
            decode_samples=decode_samples,
            frozen=verification.frozen,
        )
    return summary


def rescore_data(stored: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Offline re-grade a parsed raw evidence payload using ``contracts.py``.

    Returns ``(recomputed, stored_comparable)`` dicts suitable for equality
    checking and diff reporting.
    """
    if not isinstance(stored, Mapping):
        raise ValueError("stored evidence must be a JSON object")
    stored_summary = stored.get("summary")
    if not isinstance(stored_summary, Mapping):
        raise ValueError("stored evidence is missing 'summary' object")
    raw_trials = stored.get("trials")
    if not isinstance(raw_trials, list):
        raise ValueError("stored evidence is missing 'trials' list")

    grouped: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    for idx, entry in enumerate(raw_trials):
        if not isinstance(entry, Mapping):
            raise ValueError(f"trial entry {idx} must be an object")
        name = entry.get("contract")
        if not isinstance(name, str) or name not in ALL_CONTRACTS:
            raise ValueError(f"trial entry {idx} has invalid contract {name!r}")
        trial_idx = entry.get("trial_idx", idx)
        if not isinstance(trial_idx, int):
            raise ValueError(f"trial entry {idx} has non-integer trial_idx {trial_idx!r}")
        grouped.setdefault(name, []).append((trial_idx, entry))

    run_config = stored.get("run_config")
    if isinstance(run_config, Mapping) and isinstance(run_config.get("selected_contracts"), list):
        selected = _resolve_contracts(run_config["selected_contracts"])
        ordered_names = [name for name in selected if name in grouped]
    else:
        ordered_names = [name for name in ALL_CONTRACTS if name in grouped]
        selected = tuple(ordered_names)

    results: list[Verdict] = []
    for name in ordered_names:
        entries = [entry for _, entry in sorted(grouped[name], key=lambda pair: pair[0])]
        verdicts = [_grade_trial_evidence(entry) for entry in entries]
        results.append(_aggregate_trials(name, verdicts))

    full_suite_ran = len(selected) == len(ALL_CONTRACTS) and len(results) == len(ALL_CONTRACTS)
    recomputed = {
        "contract_version": CONTRACT_VERSION,
        "qualifies": full_suite_ran and qualifies(results),
        "contracts": [{"name": v.name, "held": v.held, "detail": v.detail} for v in results],
    }
    stored_comparable = {
        "contract_version": stored_summary.get("contract_version"),
        "qualifies": stored_summary.get("qualifies"),
        "contracts": stored_summary.get("contracts"),
    }
    return recomputed, stored_comparable


def rescore(path: Path | str) -> int:
    """Load a raw evidence JSON file, re-grade every contract offline, and compare summaries."""
    evidence_path = Path(path)
    try:
        stored = json.loads(evidence_path.read_text(encoding="utf-8"))
        recomputed, stored_comparable = rescore_data(stored)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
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


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for spark_serving probe."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--trials", type=int, default=_DEFAULT_TRIALS)
    ap.add_argument("--context-tokens", type=int, default=_DEFAULT_CONTEXT_TOKENS)
    add_decoding_args(ap)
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
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write complete raw OpenAI API response evidence and summary JSON to this path.",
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
        help="Allow running when suites/spark_serving/corpus.sha256 is missing or drifted (records frozen=false).",
    )
    return ap


def _build_probe_kwargs(
    args: argparse.Namespace,
    selected_contracts: tuple[str, ...] | None,
) -> dict[str, object]:
    """Assemble keyword arguments for `probe(...)` from validated CLI arguments."""
    probe_kwargs: dict[str, object] = {
        "trials": args.trials,
        "context_tokens": args.context_tokens,
        "fail_fast": args.fail_fast,
        "contracts": selected_contracts,
        "seed": args.seed,
    }
    optional_flags: list[tuple[bool, str, object]] = [
        (args.temperature != DEFAULT_TEMPERATURE, "temperature", args.temperature),
        (bool(args.allow_nondeterministic), "allow_nondeterministic", True),
        (args.workers != _DEFAULT_WORKERS, "workers", args.workers),
        (args.checkpoint is not None, "checkpoint", args.checkpoint),
        (args.out is not None, "out", args.out),
        (bool(args.allow_unfrozen), "allow_unfrozen", True),
    ]
    for include, key, value in optional_flags:
        if include:
            probe_kwargs[key] = value
    return probe_kwargs


def _validate_live_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, object]:
    """Validate live-run CLI arguments and return keyword arguments for `probe(...)`."""
    if not args.url or not args.model:
        ap.error("--url and --model are required unless --rescore is specified")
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
    try:
        decoding_config_from_args(args)
    except ValueError as e:
        ap.error(str(e))
    return _build_probe_kwargs(args, selected_contracts)


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    if args.rescore is not None:
        if args.out is not None:
            ap.error("--out cannot be used with --rescore")
        if args.url is not None or args.model is not None:
            ap.error("--url and --model cannot be used with --rescore")
        if args.allow_unfrozen:
            ap.error("--allow-unfrozen cannot be used with --rescore")
        return rescore(args.rescore)
    probe_kwargs = _validate_live_args(ap, args)
    try:
        _verify_corpus(allow_unfrozen=args.allow_unfrozen)
    except (corpus_freeze.CorpusFreezeError, corpus_freeze.ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(probe(args.url, args.model, **probe_kwargs), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
