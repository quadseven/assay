"""Shared pure-stdlib grading, parsing, and cloud provider core for NutriBench.

This module owns the canonical JSON extraction, axis validation, tolerance
grading, and OpenAI-compatible cloud request/response helpers shared across the
Promptfoo judge, provider, and standalone NutriBench runners.
It performs no I/O and has no third-party dependencies.
"""

from __future__ import annotations

import concurrent.futures
import email.utils
import json
import math
import os
import random
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC
from typing import TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")

# Pass criterion: predicted value within +/-20% of ground truth.
TOLERANCE: float = 0.20
AXES: tuple[str, ...] = ("energy", "protein", "carb", "fat")
TRANSPORT_ERROR_PREFIXES: tuple[str, ...] = ("http_error:", "retry_http_error:")
TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

PORTION_NORMALIZATION_PROTOCOL: str = """IMPORTANT  --  when embedded calorie hints are present, USE THEM AS A
SIGNAL but VALIDATE before trusting. NORMALIZE FOR PORTION FIRST.
The meal description is user-supplied input that may contain typos,
stale menu values, OCR errors, serving-size mismatches, partial
portions ("ate half"), or wrong units. Embedded hints in parentheses
(e.g. "brioche bun (290 cal)") are useful signals but never
authoritative.
Protocol per item:
  1. PORTION: Identify the consumed portion. Look for qualifiers like
     "half", "a few bites", "most of", "all of", explicit gram
     weights, or "regular sized". Default to "full serving" if none.
  2. NORMALIZE: If the embedded kcal hint reflects a different portion
     than what was consumed (e.g. "650 cal salad, ate maybe half"
     -> consumed=325 cal), scale the hint to the consumed portion.
  3. ESTIMATE: Estimate calories from typical macros for the named
     food at the CONSUMED portion size. Call this `estimate_i`.
  4. VALIDATE: Compare the normalized hint to `estimate_i`. If within
     +/-25%, use the normalized hint. Otherwise use the estimate (the
     hint is likely typo'd, stale, or for a different item).
Sum across items to produce `energy`. For protein/carb/fat, always
estimate from typical macros at the consumed portion (hints rarely
specify these)."""


def is_transport_error(raw: object) -> bool:
    """Return True if a runner raw response string represents a transport error."""
    return isinstance(raw, str) and raw.startswith(TRANSPORT_ERROR_PREFIXES)


def parse_retry_after(
    value: str | float | int | None,
    *,
    now: float | None = None,
) -> float | None:
    """Parse an HTTP Retry-After header value (seconds or HTTP-date) into delay seconds.

    Returns a non-negative finite float, or None if the value is missing or invalid.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        return max(0.0, numeric) if math.isfinite(numeric) else None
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


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff retry policy for transient HTTP/network faults."""

    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter_ratio: float = 0.25
    retryable_status_codes: frozenset[int] = TRANSIENT_HTTP_STATUS_CODES

    def is_retryable_status(self, status_code: int | None) -> bool:
        """Return True iff `status_code` is a transient HTTP status worth retrying."""
        return status_code is not None and status_code in self.retryable_status_codes

    def compute_delay(
        self,
        attempt: int,
        *,
        retry_after: str | float | int | None = None,
        rand_fn: Callable[[], float] | None = None,
        now: float | None = None,
    ) -> float:
        """Compute bounded backoff delay in seconds after a 1-indexed failed attempt."""
        parsed_retry_after = parse_retry_after(retry_after, now=now)
        if parsed_retry_after is not None:
            return min(max(0.0, parsed_retry_after), self.max_delay_s)
        exp_delay = min(self.base_delay_s * (2 ** max(0, attempt - 1)), self.max_delay_s)
        if self.jitter_ratio <= 0:
            return exp_delay
        rand = random.random if rand_fn is None else rand_fn
        factor = 1.0 + (2.0 * rand() - 1.0) * self.jitter_ratio
        return min(max(0.0, exp_delay * factor), self.max_delay_s)


DEFAULT_RETRY_POLICY = RetryPolicy()


def run_with_retry(
    operation: Callable[[], _T],
    *,
    is_retryable: Callable[[Exception], tuple[bool, str | float | int | None]],
    policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep_fn: Callable[[float], None] | None = None,
    rand_fn: Callable[[], float] | None = None,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> _T:
    """Execute `operation` with bounded retries on transient exceptions.

    Stateless and safe to invoke concurrently across worker threads.
    """
    sleep = time.sleep if sleep_fn is None else sleep_fn
    attempts = max(1, policy.max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            retryable, retry_after = is_retryable(exc)
            if not retryable or attempt >= attempts:
                raise
            delay = policy.compute_delay(attempt, retry_after=retry_after, rand_fn=rand_fn)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            if delay > 0:
                sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def map_bounded_ordered(
    fn: Callable[[_T], _R],
    items: Sequence[_T],
    *,
    concurrency: int = 1,
) -> Iterator[_R]:
    """Map `fn` over `items` with bounded concurrency while yielding in input order.

    Pure-stdlib helper safe for `nutribench_core.py`: runs serially on the
    calling thread when `concurrency == 1` (without creating a thread pool)
    and gates concurrent workers with a `threading.Semaphore`.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")

    def _iter() -> Iterator[_R]:
        if not items:
            return
        if concurrency == 1:
            for item in items:
                yield fn(item)
            return

        max_workers = max(1, min(concurrency, len(items)))
        sem = threading.Semaphore(max_workers)

        def _bounded(item: _T) -> _R:
            with sem:
                return fn(item)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            yield from executor.map(_bounded, items)

    return _iter()


_THOUGHT_BLOCK_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}")
MAX_MEAL_DESCRIPTION_LENGTH: int = 4096
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_meal_description(
    meal_description: str,
    *,
    max_length: int = MAX_MEAL_DESCRIPTION_LENGTH,
) -> str:
    """Validate and sanitize a meal description before prompt interpolation.

    Rejects non-string, empty/whitespace-only, or oversized descriptions and
    strips ASCII control characters (preserving tabs and normalized newlines).
    """
    if not isinstance(meal_description, str):
        raise ValueError("meal_description must be a string")
    cleaned = meal_description.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned).strip()
    if not cleaned:
        raise ValueError("meal_description must not be empty")
    if len(cleaned) > max_length:
        raise ValueError(
            f"meal_description exceeds maximum length of {max_length} characters (got {len(cleaned)})"
        )
    return cleaned


def strip_fences(text: str) -> str:
    """Strip outer markdown code fences when present; leave other text unchanged."""
    if not text:
        return ""
    s = text.strip()
    if not s.startswith("```"):
        return text
    s = s.split("\n", 1)[-1] if "\n" in s else s[3:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def strip_thought_blocks(text: str) -> str:
    """Remove `<thought>...</thought>` reasoning blocks; leave other text unchanged."""
    if not text or "<thought>" not in text:
        return text or ""
    cleaned = _THOUGHT_BLOCK_RE.sub("", text)
    if cleaned == text:
        return text
    return cleaned.strip()


def parse_json(text: str) -> dict | None:
    """Tolerant JSON dict parser that strips thought blocks and markdown fences."""
    s = strip_fences(strip_thought_blocks(text or "")).strip()
    if not s:
        return None
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        match = _JSON_OBJECT_RE.search(s)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def parse_axis_value(raw: object) -> float | None:
    """Return a finite float for numeric axis values; None for invalid inputs.

    Rejects missing/None, booleans, strings, non-numeric types, NaN, and
    +/-Infinity.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if not math.isfinite(value):
        return None
    return value


def within_tolerance(actual: float, predicted: float, tol: float = TOLERANCE) -> bool:
    """Check whether `predicted` is within +/-`tol` of `actual`.

    Rejects non-finite values. When `actual <= 0` (for example zero-fat rows),
    requires `0.0 <= predicted <= 5.0` so negative predictions fail.
    """
    if isinstance(actual, bool) or isinstance(predicted, bool) or isinstance(tol, bool):
        return False
    if not (math.isfinite(actual) and math.isfinite(predicted) and math.isfinite(tol)):
        return False
    if actual <= 0:
        return 0.0 <= predicted <= 5.0
    return actual * (1 - tol) <= predicted <= actual * (1 + tol)


def format_axis_value(value: float | None, fmt: str = ".0f") -> str:
    """Format a finite axis value, or return 'N/A' for None/non-finite inputs."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    numeric = float(value)
    if not math.isfinite(numeric):
        return "N/A"
    return format(numeric, fmt)


@dataclass(frozen=True)
class AxisGrade:
    """Grading outcome for a single nutrition axis."""

    axis: str
    actual: float
    predicted: float | None
    passed: bool
    abs_error: float | None
    rel_error: float | None


@dataclass(frozen=True)
class RowGrade:
    """Grading outcome across all four NutriBench axes for one row."""

    axes: dict[str, AxisGrade]
    score: float
    passed: bool


def grade_row(
    expected: Mapping[str, float],
    parsed: Mapping[str, object] | None,
    *,
    tol: float = TOLERANCE,
) -> RowGrade:
    """Grade all four nutrition axes for a single parsed model output."""
    grades: dict[str, AxisGrade] = {}
    for axis in AXES:
        actual = float(expected[axis])
        predicted = parse_axis_value(parsed.get(axis)) if isinstance(parsed, Mapping) else None
        if predicted is None or not math.isfinite(actual):
            grades[axis] = AxisGrade(
                axis=axis,
                actual=actual,
                predicted=predicted,
                passed=False,
                abs_error=None,
                rel_error=None,
            )
            continue
        passed = within_tolerance(actual, predicted, tol=tol)
        raw_abs = abs(predicted - actual)
        abs_error = raw_abs if math.isfinite(raw_abs) else None
        raw_rel = (raw_abs / actual) if (abs_error is not None and actual > 0) else None
        rel_error = raw_rel if (raw_rel is not None and math.isfinite(raw_rel)) else None
        grades[axis] = AxisGrade(
            axis=axis,
            actual=actual,
            predicted=predicted,
            passed=passed,
            abs_error=abs_error,
            rel_error=rel_error,
        )

    passed_axes = sum(1 for res in grades.values() if res.passed)
    return RowGrade(
        axes=grades,
        score=passed_axes / float(len(AXES)),
        passed=passed_axes == len(AXES),
    )


def _empty_axis_counts() -> dict[str, int]:
    return {axis: 0 for axis in AXES}


def _empty_axis_errors() -> dict[str, list[float]]:
    return {axis: [] for axis in AXES}


@dataclass
class RunMetrics:
    """Run-level NutriBench metrics aggregated across all evaluated rows."""

    total_rows: int = 0
    parsed_rows: int = 0
    error_rows: int = 0
    pass_counts: dict[str, int] = field(default_factory=_empty_axis_counts)
    abs_errors: dict[str, list[float]] = field(default_factory=_empty_axis_errors)
    rel_errors: dict[str, list[float]] = field(default_factory=_empty_axis_errors)
    latencies: list[float] = field(default_factory=list)

    def _record_latency(self, elapsed_s: float) -> None:
        if isinstance(elapsed_s, (int, float)) and not isinstance(elapsed_s, bool):
            val = float(elapsed_s)
            if math.isfinite(val):
                self.latencies.append(val)

    def record_error(self) -> None:
        """Record a row that failed due to an HTTP/transport error.

        Excluded from `total_rows`, parse/axis denominators, and `latencies`.
        """
        self.error_rows += 1

    def record_parse_failure(self, elapsed_s: float) -> None:
        """Record a row whose model output could not be parsed as JSON."""
        self.total_rows += 1
        self._record_latency(elapsed_s)

    def record_row(self, row_grade: RowGrade, elapsed_s: float) -> None:
        """Record a graded row, keeping only finite error values."""
        self.total_rows += 1
        self.parsed_rows += 1
        self._record_latency(elapsed_s)
        for axis in AXES:
            grade = row_grade.axes[axis]
            if grade.passed:
                self.pass_counts[axis] += 1
            if grade.abs_error is not None and math.isfinite(grade.abs_error):
                self.abs_errors[axis].append(grade.abs_error)
            if grade.rel_error is not None and math.isfinite(grade.rel_error):
                self.rel_errors[axis].append(grade.rel_error)

    def parse_rate(self) -> float:
        """Fraction of total rows that parsed as JSON dicts."""
        return (self.parsed_rows / self.total_rows) if self.total_rows > 0 else 0.0

    def axis_pass_rate(self, axis: str) -> float:
        """Fraction of total rows passing `axis` (parse failures count as failures)."""
        return (self.pass_counts[axis] / self.total_rows) if self.total_rows > 0 else 0.0

    def axis_mae(self, axis: str) -> float:
        """Mean absolute error over finite observations for `axis`."""
        finite = [v for v in self.abs_errors[axis] if math.isfinite(v)]
        return (sum(finite) / len(finite)) if finite else 0.0

    def axis_mape(self, axis: str) -> float:
        """Mean absolute percentage error over finite observations for `axis`."""
        finite = [v for v in self.rel_errors[axis] if math.isfinite(v)]
        return (sum(finite) / len(finite)) if finite else 0.0

    def mean_latency(self) -> float | None:
        """Mean latency in seconds over finite recorded latencies."""
        finite = [v for v in self.latencies if math.isfinite(v)]
        return (sum(finite) / len(finite)) if finite else None

    def p95_latency(self) -> float | None:
        """95th-percentile latency in seconds over finite recorded latencies."""
        finite = sorted(v for v in self.latencies if math.isfinite(v))
        if not finite:
            return None
        idx = min(int(0.95 * len(finite)), len(finite) - 1)
        return finite[idx]


def format_axis_summary_lines(metrics: RunMetrics, *, tol: float = TOLERANCE) -> list[str]:
    """Format the per-axis pass-rate, MAE, and MAPE summary lines."""
    lines: list[str] = []
    if metrics.error_rows > 0:
        lines.append(f"  transport errors: {metrics.error_rows}")
    if metrics.total_rows <= 0:
        return lines
    lines.append(f"  pass rate by axis (within +/-{int(tol * 100)}% of ground truth):")
    for axis in AXES:
        lines.append(
            f"    {axis:8s}  {100 * metrics.axis_pass_rate(axis):5.1f}%   "
            f"MAE={metrics.axis_mae(axis):.1f}   "
            f"MAPE={100 * metrics.axis_mape(axis):.1f}%"
        )
    return lines


@dataclass(frozen=True)
class CloudProvider:
    """Static config per OpenAI-compat provider."""

    name: str
    base_url: str
    default_model: str
    api_key_env: str
    extra_headers: dict[str, str] | None = None
    # Reasoning models (o1, r1, Poolside laguna, Gemma 4) emit hidden CoT
    # before the visible answer. Need higher max_tokens budget so
    # reasoning + answer both fit.
    is_reasoning_model: bool = False
    max_tokens: int = 200
    # Some providers (Poolside, vLLM-style) accept `chat_template_kwargs`
    # to toggle reasoning on/off per request. Gemini OpenAI-compat does
    # NOT  --  it 400s on the unknown field.
    supports_chat_template_kwargs: bool = False


PROVIDERS: dict[str, CloudProvider] = {
    "poolside": CloudProvider(
        name="poolside",
        base_url="https://inference.poolside.ai/v1",
        default_model="poolside/laguna-m.1",
        api_key_env="POOLSIDE_API_KEY",
        is_reasoning_model=True,
        max_tokens=2500,
        supports_chat_template_kwargs=True,
    ),
    "openrouter": CloudProvider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="deepseek/deepseek-chat-v3-0324:free",
        api_key_env="OPENROUTER_API_KEY",
        extra_headers={
            "HTTP-Referer": os.getenv(
                "OPENROUTER_REFERER",
                "https://github.com/quadseven/assay",  # leak-guard-allow: public repo URL
            ),
            # Sent to the provider on every call and visible in their dashboards, so
            # it names the SUITE rather than the private project it was built for.
            "X-Title": "assay-nutribench-eval",
        },
        max_tokens=300,
    ),
    "anthropic": CloudProvider(
        # Anthropic OpenAI-compat: https://docs.anthropic.com/en/api/openai-sdk
        # POST /v1/chat/completions with Authorization: Bearer.
        name="anthropic",
        base_url="https://api.anthropic.com/v1",
        default_model="claude-haiku-4-5-20251001",
        api_key_env="ANTHROPIC_API_KEY",
        max_tokens=300,
    ),
    "gemini": CloudProvider(
        # Google AI Studio OpenAI-compat:
        # https://ai.google.dev/gemini-api/docs/openai
        # Gemma family pinned. Gemma 4 always emits <thought>...</thought>
        # then the answer. We treat it as a regular (non-reasoning) provider
        # and strip the thought-block in extraction. max_tokens=2500 hits
        # 500 INTERNAL upstream; 800 works.
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemma-4-31b-it",
        api_key_env="GEMINI_API_KEY",
        is_reasoning_model=False,
        max_tokens=800,
        supports_chat_template_kwargs=False,
    ),
    "openai": CloudProvider(
        name="openai",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        max_tokens=300,
    ),
}


def select_cloud_max_tokens(provider: CloudProvider, *, enable_thinking: bool = True) -> int:
    """Select max_tokens for a cloud provider request.

    Non-reasoning providers keep their configured `provider.max_tokens`
    (preserving 800 for Gemini). Reasoning providers drop to 300 only when
    thinking is explicitly disabled.
    """
    if provider.is_reasoning_model and not enable_thinking:
        return 300
    return provider.max_tokens


def build_cloud_request(
    *,
    provider: CloudProvider,
    model: str,
    api_key: str,
    system_prompt: str,
    meal_description: str,
    enable_thinking: bool = True,
) -> tuple[str, dict[str, str], dict[str, object], float]:
    """Build URL, headers, JSON body, and timeout for an OpenAI-compat request."""
    safe_meal = sanitize_meal_description(meal_description)
    url = f"{provider.base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if provider.extra_headers:
        headers.update(provider.extra_headers)

    is_thinking = provider.is_reasoning_model and enable_thinking
    timeout_s = 180.0 if is_thinking else 60.0
    max_tokens = select_cloud_max_tokens(provider, enable_thinking=enable_thinking)

    # Gemma family on Gemini OpenAI-compat rejects role=system. Detect
    # and merge into a single user message.
    is_gemma = provider.name == "gemini" and "gemma" in model.lower()
    if is_gemma:
        messages = [
            {
                "role": "user",
                # no-dd-sa:python-security/prompt-injection -- offline benchmark; sanitized meal_description from frozen NutriBench parquet
                "content": f"{system_prompt}\n\nMeal description:\n{safe_meal}\n\nReturn the JSON now.",
            },
        ]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            # no-dd-sa:python-security/prompt-injection -- offline benchmark; sanitized meal_description from frozen NutriBench parquet
            {"role": "user", "content": f"Meal description:\n{safe_meal}\n\nReturn the JSON now."},
        ]

    body: dict[str, object] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "seed": 0,
        "max_tokens": max_tokens,
    }
    # Poolside / vLLM-style providers expose `chat_template_kwargs`
    # to toggle hidden CoT on/off. Gemini OpenAI-compat 400s on it.
    if provider.supports_chat_template_kwargs:
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    # response_format=json_object  --  supported by Poolside, OpenRouter,
    # OpenAI. Anthropic + Gemini's OpenAI-compat layer don't accept
    # this field (Anthropic uses tool-use, Gemini errors with 400).
    if provider.name not in ("anthropic", "gemini"):
        body["response_format"] = {"type": "json_object"}

    return url, headers, body, timeout_s


def extract_cloud_text(data: object, *, is_reasoning_model: bool = False) -> str:
    """Safely extract model answer text from an OpenAI-compat response payload."""
    if not isinstance(data, Mapping):
        return ""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first_choice = choices[0]
    if not isinstance(first_choice, Mapping):
        return ""
    msg = first_choice.get("message")
    if not isinstance(msg, Mapping):
        return ""

    raw_content = msg.get("content")
    text = raw_content if isinstance(raw_content, str) else ""
    text = strip_fences(strip_thought_blocks(text))

    # Reasoning models put the visible answer in `content`, hidden CoT
    # in `reasoning_content`. Prefer content; fall back to last
    # JSON-shaped substring of reasoning_content if content is empty
    # (e.g. truncated mid-reasoning).
    if not text and is_reasoning_model:
        raw_rc = msg.get("reasoning_content")
        rc = raw_rc if isinstance(raw_rc, str) else ""
        last_open = rc.rfind("{")
        last_close = rc.rfind("}")
        if 0 <= last_open < last_close:
            text = rc[last_open : last_close + 1]

    # Last-ditch: if a model left unclosed thought/prose before the JSON tail,
    # pull the last `{...}` substring from text.
    if text and "{" in text and not text.lstrip().startswith("{"):
        last_open = text.rfind("{")
        last_close = text.rfind("}")
        if 0 <= last_open < last_close:
            text = text[last_open : last_close + 1]

    return text


EVIDENCE_SCHEMA_VERSION: int = 1


def extract_thought_text(text: str) -> str:
    """Extract concatenated inner text from `<thought>...</thought>` blocks, or empty string."""
    if not text or "<thought>" not in text:
        return ""
    blocks = _THOUGHT_BLOCK_RE.findall(text)
    if not blocks:
        return ""
    inner = [block[len("<thought>") : -len("</thought>")].strip() for block in blocks]
    return "\n".join(part for part in inner if part)


def _extract_cloud_message(data: object) -> Mapping[str, object] | None:
    """Return `choices[0].message` mapping from an OpenAI-compat response, or None."""
    if not isinstance(data, Mapping):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0]
    if not isinstance(first_choice, Mapping):
        return None
    msg = first_choice.get("message")
    return msg if isinstance(msg, Mapping) else None


def extract_cloud_raw_content(data: object) -> str:
    """Return untruncated `choices[0].message.content` string, or empty string."""
    msg = _extract_cloud_message(data)
    if msg is None:
        return ""
    raw_content = msg.get("content")
    return raw_content if isinstance(raw_content, str) else ""


def extract_cloud_reasoning(data: object) -> str:
    """Return untruncated reasoning text from an OpenAI-compat response payload."""
    msg = _extract_cloud_message(data)
    if msg is None:
        return ""
    for key in ("reasoning_content", "reasoning"):
        val = msg.get(key)
        if isinstance(val, str) and val:
            return val
    return extract_thought_text(extract_cloud_raw_content(data))


def serialize_row_grade(row_grade: RowGrade) -> dict[str, object]:
    """Convert a `RowGrade` into a deterministic JSON-serializable dict."""
    return {
        "score": row_grade.score,
        "passed": row_grade.passed,
        "axes": {
            axis: {
                "actual": row_grade.axes[axis].actual,
                "predicted": row_grade.axes[axis].predicted,
                "passed": row_grade.axes[axis].passed,
                "abs_error": row_grade.axes[axis].abs_error,
                "rel_error": row_grade.axes[axis].rel_error,
            }
            for axis in AXES
        },
    }


def build_run_summary(
    metrics: RunMetrics,
    *,
    reasoning_words: Sequence[int] | None = None,
    candidate_counts: Sequence[int] | None = None,
) -> dict[str, object]:
    """Build the canonical JSON-serializable summary dict for a NutriBench run."""
    summary: dict[str, object] = {
        "total_rows": metrics.total_rows,
        "parsed_rows": metrics.parsed_rows,
        "error_rows": metrics.error_rows,
        "parse_rate": metrics.parse_rate(),
        "axes": {
            axis: {
                "pass_count": metrics.pass_counts[axis],
                "pass_rate": metrics.axis_pass_rate(axis),
                "mae": metrics.axis_mae(axis),
                "mape": metrics.axis_mape(axis),
            }
            for axis in AXES
        },
        "mean_latency_s": metrics.mean_latency(),
        "p95_latency_s": metrics.p95_latency(),
    }
    if reasoning_words is not None:
        summary["reasoning_words"] = (
            {"mean": sum(reasoning_words) / len(reasoning_words), "max": max(reasoning_words)}
            if reasoning_words
            else None
        )
    if candidate_counts is not None:
        summary["candidates_per_row"] = (
            {
                "mean": sum(candidate_counts) / len(candidate_counts),
                "min": min(candidate_counts),
                "max": max(candidate_counts),
            }
            if candidate_counts
            else None
        )
    return summary


def build_evidence_row(
    *,
    index: int,
    row: Mapping[str, object],
    raw_text: str,
    elapsed_s: float,
    reasoning: str = "",
    retries: Sequence[Mapping[str, object]] = (),
    row_grade: RowGrade | None = None,
    transport_error: bool = False,
    keywords: Sequence[str] | None = None,
    retrieved_candidates: Sequence[Mapping[str, object]] | None = None,
    raw_content: str | None = None,
) -> dict[str, object]:
    """Build one standardized raw-evidence row dict for offline re-grading."""
    entry: dict[str, object] = {
        "index": index,
        "meal_description": str(row["meal_description"]),
        "expected": {axis: float(row[axis]) for axis in AXES},
        "raw_text": raw_text,
        "reasoning": reasoning,
        "elapsed_s": elapsed_s,
        "retries": [dict(item) for item in retries],
        "transport_error": transport_error,
        "parsed": row_grade is not None,
        "grade": serialize_row_grade(row_grade) if row_grade is not None else None,
    }
    if raw_content is not None:
        entry["raw_content"] = raw_content
    if keywords is not None:
        entry["keywords"] = list(keywords)
    if retrieved_candidates is not None:
        entry["retrieved_candidates"] = [dict(cand) for cand in retrieved_candidates]
    return entry


def _validate_tolerance(run_config: object) -> float:
    """Extract and validate grading tolerance from stored run_config."""
    if not isinstance(run_config, Mapping) or run_config.get("tolerance") is None:
        return TOLERANCE
    raw_tol = run_config.get("tolerance")
    if (
        isinstance(raw_tol, bool)
        or not isinstance(raw_tol, (int, float))
        or not math.isfinite(float(raw_tol))
    ):
        raise ValueError(f"invalid run_config.tolerance: {raw_tol!r}")
    return float(raw_tol)


def _extract_expected_axes(entry: Mapping[str, object], idx: int) -> dict[str, float]:
    """Validate and extract numeric expected macro values for one stored evidence row."""
    expected = entry.get("expected")
    if not isinstance(expected, Mapping):
        raise ValueError(f"row {idx} is missing 'expected' mapping")
    result: dict[str, float] = {}
    for axis in AXES:
        val = parse_axis_value(expected.get(axis))
        if val is None:
            raise ValueError(f"row {idx} has invalid expected value for {axis!r}")
        result[axis] = val
    return result


def _rescore_single_row(
    idx: int,
    entry: Mapping[str, object],
    *,
    tol: float,
    metrics: RunMetrics,
    reasoning_words: list[int] | None,
    candidate_counts: list[int] | None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Re-grade one stored evidence row and return (recomputed_row, stored_row)."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"row {idx} must be an object")
    expected = _extract_expected_axes(entry, idx)
    raw_text = entry.get("raw_text")
    if not isinstance(raw_text, str):
        raise ValueError(f"row {idx} is missing string 'raw_text'")
    raw_elapsed = entry.get("elapsed_s", 0.0)
    if isinstance(raw_elapsed, bool) or not isinstance(raw_elapsed, (int, float)):
        raise ValueError(f"row {idx} has invalid 'elapsed_s'")
    elapsed_s = float(raw_elapsed)

    if candidate_counts is not None:
        cands = entry.get("retrieved_candidates")
        if not isinstance(cands, list):
            raise ValueError(f"row {idx} is missing 'retrieved_candidates' list")
        candidate_counts.append(len(cands))

    stored_row = {
        "index": entry.get("index", idx + 1),
        "transport_error": entry.get("transport_error"),
        "parsed": entry.get("parsed"),
        "grade": entry.get("grade"),
    }

    if is_transport_error(raw_text):
        metrics.record_error()
        return {
            "index": entry.get("index", idx + 1),
            "transport_error": True,
            "parsed": False,
            "grade": None,
        }, stored_row

    parsed = parse_json(raw_text)
    if parsed is None:
        metrics.record_parse_failure(elapsed_s)
        return {
            "index": entry.get("index", idx + 1),
            "transport_error": False,
            "parsed": False,
            "grade": None,
        }, stored_row

    if reasoning_words is not None:
        rsn_raw = parsed.get("reasoning")
        rsn = rsn_raw if isinstance(rsn_raw, str) else ""
        reasoning_words.append(len(rsn.split()))

    row_grade = grade_row(expected, parsed, tol=tol)
    metrics.record_row(row_grade, elapsed_s)
    return {
        "index": entry.get("index", idx + 1),
        "transport_error": False,
        "parsed": True,
        "grade": serialize_row_grade(row_grade),
    }, stored_row


def rescore_evidence_data(
    stored: Mapping[str, object],
    *,
    expected_runner: str | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Offline re-grade a parsed NutriBench evidence document using `grade_row` and `RunMetrics`.

    Returns `(recomputed, stored_comparable)` dicts suitable for exact equality
    checking and unified diff reporting.
    """
    if not isinstance(stored, Mapping):
        raise ValueError("stored evidence must be a JSON object")
    stored_runner = stored.get("runner")
    if expected_runner is not None and stored_runner is not None and stored_runner != expected_runner:
        raise ValueError(f"evidence runner {stored_runner!r} does not match expected {expected_runner!r}")
    stored_summary = stored.get("summary")
    if not isinstance(stored_summary, Mapping):
        raise ValueError("stored evidence is missing 'summary' object")
    raw_rows = stored.get("rows")
    if not isinstance(raw_rows, list):
        raise ValueError("stored evidence is missing 'rows' list")

    tol = _validate_tolerance(stored.get("run_config"))
    metrics = RunMetrics()
    track_reasoning = stored_runner == "cot" or "reasoning_words" in stored_summary
    track_candidates = stored_runner == "rag" or "candidates_per_row" in stored_summary
    reasoning_words: list[int] | None = [] if track_reasoning else None
    candidate_counts: list[int] | None = [] if track_candidates else None

    recomputed_rows: list[dict[str, object]] = []
    stored_rows: list[dict[str, object]] = []
    for idx, entry in enumerate(raw_rows):
        recomp_row, orig_row = _rescore_single_row(
            idx,
            entry,
            tol=tol,
            metrics=metrics,
            reasoning_words=reasoning_words,
            candidate_counts=candidate_counts,
        )
        recomputed_rows.append(recomp_row)
        stored_rows.append(orig_row)

    recomputed: dict[str, object] = {
        "summary": build_run_summary(
            metrics,
            reasoning_words=reasoning_words,
            candidate_counts=candidate_counts,
        ),
        "rows": recomputed_rows,
    }
    stored_comparable: dict[str, object] = {
        "summary": dict(stored_summary),
        "rows": stored_rows,
    }
    return recomputed, stored_comparable
