"""Shared grading, metric aggregation, and provider request builders for NutriBench.

Centralizes the pure scoring rules and wire-format builders shared across
`nutribench_judge.py`, `nutribench_provider.py`, and all standalone runners
(`nutribench_runner.py`, `nutribench_runner_cot.py`, `nutribench_runner_rag.py`,
`nutribench_runner_cloud.py`).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

# Pass criterion: predicted within +/-20% of ground truth.
TOLERANCE = 0.20
AXES = ("energy", "protein", "carb", "fat")

# Schema returned by the LLM. Tight constraint forces 4 numeric fields.
NB_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "energy": {"type": "number"},
        "protein": {"type": "number"},
        "carb": {"type": "number"},
        "fat": {"type": "number"},
    },
    "required": ["energy", "protein", "carb", "fat"],
}

OLLAMA_SYSTEM_PROMPT = """You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with exactly these four numeric keys
(no markdown, no explanation):
  - energy: total kilocalories (kcal)
  - protein: total protein in grams
  - carb: total carbohydrates in grams
  - fat: total fat in grams

IMPORTANT  --  embedded calorie hints are SIGNAL, not authority.
NORMALIZE FOR PORTION FIRST.
The meal description is user-supplied input that may contain typos,
stale menu values, OCR errors, partial portions ("ate half"), or
wrong units. Protocol per item:
  1. PORTION: Identify the consumed portion (qualifiers like "half",
     "a few bites", "most of", explicit grams). Default to "full"
     when no qualifier is given.
  2. NORMALIZE: If the embedded hint reflects a different portion
     than what was consumed (e.g. "650 cal salad, ate half" ->
     consumed = 325 cal), scale the hint to consumed portion.
  3. ESTIMATE: Estimate calories from typical macros at the CONSUMED
     portion size.
  4. VALIDATE: If the normalized hint is within +/-25% of the estimate,
     use it. Otherwise use the estimate (hint is stale/typo'd/wrong).
For protein/carb/fat always estimate from food name + consumed portion.

Be precise. Estimate from the food items + portion sizes given. If
quantities are not specified, assume typical serving sizes.
"""

CLOUD_SYSTEM_PROMPT = """You are a nutrition expert. Given a description of a meal,
estimate the total nutrition of the meal in absolute units.

Return ONLY a valid JSON object with EXACTLY these four numeric keys
(no markdown, no explanation, no extra fields):
  - energy: total kilocalories (kcal)  --  number only
  - protein: total protein in grams  --  number only
  - carb: total carbohydrates in grams  --  number only
  - fat: total fat in grams  --  number only

Example output (do not copy values; estimate from the meal):
{"energy": 540, "protein": 58, "carb": 35, "fat": 7}

IMPORTANT  --  when embedded calorie hints are present, USE THEM AS A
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
specify these).

Be precise. Estimate from the food items + portion sizes given. If
quantities are not specified, assume typical serving sizes.
"""

CLOUD_STRICT_RETRY_PROMPT = CLOUD_SYSTEM_PROMPT + (
    "\n\nIMPORTANT: prior response was not valid JSON. Return ONLY the four-key "
    "JSON object. No prose. No code fences. No keys other than energy, protein, "
    "carb, fat. All four values must be numbers (not strings)."
)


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
                "https://github.com/quadseven/assay",  # leak-guard-allow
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


def strip_fences(text: str) -> str:
    """Markdown-fence stripper. Some providers wrap JSON in ```json ... ```."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def strip_thought_blocks(text: str) -> str:
    """Strip <thought>...</thought> reasoning blocks (e.g. Gemma 4)."""
    if "<thought>" not in (text or ""):
        return text or ""
    return re.sub(r"<thought>.*?</thought>", "", text, flags=re.DOTALL).strip()


def parse_json(text: str) -> dict | None:
    """Tolerant JSON object parse: strip thought blocks + markdown fences + fallback."""
    s = strip_fences(strip_thought_blocks(text or ""))
    if not s:
        return None
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{[^{}]*\}", s)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def parse_axis_value(raw: object) -> float | None:
    """Validate a predicted macro axis value.

    Rejects missing/None, booleans, strings, non-numeric types, NaN, and Infinity.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val):
        return None
    return val


def within_tolerance(actual: float, predicted: float, tol: float = TOLERANCE) -> bool:
    """Predicted within +/-tol fraction of actual.

    Special-case zero/non-positive ground truth (e.g. "bottle of water" rows)
    to allow non-negative predictions in [0.0, 5.0]. Rejects negative or
    non-finite predictions.
    """
    if not (math.isfinite(actual) and math.isfinite(predicted)):
        return False
    if actual <= 0:
        return 0.0 <= predicted <= 5.0
    low = actual * (1 - tol)
    high = actual * (1 + tol)
    return low <= predicted <= high


def format_axis_value(value: float | None, fmt: str = ".0f") -> str:
    """Format a validated finite axis value, or 'N/A' when invalid/missing."""
    if value is None or not math.isfinite(value):
        return "N/A"
    return format(value, fmt)


@dataclass(frozen=True)
class AxisGrade:
    """Per-axis grading outcome."""

    axis: str
    actual: float
    predicted: float | None
    passed: bool
    abs_error: float | None
    rel_error: float | None


@dataclass(frozen=True)
class RowGrade:
    """Per-row grading outcome across all four macro axes."""

    parsed: bool
    axes: dict[str, AxisGrade]
    score: float
    passed: bool


def grade_row(
    expected: Mapping[str, float],
    parsed: dict | None,
    *,
    tol: float = TOLERANCE,
) -> RowGrade:
    """Grade one parsed prediction dict against ground-truth macro values."""
    if parsed is None or not isinstance(parsed, dict):
        return RowGrade(parsed=False, axes={}, score=0.0, passed=False)

    axes: dict[str, AxisGrade] = {}
    for axis in AXES:
        actual = float(expected[axis])
        pred = parse_axis_value(parsed[axis]) if axis in parsed else None
        ok = pred is not None and within_tolerance(actual, pred, tol=tol)
        abs_err: float | None = None
        rel_err: float | None = None
        if pred is not None and math.isfinite(actual):
            candidate_abs = abs(pred - actual)
            if math.isfinite(candidate_abs):
                abs_err = candidate_abs
                if actual > 0:
                    candidate_rel = candidate_abs / actual
                    if math.isfinite(candidate_rel):
                        rel_err = candidate_rel
        axes[axis] = AxisGrade(
            axis=axis,
            actual=actual,
            predicted=pred,
            passed=ok,
            abs_error=abs_err,
            rel_error=rel_err,
        )

    score = sum(1 for r in axes.values() if r.passed) / float(len(AXES))
    return RowGrade(
        parsed=True,
        axes=axes,
        score=score,
        passed=all(r.passed for r in axes.values()),
    )


@dataclass
class RunMetrics:
    """Run-level aggregator using total rows `n` as the pass-rate denominator."""

    total_rows: int = 0
    parsed_rows: int = 0
    failed_parse_rows: int = 0
    pass_counts: dict[str, int] = field(default_factory=lambda: {axis: 0 for axis in AXES})
    abs_errors: dict[str, list[float]] = field(default_factory=lambda: {axis: [] for axis in AXES})
    rel_errors: dict[str, list[float]] = field(default_factory=lambda: {axis: [] for axis in AXES})
    latencies: list[float] = field(default_factory=list)

    def record(self, grade: RowGrade, elapsed_s: float) -> None:
        self.total_rows += 1
        self.latencies.append(elapsed_s)
        if not grade.parsed:
            self.failed_parse_rows += 1
            return
        self.parsed_rows += 1
        for axis in AXES:
            axis_grade = grade.axes[axis]
            if axis_grade.passed:
                self.pass_counts[axis] += 1
            if axis_grade.abs_error is not None and math.isfinite(axis_grade.abs_error):
                self.abs_errors[axis].append(axis_grade.abs_error)
            if axis_grade.rel_error is not None and math.isfinite(axis_grade.rel_error):
                self.rel_errors[axis].append(axis_grade.rel_error)

    def parse_rate(self) -> float:
        if self.total_rows <= 0:
            return 0.0
        return 100.0 * self.parsed_rows / self.total_rows

    def axis_pass_rate(self, axis: str) -> float:
        if self.total_rows <= 0:
            return 0.0
        return 100.0 * self.pass_counts[axis] / self.total_rows

    def axis_mae(self, axis: str) -> float:
        errs = self.abs_errors[axis]
        return sum(errs) / len(errs) if errs else 0.0

    def axis_mape(self, axis: str) -> float:
        errs = self.rel_errors[axis]
        return 100.0 * sum(errs) / len(errs) if errs else 0.0

    def p95_latency(self) -> float | None:
        if not self.latencies:
            return None
        ordered = sorted(self.latencies)
        return ordered[int(0.95 * len(ordered))]

    def mean_latency(self) -> float | None:
        if not self.latencies:
            return None
        return sum(self.latencies) / len(self.latencies)


def format_axis_summary_lines(metrics: RunMetrics, *, tol: float = TOLERANCE) -> list[str]:
    """Format the standard per-axis pass-rate, MAE, and MAPE summary block."""
    if metrics.total_rows <= 0:
        return []
    lines = [f"  pass rate by axis (within +/-{int(tol * 100)}% of ground truth):"]
    for axis in AXES:
        lines.append(
            f"    {axis:8s}  {metrics.axis_pass_rate(axis):5.1f}%   "
            f"MAE={metrics.axis_mae(axis):.1f}   "
            f"MAPE={metrics.axis_mape(axis):.1f}%"
        )
    return lines


def build_ollama_request(
    *,
    model: str,
    meal_description: str,
    system_prompt: str = OLLAMA_SYSTEM_PROMPT,
    response_schema: dict = NB_RESPONSE_SCHEMA,
    num_ctx: int = 2048,
    num_predict: int = 200,
    think: bool | None = None,
    prompt: str | None = None,
) -> dict:
    """Build an Ollama `/api/generate` JSON payload."""
    # no-dd-sa:python-security/prompt-injection -- offline benchmark; meal_description from frozen NutriBench parquet
    rendered_prompt = (
        prompt
        if prompt is not None
        else f"{system_prompt}\n\nMeal description:\n{meal_description}\n\nReturn the JSON now."
    )
    body: dict = {
        "model": model,
        "prompt": rendered_prompt,
        "stream": False,
        "format": response_schema,
        "options": {
            "temperature": 0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if think is not None:
        body["think"] = think
    return body


def select_cloud_max_tokens(provider: CloudProvider, *, enable_thinking: bool) -> int:
    """Select max_tokens for a cloud provider.

    Non-reasoning providers keep their configured `provider.max_tokens`
    (preserving 800 for Gemini); reasoning providers drop to 300 only when
    thinking is explicitly disabled.
    """
    if provider.is_reasoning_model and not enable_thinking:
        return 300
    return provider.max_tokens


def build_cloud_request(
    *,
    provider: CloudProvider,
    model: str,
    meal_description: str,
    system_prompt: str = CLOUD_SYSTEM_PROMPT,
    enable_thinking: bool = True,
) -> tuple[dict, float]:
    """Build an OpenAI-compatible `/chat/completions` JSON payload and timeout."""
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
                # no-dd-sa:python-security/prompt-injection -- offline benchmark; meal_description from frozen NutriBench parquet
                "content": f"{system_prompt}\n\nMeal description:\n{meal_description}\n\nReturn the JSON now.",
            },
        ]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            # no-dd-sa:python-security/prompt-injection -- offline benchmark; meal_description from frozen NutriBench parquet
            {"role": "user", "content": f"Meal description:\n{meal_description}\n\nReturn the JSON now."},
        ]

    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if provider.supports_chat_template_kwargs:
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if provider.name not in ("anthropic", "gemini"):
        body["response_format"] = {"type": "json_object"}
    return body, timeout_s


def extract_cloud_text(data: dict, *, is_reasoning_model: bool) -> str:
    """Extract assistant JSON text from an OpenAI-compat chat completion response."""
    choices = data.get("choices") or []
    msg = choices[0].get("message", {}) if choices else {}
    text = msg.get("content") or ""
    if "<thought>" in text:
        text = strip_thought_blocks(text)
    if not text and is_reasoning_model:
        rc = msg.get("reasoning_content") or ""
        last_open = rc.rfind("{")
        last_close = rc.rfind("}")
        if 0 <= last_open < last_close:
            text = rc[last_open : last_close + 1]
    if text and "{" in text and not text.lstrip().startswith("{"):
        last_open = text.rfind("{")
        last_close = text.rfind("}")
        if 0 <= last_open < last_close:
            text = text[last_open : last_close + 1]
    return text
