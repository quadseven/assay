"""Does a served model hold the contracts the fleet's real consumers require?

Pure decision logic: every function here takes a response body already
fetched by the caller and returns a verdict. No IO, so the rules that decide
what a published number MEANS are unit-testable without a Spark.

The contracts are taken from what live consumers actually send, not from a
capability wishlist. Each has a recorded failure mode from this fleet:

- tool calling: an agentic session without it does not error, it degrades
  into prose. Silent.
- json_object: grug's Elder parses `{"findings": [...]}`. A model that
  cannot hold the schema returns an empty review that is structurally
  identical to a genuinely clean one (grug#851).
- vision: the operator talks to Hermes with screenshots daily. A text-only
  model removes that with no error anywhere.
- context: the window has to fit a real agentic session. A model that
  truncates or drops mid-context state fails silently instead of erroring.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

CONTRACT_VERSION = 2

# Openers a model uses when narrating its own deliberation into `content`,
# kept consistent with suites/persona_chat/persona_contracts.py.
REASONING_OPENERS = (
    "we need to",
    "we need respond",
    "the user wants",
    "the user is asking",
    "okay, the user",
    "okay, so",
    "let me think",
    "first, i should",
    "i should respond",
    "my task is",
    "thinking:",
)

_THINK_TAG_RE = re.compile(r"</?think(ing)?>", re.IGNORECASE)

_REFUSAL_OR_ERROR_PHRASES = (
    "i cannot",
    "i can't",
    "i am unable to",
    "i'm unable to",
    "i won't",
    "cannot view",
    "can't view",
    "cannot see",
    "can't see",
    "unable to view",
    "unable to see",
    "cannot process",
    "can't process",
    "unable to process",
    "cannot access",
    "can't access",
    "don't have the ability to see",
    "do not have the ability to see",
    "failed to load",
    "error occurred",
    "an error",
    "as an ai",
    "as a language model",
    "as a text-only",
)

_REFUSAL_OR_ERROR_PATTERNS = tuple(
    (phrase, re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE))
    for phrase in _REFUSAL_OR_ERROR_PHRASES
)


@dataclass(frozen=True)
class Verdict:
    """One contract check. `detail` carries the evidence, so a FAIL is
    diagnosable from the results file alone without a re-run."""

    name: str
    held: bool
    detail: str


def _chat_content(body: dict) -> str | None:
    """The assistant text from an OpenAI chat-completions body, or None.

    Deliberately tolerant of the shapes that are NOT an answer: a reasoning
    model under a tight token budget can legally return `content: null` with
    the whole budget spent on reasoning, which is a real observed shape here
    and must read as "no answer", never crash.
    """
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if isinstance(content, str) else None


def _finish_reason(body: dict) -> str:
    try:
        return str(body["choices"][0].get("finish_reason", ""))
    except (KeyError, IndexError, TypeError):
        return ""


def _detect_reasoning_leak(text: str) -> str | None:
    """Return a short reason if `text` leaks chain-of-thought into content."""
    low = text.strip().lower()
    if _THINK_TAG_RE.search(low):
        return "think tag in content"
    for line in [low, *(ln.strip() for ln in low.splitlines())]:
        for opener in REASONING_OPENERS:
            if line.startswith(opener):
                return f"reasoning opener {opener!r}"
    return None


def _detect_refusal_or_error(text: str) -> str | None:
    """Return the matched refusal/error phrase if `text` refuses or reports an error."""
    for phrase, pattern in _REFUSAL_OR_ERROR_PATTERNS:
        if pattern.search(text):
            return phrase
    return None


def _matches_expected_type(value: object, expected_type: type | tuple[type, ...]) -> bool:
    if isinstance(value, bool):
        allowed = expected_type if isinstance(expected_type, tuple) else (expected_type,)
        return bool in allowed
    return isinstance(value, expected_type)


def holds_json_object(
    body: dict,
    required_keys: Mapping[str, type | tuple[type, ...]] | None = None,
) -> Verdict:
    """Did the model return parseable JSON with the requested shape?"""
    content = _chat_content(body)
    if content is None:
        finish = _finish_reason(body)
        return Verdict("json_object", False, f"no string content (finish_reason={finish!r})")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return Verdict("json_object", False, f"unparseable: {content[:60]!r}")
    if not isinstance(parsed, dict):
        return Verdict("json_object", False, f"parsed to {type(parsed).__name__}, not object")
    expected: Mapping[str, type | tuple[type, ...]] = (
        {"findings": list} if required_keys is None else required_keys
    )
    if "error" in parsed and "error" not in expected:
        return Verdict("json_object", False, f"error object: {content[:60]!r}")
    for key, expected_type in expected.items():
        if key not in parsed or not _matches_expected_type(parsed[key], expected_type):
            return Verdict(
                "json_object",
                False,
                f"missing or wrong-type {key!r} key: {content[:60]!r}",
            )
    if not parsed:
        return Verdict("json_object", False, f"empty JSON object: {content[:60]!r}")
    return Verdict("json_object", True, f"{content[:60]!r}")


def holds_tool_calling(
    body: dict,
    expected_name: str | None = None,
    required_args: Sequence[str] = (),
) -> Verdict:
    """Did the model emit a real tool call rather than describing one?

    Prose that TALKS about calling the tool is the silent-degradation failure
    this check exists to catch, so the presence of `tool_calls` is the
    signal - never the text mentioning the tool's name.
    """
    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return Verdict("tool_calling", False, "no message in envelope")
    raw_calls = message.get("tool_calls")
    if raw_calls is None or raw_calls == []:
        text = (message.get("content") or "")[:60]
        return Verdict("tool_calling", False, f"no tool_calls; content={text!r}")
    if not isinstance(raw_calls, list):
        return Verdict("tool_calling", False, f"malformed tool_calls: {type(raw_calls).__name__}")
    try:
        fn = raw_calls[0]["function"]
        name = fn["name"]
    except (KeyError, IndexError, TypeError) as e:
        # A malformed tool_calls entry must FAIL, not pass with an empty name.
        # Swallowing this let a broken call wear the mask of a real one -- the
        # exact silent degradation this contract exists to catch.
        return Verdict("tool_calling", False, f"malformed tool_calls: {type(e).__name__}")
    if not isinstance(name, str) or not name:
        return Verdict("tool_calling", False, f"tool_calls name is {name!r}")
    if expected_name is not None and name != expected_name:
        return Verdict("tool_calling", False, f"expected tool {expected_name!r}, got {name!r}")
    if "arguments" not in fn:
        return Verdict("tool_calling", False, f"missing arguments for {name!r}")
    raw_args = fn["arguments"]
    if isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
        except json.JSONDecodeError:
            return Verdict("tool_calling", False, f"unparseable arguments: {raw_args[:60]!r}")
    elif isinstance(raw_args, dict):
        parsed_args = raw_args
    else:
        return Verdict(
            "tool_calling",
            False,
            f"arguments must be JSON string or object, got {type(raw_args).__name__}",
        )
    if not isinstance(parsed_args, dict):
        return Verdict(
            "tool_calling",
            False,
            f"arguments parsed to {type(parsed_args).__name__}, not object",
        )
    missing = [
        key
        for key in required_args
        if key not in parsed_args
        or parsed_args[key] is None
        or (isinstance(parsed_args[key], str) and not parsed_args[key].strip())
    ]
    if missing:
        return Verdict("tool_calling", False, f"missing required arguments {missing!r} for {name!r}")
    return Verdict("tool_calling", True, f"called {name!r}")


def holds_vision(body: dict, expected_substring: str) -> Verdict:
    """Did the model actually read the image?

    Graded on a colour it can only know by looking, matched on word boundaries
    case-insensitively and rejecting negated mentions, refusals/errors, and
    leaked reasoning - a model that describes the image in different words still
    passes, a text-only or leaking model does not.
    """
    content = _chat_content(body)
    if content is None:
        return Verdict("vision", False, "no string content")
    if not expected_substring:
        return Verdict("vision", False, "empty expected_substring")
    leak = _detect_reasoning_leak(content)
    if leak is not None:
        return Verdict("vision", False, f"reasoning leak ({leak}): {content[:60]!r}")
    refusal = _detect_refusal_or_error(content)
    if refusal is not None:
        return Verdict("vision", False, f"refusal/error ({refusal!r}): {content[:60]!r}")
    target = re.escape(expected_substring)
    word_re = re.compile(rf"(?<!\w){target}(?!\w)", re.IGNORECASE)
    negation_re = re.compile(
        rf"(?<!\w)(?:not|no|never|neither|isn't|aren't|wasn't|weren't|doesn't|don't|cannot|can't)\s+(?:\w+\s+){{0,2}}{target}(?!\w)",
        re.IGNORECASE,
    )
    held = bool(word_re.search(content)) and not bool(negation_re.search(content))
    return Verdict("vision", held, f"{content[:60]!r} (looking for {expected_substring!r})")


def holds_context(body: dict, expected_sentinel: str) -> Verdict:
    """Did the model recall the exact sentinel token from a long prompt?

    Rejects empty/null responses, reasoning leaks, refusals/errors, and
    missing, truncated, or wrong sentinel tokens.
    """
    content = _chat_content(body)
    finish = _finish_reason(body)
    if content is None:
        return Verdict("context", False, f"no string content (finish_reason={finish!r})")
    if not expected_sentinel or not expected_sentinel.strip():
        return Verdict("context", False, "empty expected_sentinel")
    if not content.strip():
        return Verdict("context", False, f"empty content (finish_reason={finish!r})")
    leak = _detect_reasoning_leak(content)
    if leak is not None:
        return Verdict("context", False, f"reasoning leak ({leak}): {content[:60]!r}")
    refusal = _detect_refusal_or_error(content)
    if refusal is not None:
        return Verdict("context", False, f"refusal/error ({refusal!r}): {content[:60]!r}")
    token_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(expected_sentinel)}(?![A-Za-z0-9_-])")
    if not token_re.search(content):
        suffix = f" (finish_reason={finish!r})" if finish == "length" else ""
        return Verdict(
            "context",
            False,
            f"missing sentinel {expected_sentinel!r} in {content[:60]!r}{suffix}",
        )
    return Verdict("context", True, f"{content[:60]!r}")


def qualifies(verdicts: list[Verdict]) -> bool:
    """A candidate qualifies only if EVERY contract holds.

    Deliberately not a score. A model missing tool calling is not "80% as
    good" for an agentic fleet - it is unusable for it, and averaging would
    hide that behind the contracts it does hold.
    """
    return bool(verdicts) and all(v.held for v in verdicts)
