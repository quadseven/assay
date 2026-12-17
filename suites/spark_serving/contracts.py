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

CONTRACT_VERSION = 3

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
    "don't see an image",
    "do not see an image",
    "don't see any image",
    "do not see any image",
    "there is no image",
    "no image attached",
    "no image provided",
    "no image was provided",
    "no image is attached",
    "no image included",
    "no image found",
    "without an image",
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

_VISION_HEDGE_PHRASES = (
    "not sure",
    "unsure",
    "i'll guess",
    "i will guess",
    "my guess",
    "guessing",
    "could be",
    "might be",
    "maybe",
    "perhaps",
    "possibly",
    "probably",
    "assuming",
    "cannot tell",
    "can't tell",
    "unable to tell",
    "unable to determine",
)

_VISION_HEDGE_PATTERNS = tuple(
    (phrase, re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE))
    for phrase in _VISION_HEDGE_PHRASES
)

_COLOR_WORDS = (
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "purple",
    "violet",
    "pink",
    "black",
    "white",
    "gray",
    "grey",
    "brown",
    "cyan",
    "magenta",
    "teal",
)

_COLOR_ALT = "|".join(_COLOR_WORDS)
_COLOR_WORD_RE = re.compile(rf"(?<!\w)(?:{_COLOR_ALT})(?!\w)", re.IGNORECASE)
_MULTI_COLOR_DISJUNCTION_RE = re.compile(
    rf"(?<!\w)(?:{_COLOR_ALT})(?!\w)(?:\s*,\s*(?:{_COLOR_ALT})(?!\w))*(?:\s*,?\s+\bor\b\s+|\s*/\s*)(?:{_COLOR_ALT})(?!\w)",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=\?)\s*|[.!;\n,]+|\b(?:but|however|rather)\b", re.IGNORECASE)
_NEGATION_WORD_RE = re.compile(
    r"(?<!\w)(?:not|no|never|neither|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|cannot|can't|won't|wouldn't|hardly|barely)(?!\w)",
    re.IGNORECASE,
)

_CONTEXT_FILLER_PATTERNS = (
    re.compile(r"(?<!\w)Record\s+\d+:", re.IGNORECASE),
    re.compile(r"routine\s+archival\s+filler", re.IGNORECASE),
    re.compile(r"IMPORTANT\s+SENTINEL\s+TOKEN:", re.IGNORECASE),
    re.compile(r"Read\s+the\s+following\s+log\s+archive", re.IGNORECASE),
)
_SENTINEL_LIKE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])[A-Z]{2,}(?:-[A-Z0-9]{2,}){2,}(?![A-Za-z0-9_-])")


@dataclass(frozen=True)
class Verdict:
    """One contract check. `detail` carries the evidence, so a FAIL is
    diagnosable from the results file alone without a re-run."""

    name: str
    held: bool
    detail: str


def _normalize_apostrophes(text: str) -> str:
    """Normalize curly single quotes/apostrophes to straight ASCII apostrophes."""
    return text.replace("\u2019", "'").replace("\u2018", "'")


def _reject_json_constant(constant: str) -> object:
    """Reject non-RFC-8259 JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"non-standard JSON constant {constant!r}")


def _loads_strict_json(raw: str) -> object:
    return json.loads(raw, parse_constant=_reject_json_constant)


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
    norm = _normalize_apostrophes(text)
    for phrase, pattern in _REFUSAL_OR_ERROR_PATTERNS:
        if pattern.search(norm):
            return phrase
    return None


def _detect_vision_hedge(text: str) -> str | None:
    """Return the matched hedge phrase if `text` guesses or expresses uncertainty."""
    norm = _normalize_apostrophes(text)
    for phrase, pattern in _VISION_HEDGE_PATTERNS:
        if pattern.search(norm):
            return phrase
    return None


def _detect_nested_refusal_or_error(value: object) -> str | None:
    """Recursively inspect nested JSON values for refusal strings or error objects."""
    if isinstance(value, str):
        refusal = _detect_refusal_or_error(value)
        if refusal is not None:
            return f"refusal/error string ({refusal!r})"
        return None
    if isinstance(value, dict):
        if "error" in value:
            return "nested error object"
        for child in value.values():
            nested = _detect_nested_refusal_or_error(child)
            if nested is not None:
                return nested
        return None
    if isinstance(value, list):
        for item in value:
            nested = _detect_nested_refusal_or_error(item)
            if nested is not None:
                return nested
        return None
    return None


def _matches_expected_type(value: object, expected_type: type | tuple[type, ...]) -> bool:
    if isinstance(value, bool):
        allowed = expected_type if isinstance(expected_type, tuple) else (expected_type,)
        return bool in allowed
    return isinstance(value, expected_type)


def _exact_value_equals(actual: object, expected: object) -> bool:
    """Compare JSON values without treating bool as equal to int (True == 1)."""
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _exact_value_equals(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _exact_value_equals(actual[k], expected[k]) for k in actual
        )
    return actual == expected


def _clause_negates_match(clause: str, match_start: int) -> bool:
    """Return True if a negation token precedes match_start within the same clause."""
    prefix = clause[:match_start]
    return bool(_NEGATION_WORD_RE.search(prefix))


def _check_json_required_keys(
    parsed: dict,
    expected: Mapping[str, type | tuple[type, ...]],
    content: str,
) -> Verdict | None:
    """Validate required JSON keys, types, and nested refusal/error items."""
    for key, expected_type in expected.items():
        if key not in parsed or not _matches_expected_type(parsed[key], expected_type):
            return Verdict(
                "json_object",
                False,
                f"missing or wrong-type {key!r} key: {content[:60]!r}",
            )
        if isinstance(parsed[key], list):
            nested_issue = _detect_nested_refusal_or_error(parsed[key])
            if nested_issue is not None:
                return Verdict(
                    "json_object",
                    False,
                    f"invalid item in {key!r} ({nested_issue}): {content[:60]!r}",
                )
    return None


def _check_json_min_list_items(
    parsed: dict,
    min_list_items: Mapping[str, int] | None,
    content: str,
) -> Verdict | None:
    """Validate minimum list lengths when `min_list_items` is specified."""
    if not min_list_items:
        return None
    for key, min_count in min_list_items.items():
        val = parsed.get(key)
        if not isinstance(val, list) or len(val) < min_count:
            return Verdict(
                "json_object",
                False,
                f"expected at least {min_count} item(s) in {key!r}: {content[:60]!r}",
            )
    return None


def holds_json_object(
    body: dict,
    required_keys: Mapping[str, type | tuple[type, ...]] | None = None,
    *,
    min_list_items: Mapping[str, int] | None = None,
) -> Verdict:
    """Did the model return strict RFC-8259 JSON with the requested shape?"""
    content = _chat_content(body)
    if content is None:
        finish = _finish_reason(body)
        return Verdict("json_object", False, f"no string content (finish_reason={finish!r})")
    try:
        parsed = _loads_strict_json(content)
    except json.JSONDecodeError:
        return Verdict("json_object", False, f"unparseable: {content[:60]!r}")
    except ValueError as e:
        return Verdict("json_object", False, f"unparseable ({e}): {content[:60]!r}")
    if not isinstance(parsed, dict):
        return Verdict("json_object", False, f"parsed to {type(parsed).__name__}, not object")
    expected: Mapping[str, type | tuple[type, ...]] = (
        {"findings": list} if required_keys is None else required_keys
    )
    if "error" in parsed and "error" not in expected:
        return Verdict("json_object", False, f"error object: {content[:60]!r}")
    failure = _check_json_required_keys(parsed, expected, content) or _check_json_min_list_items(
        parsed, min_list_items, content
    )
    if failure is not None:
        return failure
    if not parsed:
        return Verdict("json_object", False, f"empty JSON object: {content[:60]!r}")
    return Verdict("json_object", True, f"{content[:60]!r}")


def _extract_tool_call_name_and_args(
    call: object,
    idx: int,
    expected_name: str | None,
) -> tuple[str | None, dict | None, str | None]:
    """Extract and parse `(name, parsed_args, error_detail)` from one `tool_calls` entry."""
    try:
        if not isinstance(call, dict):
            raise TypeError("tool call entry must be a dict")
        fn = call["function"]
        if not isinstance(fn, dict):
            raise TypeError("tool call function must be a dict")
        name = fn["name"]
    except (KeyError, IndexError, TypeError) as e:
        return None, None, f"malformed tool_calls[{idx}]: {type(e).__name__}"
    if not isinstance(name, str) or not name:
        return None, None, f"tool_calls[{idx}] name is {name!r}"
    if expected_name is not None and name != expected_name:
        return None, None, f"expected tool {expected_name!r}, got {name!r}"
    if "arguments" not in fn:
        return None, None, f"missing arguments for {name!r}"
    parsed_args, err = _parse_tool_call_arguments(fn["arguments"])
    if err is not None:
        return None, None, err
    return name, parsed_args, None


def _parse_tool_call_arguments(raw_args: object) -> tuple[dict | None, str | None]:
    """Parse tool call `arguments` from a JSON string or dict."""
    if isinstance(raw_args, str):
        try:
            parsed_args = _loads_strict_json(raw_args)
        except (json.JSONDecodeError, ValueError):
            return None, f"unparseable arguments: {raw_args[:60]!r}"
    elif isinstance(raw_args, dict):
        parsed_args = raw_args
    else:
        return None, f"arguments must be JSON string or object, got {type(raw_args).__name__}"
    if not isinstance(parsed_args, dict):
        return None, f"arguments parsed to {type(parsed_args).__name__}, not object"
    return parsed_args, None


def _collect_required_arg_names(
    required_args: Sequence[str],
    arg_types: Mapping[str, type | tuple[type, ...]] | None,
    expected_args: Mapping[str, object] | None,
    item_schemas: Mapping[str, Mapping[str, type | tuple[type, ...]]] | None,
) -> list[str]:
    """Return ordered unique argument names required by any constraint."""
    all_required = list(required_args)
    for extra in (arg_types, expected_args, item_schemas):
        if extra:
            for key in extra:
                if key not in all_required:
                    all_required.append(key)
    return all_required


def _find_missing_tool_args(parsed_args: dict, all_required: Sequence[str]) -> list[str]:
    """Return required argument names that are absent, null, blank, or empty lists."""
    return [
        key
        for key in all_required
        if key not in parsed_args
        or parsed_args[key] is None
        or (isinstance(parsed_args[key], str) and not parsed_args[key].strip())
        or (isinstance(parsed_args[key], list) and len(parsed_args[key]) == 0)
    ]


def _check_tool_arg_types(
    name: str,
    parsed_args: dict,
    arg_types: Mapping[str, type | tuple[type, ...]] | None,
) -> str | None:
    """Validate tool argument value types against `arg_types`."""
    if not arg_types:
        return None
    for key, expected_type in arg_types.items():
        if not _matches_expected_type(parsed_args[key], expected_type):
            return f"wrong type for argument {key!r} in {name!r}: got {type(parsed_args[key]).__name__}"
    return None


def _check_tool_item_entry(
    name: str,
    key: str,
    item_idx: int,
    item: object,
    schema: Mapping[str, type | tuple[type, ...]],
) -> str | None:
    """Validate one object item inside a tool list argument against `schema`."""
    if not isinstance(item, dict):
        return f"argument {key!r}[{item_idx}] in {name!r} must be an object, got {type(item).__name__}"
    for field, field_type in schema.items():
        if field not in item or item[field] is None:
            return f"missing field {field!r} in {key!r}[{item_idx}] for {name!r}"
        if not _matches_expected_type(item[field], field_type):
            return f"wrong type for {key!r}[{item_idx}].{field} in {name!r}: got {type(item[field]).__name__}"
        if isinstance(item[field], str) and not item[field].strip():
            return f"empty string for {key!r}[{item_idx}].{field} in {name!r}"
    return None


def _check_tool_item_schemas(
    name: str,
    parsed_args: dict,
    item_schemas: Mapping[str, Mapping[str, type | tuple[type, ...]]] | None,
) -> str | None:
    """Validate list-of-objects tool arguments against `item_schemas`."""
    if not item_schemas:
        return None
    for key, schema in item_schemas.items():
        items = parsed_args[key]
        if not isinstance(items, list) or not items:
            return f"argument {key!r} in {name!r} must be a non-empty list of objects"
        for item_idx, item in enumerate(items):
            err = _check_tool_item_entry(name, key, item_idx, item, schema)
            if err is not None:
                return err
    return None


def _check_tool_expected_args(
    name: str,
    parsed_args: dict,
    expected_args: Mapping[str, object] | None,
) -> str | None:
    """Validate exact expected argument values against `expected_args`."""
    if not expected_args:
        return None
    for key, expected_val in expected_args.items():
        if not _exact_value_equals(parsed_args[key], expected_val):
            return f"unexpected value for argument {key!r} in {name!r}: got {parsed_args[key]!r}"
    return None


def _validate_single_tool_call(
    call: object,
    idx: int,
    *,
    expected_name: str | None,
    required_args: Sequence[str],
    arg_types: Mapping[str, type | tuple[type, ...]] | None,
    expected_args: Mapping[str, object] | None,
    item_schemas: Mapping[str, Mapping[str, type | tuple[type, ...]]] | None,
) -> tuple[str | None, str | None]:
    """Validate one element of `tool_calls`. Returns (name, error_detail)."""
    name, parsed_args, err = _extract_tool_call_name_and_args(call, idx, expected_name)
    if err is not None:
        return None, err
    assert name is not None and parsed_args is not None

    all_required = _collect_required_arg_names(required_args, arg_types, expected_args, item_schemas)
    missing = _find_missing_tool_args(parsed_args, all_required)
    if missing:
        return None, f"missing required arguments {missing!r} for {name!r}"

    err = (
        _check_tool_arg_types(name, parsed_args, arg_types)
        or _check_tool_item_schemas(name, parsed_args, item_schemas)
        or _check_tool_expected_args(name, parsed_args, expected_args)
    )
    if err is not None:
        return None, err
    return name, None


def holds_tool_calling(
    body: dict,
    expected_name: str | None = None,
    required_args: Sequence[str] = (),
    *,
    arg_types: Mapping[str, type | tuple[type, ...]] | None = None,
    expected_args: Mapping[str, object] | None = None,
    item_schemas: Mapping[str, Mapping[str, type | tuple[type, ...]]] | None = None,
) -> Verdict:
    """Did the model emit a real, well-typed tool call without leaking reasoning?

    Prose that TALKS about calling the tool is the silent-degradation failure
    this check exists to catch, so the presence of `tool_calls` is the
    signal - never the text mentioning the tool's name. Every element of
    `tool_calls` is validated, and `message["content"]` is checked for leaked
    chain-of-thought even when a tool call is present.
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
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        leak = _detect_reasoning_leak(content)
        if leak is not None:
            return Verdict("tool_calling", False, f"reasoning leak ({leak}): {content[:60]!r}")

    names: list[str] = []
    for idx, call in enumerate(raw_calls):
        name, error = _validate_single_tool_call(
            call,
            idx,
            expected_name=expected_name,
            required_args=required_args,
            arg_types=arg_types,
            expected_args=expected_args,
            item_schemas=item_schemas,
        )
        if error is not None:
            return Verdict("tool_calling", False, error)
        assert name is not None
        names.append(name)
    if len(names) == 1:
        return Verdict("tool_calling", True, f"called {names[0]!r}")
    return Verdict("tool_calling", True, f"called {names!r}")


def _check_vision_clauses(norm: str, content: str, expected_substring: str) -> Verdict:
    """Check clauses in normalized vision text for an unnegated, single-color target match."""
    target = re.escape(expected_substring)
    target_lower = expected_substring.lower()
    word_re = re.compile(rf"(?<!\w){target}(?!\w)", re.IGNORECASE)
    post_negation_re = re.compile(
        rf"(?<!\w){target}(?!\w)\s*(?:\?|[-:,]\s*(?:no|nope|nah)(?!\w))",
        re.IGNORECASE,
    )
    if post_negation_re.search(norm):
        return Verdict(
            "vision", False, f"negated mention: {content[:60]!r} (looking for {expected_substring!r})"
        )

    has_positive_clause = False
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        stripped = clause.strip()
        if not stripped or stripped.endswith("?"):
            continue
        match = word_re.search(stripped)
        if match is None or _clause_negates_match(stripped, match.start()):
            continue
        other_colors = {c.lower() for c in _COLOR_WORD_RE.findall(stripped) if c.lower() != target_lower}
        if other_colors:
            return Verdict("vision", False, f"multi-color mention: {content[:60]!r}")
        has_positive_clause = True

    return Verdict("vision", has_positive_clause, f"{content[:60]!r} (looking for {expected_substring!r})")


def holds_vision(body: dict, expected_substring: str) -> Verdict:
    """Did the model actually read the image?

    Graded on a colour it can only know by looking, matched on word boundaries
    case-insensitively and rejecting negated mentions, post-target negations,
    multi-color hedges, refusals/errors, and leaked reasoning, while allowing
    positive contrast clauses such as "It is not dark red, it is bright red."
    """
    content = _chat_content(body)
    if content is None:
        return Verdict("vision", False, "no string content")
    if not expected_substring:
        return Verdict("vision", False, "empty expected_substring")
    norm = _normalize_apostrophes(content)
    leak = _detect_reasoning_leak(norm)
    if leak is not None:
        return Verdict("vision", False, f"reasoning leak ({leak}): {content[:60]!r}")
    refusal = _detect_refusal_or_error(norm)
    if refusal is not None:
        return Verdict("vision", False, f"refusal/error ({refusal!r}): {content[:60]!r}")
    hedge = _detect_vision_hedge(norm)
    if hedge is not None:
        return Verdict("vision", False, f"hedge ({hedge!r}): {content[:60]!r}")
    if _MULTI_COLOR_DISJUNCTION_RE.search(norm):
        return Verdict("vision", False, f"multi-color hedge: {content[:60]!r}")
    return _check_vision_clauses(norm, content, expected_substring)


def _check_context_preamble(
    content: str | None,
    finish: object,
    expected_sentinel: str,
) -> tuple[str | None, Verdict | None]:
    """Validate context response content before sentinel matching; return `(norm, failure)`."""
    if content is None:
        return None, Verdict("context", False, f"no string content (finish_reason={finish!r})")
    if not expected_sentinel or not expected_sentinel.strip():
        return None, Verdict("context", False, "empty expected_sentinel")
    if not content.strip():
        return None, Verdict("context", False, f"empty content (finish_reason={finish!r})")
    norm = _normalize_apostrophes(content)
    leak = _detect_reasoning_leak(norm)
    if leak is not None:
        return None, Verdict("context", False, f"reasoning leak ({leak}): {content[:60]!r}")
    refusal = _detect_refusal_or_error(norm)
    if refusal is not None:
        return None, Verdict("context", False, f"refusal/error ({refusal!r}): {content[:60]!r}")
    for filler_re in _CONTEXT_FILLER_PATTERNS:
        if filler_re.search(content):
            return None, Verdict("context", False, f"echoed prompt filler: {content[:60]!r}")
    return norm, None


def _has_positive_sentinel_clause(norm: str, token_re: re.Pattern[str]) -> bool:
    """Return True if at least one non-question, non-negated clause contains `token_re`."""
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        stripped = clause.strip()
        if not stripped or stripped.endswith("?"):
            continue
        match = token_re.search(stripped)
        if match is not None and not _clause_negates_match(stripped, match.start()):
            return True
    return False


def holds_context(body: dict, expected_sentinel: str) -> Verdict:
    """Did the model recall the exact sentinel token from a long prompt?

    Rejects empty/null responses, reasoning leaks, refusals/errors, echoed
    log-archive filler, multi-candidate guesses, negated sentinels, and
    missing, truncated, or wrong sentinel tokens.
    """
    content = _chat_content(body)
    finish = _finish_reason(body)
    norm, failure = _check_context_preamble(content, finish, expected_sentinel)
    if failure is not None:
        return failure
    assert content is not None and norm is not None

    token_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(expected_sentinel)}(?![A-Za-z0-9_-])")
    if not token_re.search(content):
        suffix = f" (finish_reason={finish!r})" if finish == "length" else ""
        return Verdict(
            "context",
            False,
            f"missing sentinel {expected_sentinel!r} in {content[:60]!r}{suffix}",
        )

    other_sentinels = {tok for tok in _SENTINEL_LIKE_TOKEN_RE.findall(content) if tok != expected_sentinel}
    if other_sentinels:
        return Verdict("context", False, f"multiple candidate sentinels: {content[:60]!r}")

    post_negation_re = re.compile(
        rf"(?<![A-Za-z0-9_-]){re.escape(expected_sentinel)}(?![A-Za-z0-9_-])\s*(?:\?|[-:,]\s*(?:no|nope|nah)(?!\w))",
        re.IGNORECASE,
    )
    if post_negation_re.search(norm) or not _has_positive_sentinel_clause(norm, token_re):
        return Verdict("context", False, f"negated sentinel: {content[:60]!r}")
    return Verdict("context", True, f"{content[:60]!r}")


def qualifies(verdicts: list[Verdict]) -> bool:
    """A candidate qualifies only if EVERY contract holds.

    Deliberately not a score. A model missing tool calling is not "80% as
    good" for an agentic fleet - it is unusable for it, and averaging would
    hide that behind the contracts it does hold.
    """
    return bool(verdicts) and all(v.held for v in verdicts)
