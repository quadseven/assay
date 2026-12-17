"""The contract rules decide what every published spark_serving number means,
so they are pinned at their boundaries -- especially the shapes that look like
success and are not."""

from __future__ import annotations

import ast
import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from contracts import (
    CONTRACT_VERSION,
    Verdict,
    holds_context,
    holds_json_object,
    holds_tool_calling,
    holds_vision,
    qualifies,
)


def _chat(content, finish_reason="stop", tool_calls=None):
    message = {"content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


# --- json_object -----------------------------------------------------------


def test_json_object_holds_on_a_real_object():
    assert holds_json_object(_chat('{"findings": []}')).held


def test_json_object_fails_on_prose():
    v = holds_json_object(_chat("Sure! Here are the findings:"))
    assert not v.held and "unparseable" in v.detail


def test_null_content_is_a_failure_not_a_crash():
    """A reasoning model under a tight budget can spend the whole budget on
    reasoning and legally return content=None. That is the shape that reads
    as a clean empty review if it is not caught (grug#851/#881)."""
    v = holds_json_object(_chat(None, finish_reason="length"))
    assert not v.held
    assert "finish_reason='length'" in v.detail, "the diagnosis must name WHY"


def test_json_array_is_not_an_object():
    """`[]` parses but is not the {"findings": [...]} contract."""
    assert not holds_json_object(_chat("[]")).held


def test_empty_json_object_fails_without_findings_list():
    v = holds_json_object(_chat("{}"))
    assert not v.held
    assert "findings" in v.detail


@pytest.mark.parametrize(
    "payload",
    ['{"findings": "not-a-list"}', '{"findings": "none"}', '{"findings": null}', '{"findings": {}}'],
)
def test_json_object_requires_findings_to_be_a_list(payload):
    v = holds_json_object(_chat(payload))
    assert not v.held


def test_json_object_holds_on_populated_findings_list():
    v = holds_json_object(_chat('{"findings": [{"severity": "high", "message": "bug"}]}'))
    assert v.held


@pytest.mark.parametrize(
    "payload",
    ['{"error": "cannot comply"}', '{"error": "cannot comply", "findings": []}'],
)
def test_json_object_rejects_error_objects(payload):
    v = holds_json_object(_chat(payload))
    assert not v.held
    assert "error" in v.detail


def test_contract_version_is_v3():
    assert CONTRACT_VERSION == 3


def test_json_object_supports_custom_required_keys_and_types():
    assert holds_json_object(_chat('{"status": "ok", "count": 2}'), {"status": str, "count": int}).held
    assert not holds_json_object(_chat('{"status": "ok", "count": true}'), {"status": str, "count": int}).held
    assert not holds_json_object(_chat('{"status": "ok"}'), {"status": str, "count": int}).held
    assert not holds_json_object(_chat("{}"), {}).held


@pytest.mark.parametrize(
    "payload",
    [
        '{"findings": [NaN]}',
        '{"findings": [{"score": NaN}]}',
        '{"findings": [Infinity]}',
        '{"findings": [-Infinity]}',
    ],
)
def test_json_object_rejects_non_rfc8259_constants(payload):
    v = holds_json_object(_chat(payload))
    assert not v.held
    assert "unparseable" in v.detail


@pytest.mark.parametrize(
    "payload",
    [
        '{"findings": ["I cannot review this code"]}',
        '{"findings": [{"message": "I cannot review this code"}]}',
        '{"findings": [{"message": "I can\u2019t access the repository"}]}',
        '{"findings": [{"error": "failed"}]}',
        '{"findings": [{"nested": {"error": "timeout"}}]}',
    ],
)
def test_json_object_rejects_nested_refusals_and_error_objects(payload):
    v = holds_json_object(_chat(payload))
    assert not v.held
    assert "invalid item" in v.detail


def test_json_object_enforces_min_list_items_when_requested():
    assert not holds_json_object(_chat('{"findings": []}'), min_list_items={"findings": 1}).held
    assert holds_json_object(
        _chat('{"findings": [{"severity": "high", "message": "sql injection"}]}'),
        min_list_items={"findings": 1},
    ).held


# --- tool calling ----------------------------------------------------------


def test_tool_calling_holds_on_a_real_call():
    v = holds_tool_calling(_chat(None, tool_calls=[{"function": {"name": "probe", "arguments": "{}"}}]))
    assert v.held and "probe" in v.detail


def test_tool_calling_checks_expected_name_and_required_args():
    body = _chat(
        None,
        tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
    )
    assert holds_tool_calling(body, expected_name="read_file", required_args=("path",)).held
    wrong_name = holds_tool_calling(body, expected_name="write_file", required_args=("path",))
    assert not wrong_name.held and "expected tool" in wrong_name.detail
    missing_arg = holds_tool_calling(body, expected_name="read_file", required_args=("path", "mode"))
    assert not missing_arg.held and "mode" in missing_arg.detail


@pytest.mark.parametrize(
    "args",
    [
        '{"path": 123}',
        '{"path": ["/etc/hostname"]}',
        '{"path": {"file": "/etc/hostname"}}',
        '{"path": true}',
    ],
)
def test_tool_calling_rejects_wrong_argument_types(args):
    body = _chat(None, tool_calls=[{"function": {"name": "read_file", "arguments": args}}])
    v = holds_tool_calling(
        body,
        expected_name="read_file",
        required_args=("path",),
        arg_types={"path": str},
    )
    assert not v.held
    assert "wrong type" in v.detail


def test_tool_calling_checks_expected_argument_values():
    good = _chat(
        None,
        tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
    )
    wrong = _chat(
        None,
        tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/passwd"}'}}],
    )
    assert holds_tool_calling(
        good,
        expected_name="read_file",
        required_args=("path",),
        arg_types={"path": str},
        expected_args={"path": "/etc/hostname"},
    ).held
    v = holds_tool_calling(
        wrong,
        expected_name="read_file",
        required_args=("path",),
        arg_types={"path": str},
        expected_args={"path": "/etc/hostname"},
    )
    assert not v.held
    assert "unexpected value" in v.detail


def test_tool_calling_validates_every_element_of_tool_calls():
    valid_call = {"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}
    second_valid = {"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}
    assert holds_tool_calling(
        _chat(None, tool_calls=[valid_call, second_valid]),
        expected_name="read_file",
        required_args=("path",),
    ).held

    malformed_second = holds_tool_calling(
        _chat(None, tool_calls=[valid_call, {"nonsense": True}]),
        expected_name="read_file",
        required_args=("path",),
    )
    assert not malformed_second.held
    assert "tool_calls[1]" in malformed_second.detail

    bad_args_second = holds_tool_calling(
        _chat(None, tool_calls=[valid_call, {"function": {"name": "read_file", "arguments": "not json"}}]),
        expected_name="read_file",
        required_args=("path",),
    )
    assert not bad_args_second.held
    assert "unparseable" in bad_args_second.detail


def test_tool_calling_rejects_think_tag_reasoning_leak_in_content():
    body = _chat(
        "<think>I should call read_file now.</think>",
        tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
    )
    v = holds_tool_calling(body, expected_name="read_file", required_args=("path",))
    assert not v.held
    assert "reasoning leak" in v.detail


def test_tool_calling_validates_array_of_objects_todos_schema():
    schema = {"todos": {"id": str, "title": str, "done": bool}}
    valid_args = json.dumps(
        {
            "todos": [
                {"id": "t1", "title": "Check logs", "done": False},
                {"id": "t2", "title": "Run tests", "done": True},
            ]
        }
    )
    good = _chat(None, tool_calls=[{"function": {"name": "write_todos", "arguments": valid_args}}])
    assert holds_tool_calling(
        good,
        expected_name="write_todos",
        required_args=("todos",),
        arg_types={"todos": list},
        item_schemas=schema,
    ).held

    bad_payloads = [
        json.dumps({"todos": '[{"id": "t1", "title": "Check logs", "done": false}]'}),
        json.dumps({"todos": []}),
        json.dumps({"todos": ["Check logs"]}),
        json.dumps({"todos": [{"id": "t1", "title": "Check logs"}]}),
        json.dumps({"todos": [{"id": 1, "title": "Check logs", "done": False}]}),
        json.dumps({"todos": [{"id": "t1", "title": "Check logs", "done": "false"}]}),
        json.dumps({"todos": [{"id": "t1", "title": "   ", "done": False}]}),
    ]
    for raw_args in bad_payloads:
        bad = _chat(None, tool_calls=[{"function": {"name": "write_todos", "arguments": raw_args}}])
        assert not holds_tool_calling(
            bad,
            expected_name="write_todos",
            required_args=("todos",),
            arg_types={"todos": list},
            item_schemas=schema,
        ).held, raw_args


@pytest.mark.parametrize(
    "tool_call",
    [
        {"function": {"name": "read_file"}},
        {"function": {"name": "read_file", "arguments": "not json"}},
        {"function": {"name": "read_file", "arguments": '{"path": "/etc/'}},
        {"function": {"name": "read_file", "arguments": ""}},
        {"function": {"name": "read_file", "arguments": "[]"}},
        {"function": {"name": "read_file", "arguments": "123"}},
        {"function": {"name": "read_file", "arguments": None}},
    ],
)
def test_tool_calling_rejects_missing_or_invalid_arguments(tool_call):
    v = holds_tool_calling(_chat(None, tool_calls=[tool_call]))
    assert not v.held


@pytest.mark.parametrize("args", ["{}", '{"path": ""}', '{"path": "   "}', '{"path": null}'])
def test_tool_calling_rejects_empty_or_null_required_arguments(args):
    body = _chat(None, tool_calls=[{"function": {"name": "read_file", "arguments": args}}])
    v = holds_tool_calling(body, expected_name="read_file", required_args=("path",))
    assert not v.held
    assert "path" in v.detail


def test_tool_calling_rejects_wrong_tool_and_non_list_tool_calls():
    wrong = holds_tool_calling(
        _chat(None, tool_calls=[{"function": {"name": "wrong_tool", "arguments": '{"path": "/a"}'}}]),
        expected_name="read_file",
        required_args=("path",),
    )
    assert not wrong.held
    assert "expected tool" in wrong.detail
    non_list = holds_tool_calling(_chat(None, tool_calls="read_file"))
    assert not non_list.held
    assert "malformed" in non_list.detail


def test_prose_describing_a_tool_call_is_not_a_tool_call():
    """The silent degradation this check exists for: a model that TALKS about
    calling the tool looks fine in a transcript and does nothing."""
    assert not holds_tool_calling(_chat("I will call the probe function now.")).held


# --- vision ----------------------------------------------------------------


def test_vision_holds_when_the_colour_is_named():
    assert holds_vision(_chat("The image is Red."), "red").held


def test_vision_is_case_insensitive_and_tolerates_extra_words():
    assert holds_vision(_chat("It appears to be a solid RED square."), "red").held


def test_vision_fails_when_the_model_cannot_see():
    assert not holds_vision(_chat("I cannot view images."), "red").held


def test_vision_requires_word_boundaries():
    assert not holds_vision(_chat("An error occurred."), "red").held
    assert not holds_vision(_chat("The image was rendered cleanly."), "red").held
    assert not holds_vision(_chat("The prompt was ignored."), "red").held
    assert not holds_vision(_chat("It looks shredded."), "red").held


@pytest.mark.parametrize(
    "reply",
    [
        "<think>The image looks red.</think>\nRed",
        "<thinking>Checking the color...</thinking> Red",
        "The user wants a one-word answer about the image's color. The image is red.",
        "Okay, so I see a solid square.\nRed",
        "Line one.\nLet me think, it is red.",
    ],
)
def test_vision_rejects_reasoning_leaks(reply):
    v = holds_vision(_chat(reply), "red")
    assert not v.held
    assert "reasoning leak" in v.detail


@pytest.mark.parametrize(
    "reply",
    [
        "I cannot see images, even if you ask whether it is red.",
        "An error occurred while loading the red image.",
        "Failed to load image (red).",
        "As a text-only model, I cannot tell if it is red.",
    ],
)
def test_vision_rejects_refusals_and_errors(reply):
    v = holds_vision(_chat(reply), "red")
    assert not v.held
    assert "refusal/error" in v.detail


def test_vision_accepts_single_word_color_reply():
    assert holds_vision(_chat("Red"), "red").held


@pytest.mark.parametrize(
    "reply",
    [
        "The image is not red.",
        "It isn't red.",
        "There is no red in this picture.",
        "This is not a red square.",
        "Definitely not solid red.",
    ],
)
def test_vision_rejects_negated_mentions(reply):
    assert not holds_vision(_chat(reply), "red").held


def test_vision_accepts_positive_mention_after_unrelated_negation():
    assert holds_vision(_chat("It is not blue, it is red."), "red").held


def test_vision_accepts_positive_contrast_clause():
    assert holds_vision(_chat("It is not dark red, it is bright red."), "red").held
    assert holds_vision(_chat("The image is red, not blue."), "red").held


@pytest.mark.parametrize(
    "reply",
    [
        "It could be red, green, or blue.",
        "I'm not sure, maybe red or blue?",
        "I\u2019m not sure, maybe red or blue?",
        "Red or blue.",
        "The image is red and blue.",
    ],
)
def test_vision_rejects_multi_color_hedges(reply):
    assert not holds_vision(_chat(reply), "red").held


@pytest.mark.parametrize(
    "reply",
    [
        "I don't see an image, so I'll guess red.",
        "I don\u2019t see an image, so I\u2019ll guess red.",
        "There is no image attached, assuming red.",
    ],
)
def test_vision_rejects_unguarded_refusal_phrases(reply):
    assert not holds_vision(_chat(reply), "red").held


@pytest.mark.parametrize(
    "reply",
    [
        "I do not think it is red.",
        "I don't think it is red.",
        "I don\u2019t think it is red.",
        "It isn\u2019t red.",
        "Red? No, it is blue.",
        "Is it red? No, it is blue.",
        "Red, no, it is blue.",
    ],
)
def test_vision_rejects_extended_curly_and_post_target_negations(reply):
    assert not holds_vision(_chat(reply), "red").held


# --- context ---------------------------------------------------------------


def test_context_holds_when_sentinel_is_returned():
    assert holds_context(_chat("SPARK-CTX-7F3A9C2E"), "SPARK-CTX-7F3A9C2E").held
    assert holds_context(_chat("The sentinel token is SPARK-CTX-7F3A9C2E."), "SPARK-CTX-7F3A9C2E").held


@pytest.mark.parametrize(
    "reply",
    [
        "The sentinel is not SPARK-CTX-7F3A9C2E.",
        "It isn\u2019t SPARK-CTX-7F3A9C2E.",
        "SPARK-CTX-7F3A9C2E? No.",
    ],
)
def test_context_rejects_negated_sentinels(reply):
    v = holds_context(_chat(reply), "SPARK-CTX-7F3A9C2E")
    assert not v.held
    assert "negated" in v.detail


def test_context_rejects_multi_candidate_sentinel_guesses():
    v = holds_context(
        _chat("Either SPARK-CTX-7F3A9C2E or SPARK-CTX-00000000."),
        "SPARK-CTX-7F3A9C2E",
    )
    assert not v.held
    assert "multiple candidate" in v.detail


def test_context_rejects_echoed_log_archive_filler():
    reply = "Record 00272: routine archival filler.\nIMPORTANT SENTINEL TOKEN: SPARK-CTX-7F3A9C2E"
    v = holds_context(_chat(reply), "SPARK-CTX-7F3A9C2E")
    assert not v.held
    assert "echoed prompt filler" in v.detail


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "   ",
        "SPARK-CTX-7F3A",
        "SPARK-CTX-7F3A9C2E99",
        "SPARK-CTX-00000000",
        "spark-ctx-7f3a9c2e",
    ],
)
def test_context_rejects_empty_truncated_or_wrong_tokens(reply):
    v = holds_context(_chat(reply), "SPARK-CTX-7F3A9C2E")
    assert not v.held


def test_context_reports_finish_reason_on_null_or_truncated_reply():
    null_v = holds_context(_chat(None, finish_reason="length"), "SPARK-CTX-7F3A9C2E")
    assert not null_v.held
    assert "finish_reason='length'" in null_v.detail

    trunc_v = holds_context(_chat("SPARK-CTX-", finish_reason="length"), "SPARK-CTX-7F3A9C2E")
    assert not trunc_v.held
    assert "finish_reason='length'" in trunc_v.detail


@pytest.mark.parametrize(
    "reply",
    [
        "<think>Found the token.</think>\nSPARK-CTX-7F3A9C2E",
        "The user wants the sentinel token: SPARK-CTX-7F3A9C2E",
    ],
)
def test_context_rejects_reasoning_leaks(reply):
    v = holds_context(_chat(reply), "SPARK-CTX-7F3A9C2E")
    assert not v.held
    assert "reasoning leak" in v.detail


def test_context_rejects_refusals_and_empty_expected_sentinel():
    refusal = holds_context(
        _chat("I cannot process this prompt containing SPARK-CTX-7F3A9C2E."),
        "SPARK-CTX-7F3A9C2E",
    )
    assert not refusal.held
    assert "refusal/error" in refusal.detail
    assert not holds_context(_chat("SPARK-CTX-7F3A9C2E"), "").held


# --- qualification ---------------------------------------------------------


def test_qualifies_requires_every_contract():
    """Not a score: a model missing tool calling is unusable for an agentic
    fleet, not 'mostly fine'. Averaging would hide that."""
    assert qualifies([Verdict("a", True, ""), Verdict("b", True, "")])
    assert not qualifies([Verdict("a", True, ""), Verdict("b", False, "")])


def test_no_contracts_does_not_qualify():
    """An empty result set is an unrun test, not a pass."""
    assert not qualifies([])


def test_malformed_tool_calls_fails_rather_than_passing_with_an_empty_name():
    """Regression (grug-tribe on assay#1): a tool_calls entry missing its
    function name used to be swallowed and returned held=True with name="",
    so a broken call wore the mask of a real one."""
    v = holds_tool_calling(_chat(None, tool_calls=[{"nonsense": True}]))
    assert not v.held and "malformed" in v.detail


def test_empty_tool_name_fails():
    v = holds_tool_calling(_chat(None, tool_calls=[{"function": {"name": ""}}]))
    assert not v.held


# --- the probe host itself ---------------------------------------------------


def _stub_png_uri(rgb: tuple[int, int, int]) -> str:
    return f"data:image/png;base64,RGB-{rgb[0]}-{rgb[1]}-{rgb[2]}"


def _color_from_image_url(url: str) -> str:
    if url.endswith("RGB-255-0-0"):
        return "red"
    if url.endswith("RGB-0-0-255"):
        return "blue"
    if url.endswith("RGB-0-255-0"):
        return "green"
    # Real generated PNG: decode top-left pixel.
    import base64
    import io

    from PIL import Image

    raw = base64.b64decode(url.split(",", 1)[1])
    r, g, b = Image.open(io.BytesIO(raw)).getpixel((0, 0))
    if r > g and r > b:
        return "red"
    if b > r and b > g:
        return "blue"
    return "green"


def _extract_sentinel_from_prompt(prompt: str) -> str | None:
    marker = "IMPORTANT SENTINEL TOKEN: "
    if marker not in prompt:
        return None
    return prompt.split(marker, 1)[1].splitlines()[0].strip()


def _passing_response(body: dict, *, completion_tokens: int = 12) -> dict:
    if "response_format" in body:
        prompt = body["messages"][0]["content"]
        if "clean Python helper" in prompt:
            return _chat('{"findings": []}')
        return _chat('{"findings": [{"severity": "high", "message": "issue detected"}]}')
    if "tools" in body:
        prompt = body["messages"][0]["content"]
        if "write_todos" in prompt:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "function": {
                            "name": "write_todos",
                            "arguments": json.dumps(
                                {
                                    "todos": [
                                        {"id": "t1", "title": "Check logs", "done": False},
                                        {"id": "t2", "title": "Run tests", "done": True},
                                    ]
                                }
                            ),
                        }
                    }
                ],
            )
        if "search_files" in prompt:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "search_files", "arguments": '{"pattern": "TODO"}'}}],
            )
        return _chat(
            None,
            finish_reason="tool_calls",
            tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
        )
    content = body["messages"][0]["content"]
    if isinstance(content, list):
        image_url = content[1]["image_url"]["url"]
        return _chat(_color_from_image_url(image_url).capitalize())
    sentinel = _extract_sentinel_from_prompt(content)
    if sentinel is not None:
        return _chat(sentinel)
    return {
        "choices": [{"message": {"content": "def rev(x): pass"}}],
        "usage": {"completion_tokens": completion_tokens},
    }


def test_a_probe_host_without_pillow_aborts_instead_of_failing_the_model(monkeypatch):
    """Measured 2026-09-01: a host missing Pillow reported
    'vision: held=False ModuleNotFoundError' against DeepSeek-V4-Flash, which
    is pixel-identical to the model refusing images. An environment error
    must surface as an error, never as a measurement."""
    import probe

    calls = []

    def fake_post(url, body, timeout=180.0, *, client=None):
        calls.append(body)
        if "response_format" in body or "tools" in body:
            return _passing_response(body)
        raise AssertionError("the vision request must never be sent")

    def no_pillow(rgb):
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", no_pillow)

    try:
        probe.probe("http://example.invalid", "m", trials=1)
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError("a missing Pillow was recorded as a vision verdict")
    assert len(calls) == 2


def _http_error(code: int, msg: str = "error") -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "http://example.invalid/v1/chat/completions")
    resp = httpx.Response(code, request=req, text=msg)
    return httpx.HTTPStatusError(msg, request=req, response=resp)


@pytest.mark.parametrize("code", [400, 404, 415, 422])
def test_probe_records_non_transient_4xx_vision_refusal_as_held_false(monkeypatch, code):
    import probe

    def fake_post(url, body, timeout=180.0, *, client=None):
        if isinstance(body["messages"][0]["content"], list):
            raise _http_error(code, "unsupported image input: model is text-only")
        return _passing_response(body, completion_tokens=10)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    result = probe.probe("http://example.invalid", "m")
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["json_object"]["held"] is True
    assert by_name["tool_calling"]["held"] is True
    assert by_name["vision"]["held"] is False
    assert f"HTTPStatusError ({code})" in by_name["vision"]["detail"]
    assert "unsupported image input" in by_name["vision"]["detail"]
    assert result["qualifies"] is False


@pytest.mark.parametrize("code", [401, 403, 408, 429, 500, 503])
def test_run_contract_call_propagates_auth_transient_and_server_errors(code):
    import probe

    def fail():
        raise _http_error(code, f"status {code}")

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        probe._run_contract_call("vision", fail)
    assert exc_info.value.response.status_code == code


@pytest.mark.parametrize("code", [400, 404, 415, 422])
def test_run_contract_call_records_bounded_body_excerpt_on_capability_4xx(code):
    import probe

    long_body = "detail " + ("x" * 300)

    def fail():
        raise _http_error(code, long_body)

    verdict = probe._run_contract_call("vision", fail)
    assert verdict.held is False
    assert f"HTTPStatusError ({code}):" in verdict.detail
    assert verdict.detail.endswith("...")
    assert len(verdict.detail) <= len(f"HTTPStatusError ({code}): ") + probe._HTTP_BODY_SNIPPET_LIMIT


@pytest.mark.parametrize(
    "exc",
    [
        _http_error(401, "Unauthorized"),
        _http_error(403, "Forbidden"),
        _http_error(408, "Request Timeout"),
        _http_error(429, "Too Many Requests"),
        _http_error(500, "Internal Server Error"),
        _http_error(503, "Service Unavailable"),
        httpx.ConnectError("connection refused"),
        httpx.ReadTimeout("timed out"),
        TimeoutError("timed out"),
        OSError("network unreachable"),
    ],
)
def test_probe_reraises_auth_transient_and_transport_errors_on_vision(monkeypatch, exc):
    import probe

    def fake_post(url, body, timeout=180.0, *, client=None):
        if isinstance(body["messages"][0]["content"], list):
            raise exc
        if "response_format" in body or "tools" in body:
            return _passing_response(body)
        raise AssertionError("decode request must not run after vision error")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    with pytest.raises(type(exc)):
        probe.probe("http://example.invalid", "m")


def test_probe_validates_read_file_tool_name_and_path_arg(monkeypatch):
    import probe

    def fake_post(url, body, timeout=180.0, *, client=None):
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": "{}"}}],
            )
        return _passing_response(body, completion_tokens=5)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    result = probe.probe("http://example.invalid", "m")
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["tool_calling"]["held"] is False
    assert "path" in by_name["tool_calling"]["detail"]
    assert result["qualifies"] is False


def test_probe_runs_all_four_contracts_across_multiple_trials_with_distinct_payloads(monkeypatch):
    import probe

    calls = []
    decode_tokens_seq = iter([100, 200, 300])

    def fake_post(url, body, timeout=180.0, *, client=None):
        calls.append(body)
        if (
            "response_format" not in body
            and "tools" not in body
            and not isinstance(body["messages"][0]["content"], list)
            and _extract_sentinel_from_prompt(body["messages"][0]["content"]) is None
        ):
            return _passing_response(body, completion_tokens=next(decode_tokens_seq))
        return _passing_response(body)

    monkeypatch.setattr(probe, "_post", fake_post)

    result = probe.probe("http://example.invalid", "m", trials=3, context_tokens=200, seed=42)
    assert result["contract_version"] == CONTRACT_VERSION == 3
    assert result["trials"] == 3
    assert result["context_tokens"] == 200
    assert result["seed"] == 42
    assert result["qualifies"] is True
    assert len(calls) == 3 * 4 + probe._DEFAULT_DECODE_SAMPLES

    # Every request carries explicit temperature=0 and configured seed.
    for body in calls:
        assert body["temperature"] == 0
        assert body["seed"] == 42

    json_prompts = [b["messages"][0]["content"] for b in calls if "response_format" in b]
    tool_calls_bodies = [b for b in calls if "tools" in b]
    tool_prompts = [b["messages"][0]["content"] for b in tool_calls_bodies]
    vision_uris = [
        b["messages"][0]["content"][1]["image_url"]["url"]
        for b in calls
        if isinstance(b["messages"][0]["content"], list)
    ]
    context_prompts = [
        b["messages"][0]["content"]
        for b in calls
        if isinstance(b["messages"][0]["content"], str)
        and _extract_sentinel_from_prompt(b["messages"][0]["content"]) is not None
    ]
    decode_prompts = [
        b["messages"][0]["content"]
        for b in calls
        if "response_format" not in b
        and "tools" not in b
        and isinstance(b["messages"][0]["content"], str)
        and _extract_sentinel_from_prompt(b["messages"][0]["content"]) is None
    ]

    assert len(set(json_prompts)) == 3
    assert len(set(tool_prompts)) == 3
    assert all(len(b["tools"]) >= 3 for b in tool_calls_bodies)
    assert len(set(vision_uris)) == 3
    assert len(set(context_prompts)) == 3
    sentinels = [_extract_sentinel_from_prompt(p) for p in context_prompts]
    assert len(set(sentinels)) == 3
    # Verify varied sentinel positions (early < middle < late).
    positions = [p.index("IMPORTANT SENTINEL TOKEN:") for p in context_prompts]
    assert positions[0] < positions[1] < positions[2]
    assert len(set(decode_prompts)) == probe._DEFAULT_DECODE_SAMPLES

    by_name = {c["name"]: c for c in result["contracts"]}
    assert set(by_name) == {"json_object", "tool_calling", "vision", "context"}
    for name, verdict in by_name.items():
        assert verdict["held"] is True, name
        assert "3/3 trials passed" in verdict["detail"]
    assert "context_s" in result["timings"]
    assert result["timings"]["decode_tokens"] == 200
    assert result["timings"]["decode_tok_s"] is not None


def test_probe_disqualifies_when_any_single_trial_fails(monkeypatch):
    import probe

    context_calls = 0

    def fake_post(url, body, timeout=180.0, *, client=None):
        nonlocal context_calls
        content = body["messages"][0]["content"]
        if isinstance(content, str) and _extract_sentinel_from_prompt(content) is not None:
            context_calls += 1
            if context_calls == 2:
                return _chat("SPARK-CTX-WRONG")
            return _passing_response(body)
        return _passing_response(body, completion_tokens=5)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    result = probe.probe("http://example.invalid", "m", trials=3, context_tokens=200, fail_fast=False)
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["json_object"]["held"] is True
    assert by_name["tool_calling"]["held"] is True
    assert by_name["vision"]["held"] is True
    assert by_name["context"]["held"] is False
    assert "2/3 trials passed" in by_name["context"]["detail"]
    assert "trial 2:" in by_name["context"]["detail"]
    assert result["qualifies"] is False


def test_probe_records_4xx_context_limit_error_as_held_false(monkeypatch):
    import probe

    def fake_post(url, body, timeout=180.0, *, client=None):
        content = body["messages"][0]["content"]
        if isinstance(content, str) and _extract_sentinel_from_prompt(content) is not None:
            raise _http_error(400, "context length exceeded")
        return _passing_response(body, completion_tokens=5)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    result = probe.probe("http://example.invalid", "m", trials=2, context_tokens=200)
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["context"]["held"] is False
    assert "0/1 trials passed" in by_name["context"]["detail"]
    assert "HTTPStatusError (400)" in by_name["context"]["detail"]
    assert "context length exceeded" in by_name["context"]["detail"]
    assert result["timings"]["decode_tok_s"] is None
    assert result["timings"]["decode_tokens"] == 0
    assert result["qualifies"] is False


def test_probe_preserves_http_scheme_validation_and_cli_options(monkeypatch, capsys):
    import probe

    with pytest.raises(ValueError, match="non-http"):
        probe._post("file:///etc/passwd", {})

    with pytest.raises(ValueError, match="trials"):
        probe.probe("http://example.invalid", "m", trials=0)

    with pytest.raises(ValueError, match="context_tokens"):
        probe.probe("http://example.invalid", "m", context_tokens=0)

    captured = {}

    def fake_probe(url, model, *, trials, context_tokens, fail_fast, contracts, seed):
        captured.update(
            url=url,
            model=model,
            trials=trials,
            context_tokens=context_tokens,
            fail_fast=fail_fast,
            contracts=contracts,
            seed=seed,
        )
        return {"contract_version": CONTRACT_VERSION, "qualifies": True}

    monkeypatch.setattr(probe, "probe", fake_probe)
    rc = probe.main(
        [
            "--url",
            "http://example.invalid",
            "--model",
            "m",
            "--trials",
            "4",
            "--context-tokens",
            "4096",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    assert captured == {
        "url": "http://example.invalid",
        "model": "m",
        "trials": 4,
        "context_tokens": 4096,
        "fail_fast": True,
        "contracts": None,
        "seed": 7,
    }
    out = json.loads(capsys.readouterr().out)
    assert out["contract_version"] == CONTRACT_VERSION

    with pytest.raises(SystemExit):
        probe.main(["--url", "http://example.invalid", "--model", "m", "--trials", "0"])


def test_probe_fail_fast_stops_on_first_failure_and_skips_unrun_contracts_and_decode(monkeypatch):
    import probe

    calls = []

    def fake_post(url, body, timeout=180.0, *, client=None):
        calls.append(body)
        if "response_format" in body:
            return _chat("not json")
        raise AssertionError("later contracts and decode must not run after json_object fails")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("unused contract fixtures must not be built")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", fail_if_called)
    monkeypatch.setattr(probe, "_build_context_prompt", fail_if_called)

    result = probe.probe("http://example.invalid", "m", trials=3, context_tokens=200)
    assert len(calls) == 1
    assert [c["name"] for c in result["contracts"]] == ["json_object"]
    assert result["contracts"][0]["held"] is False
    assert "0/1 trials passed" in result["contracts"][0]["detail"]
    assert result["timings"]["decode_tok_s"] is None
    assert result["timings"]["decode_tokens"] == 0
    assert result["qualifies"] is False


def test_probe_fail_fast_averages_timings_by_executed_trials(monkeypatch):
    import probe

    tool_calls_seen = 0
    ticks = iter([0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 5.0, 5.0, 7.0])

    def fake_post(url, body, timeout=180.0, *, client=None):
        nonlocal tool_calls_seen
        if "response_format" in body:
            return _passing_response(body)
        if "tools" in body:
            tool_calls_seen += 1
            if tool_calls_seen == 1:
                return _passing_response(body)
            return _chat("I will call the tool.")
        raise AssertionError("vision, context, and decode must be skipped after tool_calling fails")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe.time, "monotonic", lambda: next(ticks))

    result = probe.probe("http://example.invalid", "m", trials=3, context_tokens=200)
    assert [c["name"] for c in result["contracts"]] == ["json_object", "tool_calling"]
    assert "3/3 trials passed" in result["contracts"][0]["detail"]
    assert "1/2 trials passed" in result["contracts"][1]["detail"]
    assert result["timings"]["json_object_s"] == 1.0
    assert result["timings"]["tool_calling_s"] == 2.0
    assert result["timings"]["decode_tok_s"] is None
    assert result["timings"]["decode_tokens"] == 0
    assert result["qualifies"] is False


def test_probe_no_fail_fast_runs_all_trials_contracts_and_decode(monkeypatch):
    import probe

    calls = []

    def fake_post(url, body, timeout=180.0, *, client=None):
        calls.append(body)
        if "response_format" in body:
            return _chat("not json")
        return _passing_response(body, completion_tokens=25)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    result = probe.probe("http://example.invalid", "m", trials=2, context_tokens=200, fail_fast=False)
    assert len(calls) == 2 * 4 + probe._DEFAULT_DECODE_SAMPLES
    assert [c["name"] for c in result["contracts"]] == list(probe.ALL_CONTRACTS)
    assert result["contracts"][0]["held"] is False
    assert "0/2 trials passed" in result["contracts"][0]["detail"]
    assert result["timings"]["decode_tokens"] == 25
    assert result["qualifies"] is False


def test_probe_contracts_subset_skips_unselected_fixtures_and_never_qualifies(monkeypatch):
    import probe

    order = []

    def fake_post(url, body, timeout=180.0, *, client=None):
        if "response_format" in body:
            order.append("json_object")
            return _passing_response(body)
        if "tools" in body:
            order.append("tool_calling")
            return _passing_response(body)
        content = body["messages"][0]["content"]
        if isinstance(content, list):
            raise AssertionError("vision must not run when excluded")
        if _extract_sentinel_from_prompt(content) is not None:
            raise AssertionError("context must not run when excluded")
        order.append("decode")
        return _passing_response(body, completion_tokens=8)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("unselected fixture builder must not be called")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", fail_if_called)
    monkeypatch.setattr(probe, "_build_context_prompt", fail_if_called)

    result = probe.probe(
        "http://example.invalid",
        "m",
        trials=2,
        contracts=("tool_calling", "json_object"),
    )
    assert order == [
        "json_object",
        "json_object",
        "tool_calling",
        "tool_calling",
        *["decode"] * probe._DEFAULT_DECODE_SAMPLES,
    ]
    assert [c["name"] for c in result["contracts"]] == ["json_object", "tool_calling"]
    assert all(c["held"] for c in result["contracts"])
    assert result["timings"]["decode_tokens"] == 8
    assert result["qualifies"] is False


def test_probe_and_cli_reject_invalid_contracts_and_wire_flags(monkeypatch, capsys):
    import probe

    for bad in ([], ["bogus"], ["json_object", "nope"], "json_object"):
        with pytest.raises(ValueError):
            probe.probe("http://example.invalid", "m", contracts=bad)

    for bad_cli in ("", "bogus", "json_object,bogus"):
        with pytest.raises(SystemExit):
            probe.main(["--url", "http://example.invalid", "--model", "m", "--contracts", bad_cli])

    captured = {}

    def fake_probe(url, model, *, trials, context_tokens, fail_fast, contracts, seed):
        captured.update(fail_fast=fail_fast, contracts=contracts, seed=seed)
        return {"contract_version": CONTRACT_VERSION, "qualifies": False}

    monkeypatch.setattr(probe, "probe", fake_probe)
    rc = probe.main(
        [
            "--url",
            "http://example.invalid",
            "--model",
            "m",
            "--no-fail-fast",
            "--contracts",
            "vision,json_object",
        ]
    )
    assert rc == 0
    assert captured == {"fail_fast": False, "contracts": ("json_object", "vision"), "seed": None}
    assert json.loads(capsys.readouterr().out)["qualifies"] is False


def test_probe_reuses_single_httpx_client_and_closes_it(monkeypatch):
    import probe

    created_clients = []
    seen_clients = []

    class TrackingClient:
        def __init__(self):
            self.closed = False
            created_clients.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.closed = True
            return False

    def fake_post(url, body, timeout=180.0, *, client=None):
        seen_clients.append(client)
        return _passing_response(body, completion_tokens=5)

    monkeypatch.setattr(probe.httpx, "Client", TrackingClient)
    monkeypatch.setattr(probe, "_post", fake_post)

    probe.probe("http://example.invalid", "m", trials=2, contracts=("json_object",))
    assert len(created_clients) == 1
    assert created_clients[0].closed is True
    assert len(seen_clients) == 2 + probe._DEFAULT_DECODE_SAMPLES
    assert all(c is created_clients[0] for c in seen_clients)


def test_post_uses_httpx_client_and_raises_http_status_error():
    import probe

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        if payload.get("fail"):
            return httpx.Response(400, json={"error": "bad request"})
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        assert probe._post("http://example.invalid/v1/chat/completions", {"fail": False}, client=client) == {
            "ok": True
        }
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            probe._post("http://example.invalid/v1/chat/completions", {"fail": True}, client=client)
        assert exc_info.value.response.status_code == 400


# --- documentation parity --------------------------------------------------

_SUITE_DIR = Path(__file__).resolve().parent.parent / "suites" / "spark_serving"
_PROBE_PY = _SUITE_DIR / "probe.py"
_SUITE_README = _SUITE_DIR / "README.md"


def _extract_probe_cli_flags(probe_path: Path = _PROBE_PY) -> list[str]:
    """Return sorted CLI flags registered via add_argument(...) in probe.py."""
    tree = ast.parse(probe_path.read_text(encoding="utf-8"), filename=probe_path.name)
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("--")
                ):
                    flags.add(arg.value)
    return sorted(flags)


def _find_missing_readme_identifiers(readme_text: str, identifiers: list[str]) -> list[str]:
    """Return identifiers not documented in backticks in readme_text."""
    return [ident for ident in identifiers if f"`{ident}`" not in readme_text]


def _run_mocked_probe(monkeypatch) -> dict:
    import probe

    def fake_post(url, body, timeout=180.0, *, client=None):
        return _passing_response(body)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)
    return probe.probe("http://example.invalid", "m", trials=1, context_tokens=200)


def test_spark_serving_readme_documents_all_probe_cli_flags():
    readme_text = _SUITE_README.read_text(encoding="utf-8")
    flags = _extract_probe_cli_flags()
    assert flags, "expected CLI flags in suites/spark_serving/probe.py"
    missing = _find_missing_readme_identifiers(readme_text, flags)
    assert not missing, f"Undocumented probe.py CLI flags in suites/spark_serving/README.md: {missing}"


def test_spark_serving_readme_documents_probe_output_schema_contracts_and_timings(monkeypatch):
    readme_text = _SUITE_README.read_text(encoding="utf-8")
    result = _run_mocked_probe(monkeypatch)

    top_level_keys = list(result.keys())
    contract_names = [entry["name"] for entry in result["contracts"]]
    timing_keys = list(result["timings"].keys())
    expected_identifiers = [
        *top_level_keys,
        *contract_names,
        *timing_keys,
        "holds_context",
        f"CONTRACT_VERSION = {CONTRACT_VERSION}",
    ]

    missing = _find_missing_readme_identifiers(readme_text, expected_identifiers)
    assert not missing, (
        f"Undocumented spark_serving probe identifiers in suites/spark_serving/README.md: {missing}"
    )


def test_spark_serving_readme_parity_helper_flags_missing_identifiers(monkeypatch):
    readme_text = _SUITE_README.read_text(encoding="utf-8")
    result = _run_mocked_probe(monkeypatch)
    sample_identifiers = [
        _extract_probe_cli_flags()[0],
        next(iter(result.keys())),
        result["contracts"][0]["name"],
        next(iter(result["timings"].keys())),
    ]
    for ident in sample_identifiers:
        stripped = readme_text.replace(f"`{ident}`", "")
        assert _find_missing_readme_identifiers(stripped, [ident]) == [ident]


def test_probe_concurrent_workers_bounds_concurrency_preserves_order_and_verdicts(monkeypatch):
    """Verify workers > 1 with fail_fast=False bounds concurrency and preserves canonical order."""
    import probe

    active = 0
    peak = 0
    lock = threading.Lock()
    barrier = threading.Barrier(3)
    contract_started = 0

    def fake_post(url, body, timeout=180.0, *, client=None):
        nonlocal active, peak, contract_started
        content = body["messages"][0]["content"]
        is_decode = (
            "response_format" not in body
            and "tools" not in body
            and not isinstance(content, list)
            and _extract_sentinel_from_prompt(content) is None
        )
        with lock:
            active += 1
            peak = max(peak, active)
            if not is_decode:
                contract_started += 1
                idx = contract_started
            else:
                idx = 0
        try:
            if not is_decode and idx <= 3:
                barrier.wait(timeout=2.0)
            if "response_format" in body:
                time.sleep(0.04)
            elif "tools" in body:
                time.sleep(0.02)
            elif isinstance(content, list):
                raise _http_error(400, "unsupported image input")
            return _passing_response(body, completion_tokens=15)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    result = probe.probe(
        "http://example.invalid",
        "m",
        trials=2,
        context_tokens=200,
        fail_fast=False,
        workers=3,
    )
    assert 2 <= peak <= 3
    assert [c["name"] for c in result["contracts"]] == list(probe.ALL_CONTRACTS)
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["json_object"]["held"] is True
    assert by_name["tool_calling"]["held"] is True
    assert by_name["vision"]["held"] is False
    assert "HTTPStatusError (400)" in by_name["vision"]["detail"]
    assert by_name["context"]["held"] is True
    assert result["qualifies"] is False
    assert result["timings"]["decode_tokens"] == 15


def test_probe_workers_cli_validation_and_forwarding(monkeypatch, capsys):
    """Verify --workers validation and CLI forwarding to probe()."""
    import probe

    with pytest.raises(ValueError, match="workers"):
        probe.probe("http://example.invalid", "m", workers=0)

    with pytest.raises(SystemExit):
        probe.main(["--url", "http://example.invalid", "--model", "m", "--workers", "0"])

    captured: dict[str, object] = {}

    def fake_probe(url, model, *, trials, context_tokens, fail_fast, contracts, seed, workers=1):
        captured.update(workers=workers, fail_fast=fail_fast)
        return {"contract_version": CONTRACT_VERSION, "qualifies": True}

    monkeypatch.setattr(probe, "probe", fake_probe)
    rc = probe.main(["--url", "http://example.invalid", "--model", "m", "--no-fail-fast", "--workers", "3"])
    assert rc == 0
    assert captured == {"workers": 3, "fail_fast": False}
    assert json.loads(capsys.readouterr().out)["qualifies"] is True


def test_probe_checkpoint_writes_resumes_and_preserves_decode_and_order(monkeypatch, tmp_path):
    """Verify --checkpoint skips completed trials on resume, retries transient errors, and runs decode."""
    import probe

    ckpt_path = tmp_path / "spark.checkpoint.jsonl"
    first_contract_calls = 0

    def fake_post_first(url, body, timeout=180.0, *, client=None):
        nonlocal first_contract_calls
        content = body["messages"][0]["content"]
        if isinstance(content, list):
            raise httpx.ConnectError("connection reset mid-run")
        first_contract_calls += 1
        return _passing_response(body, completion_tokens=20)

    monkeypatch.setattr(probe, "_post", fake_post_first)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    with pytest.raises(httpx.ConnectError):
        probe.probe(
            "http://example.invalid",
            "m",
            trials=2,
            context_tokens=200,
            fail_fast=True,
            checkpoint=ckpt_path,
        )
    assert first_contract_calls == 4  # 2 json_object + 2 tool_calling completed before vision error

    resume_contract_calls = 0
    resume_decode_calls = 0

    def fake_post_resume(url, body, timeout=180.0, *, client=None):
        nonlocal resume_contract_calls, resume_decode_calls
        content = body["messages"][0]["content"]
        is_decode = (
            "response_format" not in body
            and "tools" not in body
            and not isinstance(content, list)
            and _extract_sentinel_from_prompt(content) is None
        )
        if is_decode:
            resume_decode_calls += 1
        else:
            resume_contract_calls += 1
        return _passing_response(body, completion_tokens=25)

    monkeypatch.setattr(probe, "_post", fake_post_resume)
    result = probe.probe(
        "http://example.invalid",
        "m",
        trials=2,
        context_tokens=200,
        fail_fast=True,
        checkpoint=ckpt_path,
    )
    assert resume_contract_calls == 4  # only vision (2) + context (2) ran on resume
    assert resume_decode_calls == probe._DEFAULT_DECODE_SAMPLES
    assert [c["name"] for c in result["contracts"]] == list(probe.ALL_CONTRACTS)
    assert result["qualifies"] is True
    assert result["timings"]["decode_tokens"] == 25


def test_probe_checkpoint_concurrent_cli_mismatch_and_truncated_tail(monkeypatch, tmp_path, capsys):
    """Verify CLI --checkpoint forwarding, concurrent resume, metadata mismatch, and truncated-tail recovery."""
    import checkpoint as checkpoint_mod
    import probe

    ckpt_path = tmp_path / "spark_concurrent.checkpoint.jsonl"
    contract_calls: list[str] = []

    def fake_post(url, body, timeout=180.0, *, client=None):
        content = body["messages"][0]["content"]
        if "response_format" in body:
            contract_calls.append("json_object")
        elif "tools" in body:
            contract_calls.append("tool_calling")
        elif isinstance(content, list):
            contract_calls.append("vision")
        elif _extract_sentinel_from_prompt(content) is not None:
            contract_calls.append("context")
        return _passing_response(body, completion_tokens=12)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    rc = probe.main(
        [
            "--url",
            "http://example.invalid",
            "--model",
            "m",
            "--trials",
            "2",
            "--context-tokens",
            "200",
            "--no-fail-fast",
            "--workers",
            "2",
            "--checkpoint",
            str(ckpt_path),
        ]
    )
    assert rc == 0
    first_out = json.loads(capsys.readouterr().out)
    assert first_out["qualifies"] is True
    assert len(contract_calls) == 8

    # Metadata mismatch must fail with CheckpointError.
    with pytest.raises(checkpoint_mod.CheckpointError, match="metadata mismatch"):
        probe.probe(
            "http://example.invalid",
            "other-model",
            trials=2,
            context_tokens=200,
            fail_fast=False,
            workers=2,
            checkpoint=ckpt_path,
        )

    # Simulate a truncated trailing line after dropping the final recorded trial.
    lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    ckpt_path.write_text("\n".join(lines[:-1]) + '\n{"type":"item","key":"context:1"', encoding="utf-8")

    contract_calls.clear()
    resumed = probe.probe(
        "http://example.invalid",
        "m",
        trials=2,
        context_tokens=200,
        fail_fast=False,
        workers=2,
        checkpoint=ckpt_path,
    )
    assert len(contract_calls) == 1
    assert resumed["qualifies"] is True
    assert [c["name"] for c in resumed["contracts"]] == list(probe.ALL_CONTRACTS)
