"""The contract rules decide what every published spark_serving number means,
so they are pinned at their boundaries -- especially the shapes that look like
success and are not."""

from __future__ import annotations

import urllib.error

import pytest
from contracts import (
    Verdict,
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


@pytest.mark.parametrize("payload", ['{"findings": "none"}', '{"findings": null}', '{"findings": {}}'])
def test_json_object_requires_findings_to_be_a_list(payload):
    v = holds_json_object(_chat(payload))
    assert not v.held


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
    "tool_call",
    [
        {"function": {"name": "read_file"}},
        {"function": {"name": "read_file", "arguments": "not json"}},
        {"function": {"name": "read_file", "arguments": ""}},
        {"function": {"name": "read_file", "arguments": "[]"}},
        {"function": {"name": "read_file", "arguments": "123"}},
        {"function": {"name": "read_file", "arguments": None}},
    ],
)
def test_tool_calling_rejects_missing_or_invalid_arguments(tool_call):
    v = holds_tool_calling(_chat(None, tool_calls=[tool_call]))
    assert not v.held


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
    assert not holds_vision(_chat("The image was rendered cleanly."), "red").held
    assert not holds_vision(_chat("It looks shredded."), "red").held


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


def test_a_probe_host_without_pillow_aborts_instead_of_failing_the_model(monkeypatch):
    """Measured 2026-09-01: a host missing Pillow reported
    'vision: held=False ModuleNotFoundError' against DeepSeek-V4-Flash, which
    is pixel-identical to the model refusing images. An environment error
    must surface as an error, never as a measurement."""
    import probe

    calls = []

    def fake_post(url, body, timeout=180.0):
        calls.append(body)
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": "{}"}}],
            )
        raise AssertionError("the vision request must never be sent")

    def no_pillow():
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", no_pillow)

    try:
        probe.probe("http://example.invalid", "m")
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError("a missing Pillow was recorded as a vision verdict")
    assert len(calls) == 2


def _http_error(code: int, msg: str = "error") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://example.invalid/v1/chat/completions", code, msg, {}, None)


@pytest.mark.parametrize("code", [400, 404, 415, 422])
def test_probe_records_non_transient_4xx_vision_refusal_as_held_false(monkeypatch, code):
    import probe

    def fake_post(url, body, timeout=180.0):
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            raise _http_error(code, "unsupported image input")
        return {"choices": [{"message": {"content": "def rev(x): pass"}}], "usage": {"completion_tokens": 10}}

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")

    result = probe.probe("http://example.invalid", "m")
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["json_object"]["held"] is True
    assert by_name["tool_calling"]["held"] is True
    assert by_name["vision"]["held"] is False
    assert "HTTPError" in by_name["vision"]["detail"]
    assert result["qualifies"] is False


@pytest.mark.parametrize(
    "exc",
    [
        _http_error(408, "Request Timeout"),
        _http_error(429, "Too Many Requests"),
        _http_error(500, "Internal Server Error"),
        _http_error(503, "Service Unavailable"),
        urllib.error.URLError("connection refused"),
        TimeoutError("timed out"),
        OSError("network unreachable"),
    ],
)
def test_probe_reraises_transient_and_transport_errors_on_vision(monkeypatch, exc):
    import probe

    def fake_post(url, body, timeout=180.0):
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            raise exc
        raise AssertionError("decode request must not run after vision transport error")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")

    with pytest.raises(type(exc)):
        probe.probe("http://example.invalid", "m")


def test_probe_validates_read_file_tool_name_and_path_arg(monkeypatch):
    import probe

    def fake_post(url, body, timeout=180.0):
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": "{}"}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            return _chat("red")
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 5}}

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")

    result = probe.probe("http://example.invalid", "m")
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["tool_calling"]["held"] is False
    assert "path" in by_name["tool_calling"]["detail"]
    assert result["qualifies"] is False
