"""The contract rules decide what every published spark_serving number means,
so they are pinned at their boundaries -- especially the shapes that look like
success and are not."""

from __future__ import annotations

import ast
import json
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


def test_json_object_supports_custom_required_keys_and_types():
    assert holds_json_object(_chat('{"status": "ok", "count": 2}'), {"status": str, "count": int}).held
    assert not holds_json_object(_chat('{"status": "ok", "count": true}'), {"status": str, "count": int}).held
    assert not holds_json_object(_chat('{"status": "ok"}'), {"status": str, "count": int}).held
    assert not holds_json_object(_chat("{}"), {}).held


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


# --- context ---------------------------------------------------------------


def test_context_holds_when_sentinel_is_returned():
    assert holds_context(_chat("SPARK-CTX-7F3A9C2E"), "SPARK-CTX-7F3A9C2E").held
    assert holds_context(_chat("The sentinel token is SPARK-CTX-7F3A9C2E."), "SPARK-CTX-7F3A9C2E").held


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


def test_a_probe_host_without_pillow_aborts_instead_of_failing_the_model(monkeypatch):
    """Measured 2026-09-01: a host missing Pillow reported
    'vision: held=False ModuleNotFoundError' against DeepSeek-V4-Flash, which
    is pixel-identical to the model refusing images. An environment error
    must surface as an error, never as a measurement."""
    import probe

    calls = []

    def fake_post(url, body, timeout=180.0, *, client=None):
        calls.append(body)
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        raise AssertionError("the vision request must never be sent")

    def no_pillow():
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", no_pillow)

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
    assert "HTTPStatusError" in by_name["vision"]["detail"]
    assert result["qualifies"] is False


@pytest.mark.parametrize(
    "exc",
    [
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
def test_probe_reraises_transient_and_transport_errors_on_vision(monkeypatch, exc):
    import probe

    def fake_post(url, body, timeout=180.0, *, client=None):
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

    def fake_post(url, body, timeout=180.0, *, client=None):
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


def test_probe_runs_all_four_contracts_across_multiple_trials_and_emits_version(monkeypatch):
    import probe

    calls = []

    def fake_post(url, body, timeout=180.0, *, client=None):
        calls.append(body)
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            return _chat("Red")
        content = body["messages"][0]["content"]
        if probe._CONTEXT_SENTINEL in content:
            return _chat(probe._CONTEXT_SENTINEL)
        return {"choices": [{"message": {"content": "def rev(x): pass"}}], "usage": {"completion_tokens": 12}}

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")

    result = probe.probe("http://example.invalid", "m", trials=3, context_tokens=200)
    assert result["contract_version"] == CONTRACT_VERSION
    assert result["trials"] == 3
    assert result["context_tokens"] == 200
    assert result["qualifies"] is True
    assert len(calls) == 3 * 4 + 1
    by_name = {c["name"]: c for c in result["contracts"]}
    assert set(by_name) == {"json_object", "tool_calling", "vision", "context"}
    for name, verdict in by_name.items():
        assert verdict["held"] is True, name
        assert "3/3 trials passed" in verdict["detail"]
    assert "context_s" in result["timings"]


def test_probe_disqualifies_when_any_single_trial_fails(monkeypatch):
    import probe

    context_calls = 0

    def fake_post(url, body, timeout=180.0, *, client=None):
        nonlocal context_calls
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            return _chat("Red")
        if probe._CONTEXT_SENTINEL in body["messages"][0]["content"]:
            context_calls += 1
            if context_calls == 2:
                return _chat("SPARK-CTX-WRONG")
            return _chat(probe._CONTEXT_SENTINEL)
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 5}}

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")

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
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            return _chat("Red")
        if probe._CONTEXT_SENTINEL in body["messages"][0]["content"]:
            raise _http_error(400, "context length exceeded")
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 5}}

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")

    result = probe.probe("http://example.invalid", "m", trials=2, context_tokens=200)
    by_name = {c["name"]: c for c in result["contracts"]}
    assert by_name["context"]["held"] is False
    assert "0/1 trials passed" in by_name["context"]["detail"]
    assert "HTTPStatusError" in by_name["context"]["detail"]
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

    def fake_probe(url, model, *, trials, context_tokens, fail_fast, contracts):
        captured.update(
            url=url,
            model=model,
            trials=trials,
            context_tokens=context_tokens,
            fail_fast=fail_fast,
            contracts=contracts,
        )
        return {"contract_version": CONTRACT_VERSION, "qualifies": True}

    monkeypatch.setattr(probe, "probe", fake_probe)
    rc = probe.main(
        ["--url", "http://example.invalid", "--model", "m", "--trials", "4", "--context-tokens", "4096"]
    )
    assert rc == 0
    assert captured == {
        "url": "http://example.invalid",
        "model": "m",
        "trials": 4,
        "context_tokens": 4096,
        "fail_fast": True,
        "contracts": None,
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
    monkeypatch.setattr(probe, "_red_png_data_uri", fail_if_called)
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
            return _chat('{"findings": []}')
        if "tools" in body:
            tool_calls_seen += 1
            if tool_calls_seen == 1:
                return _chat(
                    None,
                    finish_reason="tool_calls",
                    tool_calls=[
                        {"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}
                    ],
                )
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
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            return _chat("Red")
        if probe._CONTEXT_SENTINEL in body["messages"][0]["content"]:
            return _chat(probe._CONTEXT_SENTINEL)
        return {"choices": [{"message": {"content": "def rev(x): pass"}}], "usage": {"completion_tokens": 25}}

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")

    result = probe.probe("http://example.invalid", "m", trials=2, context_tokens=200, fail_fast=False)
    assert len(calls) == 2 * 4 + 1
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
            return _chat('{"findings": []}')
        if "tools" in body:
            order.append("tool_calling")
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            raise AssertionError("vision must not run when excluded")
        if probe._CONTEXT_SENTINEL in body["messages"][0]["content"]:
            raise AssertionError("context must not run when excluded")
        order.append("decode")
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 8}}

    def fail_if_called(*args, **kwargs):
        raise AssertionError("unselected fixture builder must not be called")

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", fail_if_called)
    monkeypatch.setattr(probe, "_build_context_prompt", fail_if_called)

    result = probe.probe(
        "http://example.invalid",
        "m",
        trials=2,
        contracts=("tool_calling", "json_object"),
    )
    assert order == ["json_object", "json_object", "tool_calling", "tool_calling", "decode"]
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

    def fake_probe(url, model, *, trials, context_tokens, fail_fast, contracts):
        captured.update(fail_fast=fail_fast, contracts=contracts)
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
    assert captured == {"fail_fast": False, "contracts": ("json_object", "vision")}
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
        if "response_format" in body:
            return _chat('{"findings": []}')
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 5}}

    monkeypatch.setattr(probe.httpx, "Client", TrackingClient)
    monkeypatch.setattr(probe, "_post", fake_post)

    probe.probe("http://example.invalid", "m", trials=2, contracts=("json_object",))
    assert len(created_clients) == 1
    assert created_clients[0].closed is True
    assert len(seen_clients) == 3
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
        if "response_format" in body:
            return _chat('{"findings": []}')
        if "tools" in body:
            return _chat(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'}}],
            )
        if isinstance(body["messages"][0]["content"], list):
            return _chat("Red")
        if probe._CONTEXT_SENTINEL in body["messages"][0]["content"]:
            return _chat(probe._CONTEXT_SENTINEL)
        return {"choices": [{"message": {"content": "def rev(x): pass"}}], "usage": {"completion_tokens": 12}}

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_red_png_data_uri", lambda: "data:image/png;base64,AAAA")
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
