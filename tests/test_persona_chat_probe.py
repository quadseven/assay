"""persona_chat/probe.py only talks HTTP.

The endpoint is an operator-supplied URL handed to httpx. `_http_endpoint`
refuses anything that is not http(s) before any request is built.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx

# Load by path: suites/spark_serving/probe.py has the same module name, and
# pytest's pythonpath lists both suite directories.
_PATH = Path(__file__).resolve().parents[1] / "suites" / "persona_chat" / "probe.py"
_spec = importlib.util.spec_from_file_location("persona_chat_probe", _PATH)
assert _spec is not None and _spec.loader is not None
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _ok_response(body: bytes, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code,
        content=body,
        request=httpx.Request("POST", "http://example.invalid/v1/chat/completions"),
    )


class TestHttpEndpoint(unittest.TestCase):
    def test_http_and_https_pass_and_lose_a_trailing_slash(self):
        self.assertEqual(probe._http_endpoint("http://host:11434/"), "http://host:11434")
        self.assertEqual(probe._http_endpoint("https://host/v1"), "https://host/v1")

    def test_file_ftp_and_scheme_less_endpoints_are_refused(self):
        for bad in ("file:///etc/passwd", "ftp://host/", "host:11434", "//host/x", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    probe._http_endpoint(bad)

    def test_ask_refuses_a_file_url_before_opening_anything(self):
        with self.assertRaises(ValueError):
            probe.ask("file:///etc/passwd", "m", "hi", timeout=1)


class TestTransportErrorSeparation(unittest.TestCase):
    def _run_main(self, fake_ask, extra_args: list[str] | None = None) -> tuple[int, dict]:
        buf = io.StringIO()
        argv = ["--url", "http://example.invalid", "--model", "test-model", *(extra_args or [])]
        with mock.patch.object(probe, "ask", side_effect=fake_ask):
            with contextlib.redirect_stdout(buf):
                rc = probe.main(argv)
        return rc, json.loads(buf.getvalue())

    def test_clean_run_returns_zero_with_full_denominator(self):
        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            return "Cold enough. Keep moving.", 0.5, {"finish_reason": "stop"}

        rc, report = self._run_main(fake_ask)
        self.assertEqual(rc, 0)
        self.assertEqual(report["summary"]["qualify"], "4/4")
        self.assertIs(report["summary"]["qualifies"], True)
        self.assertIs(report["summary"]["full_suite_ran"], True)
        self.assertIs(report["summary"]["aborted_early"], False)
        self.assertEqual(report["summary"]["total_prompts"], 4)
        self.assertEqual(report["summary"]["selected_prompts"], 4)
        self.assertEqual(report["summary"]["evaluated"], 4)
        self.assertEqual(report["summary"]["errors"], 0)
        self.assertEqual(report["summary"]["mean_s"], 0.5)
        self.assertEqual(report["summary"]["max_s"], 0.5)

    def test_transport_error_is_recorded_as_none_excluded_from_denominator_and_exits_one(self):
        calls = 0

        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise httpx.ConnectError("connection refused")
            if calls == 3:
                return "", 0.4, {"finish_reason": "stop"}
            return "Cold enough. Keep moving.", 0.6, {"finish_reason": "stop"}

        rc, report = self._run_main(fake_ask)
        self.assertEqual(rc, 1)
        self.assertEqual(report["summary"]["qualify"], "2/3")
        self.assertIs(report["summary"]["qualifies"], False)
        self.assertIs(report["summary"]["full_suite_ran"], False)
        self.assertIs(report["summary"]["aborted_early"], False)
        self.assertEqual(report["summary"]["total_prompts"], 4)
        self.assertEqual(report["summary"]["selected_prompts"], 4)
        self.assertEqual(report["summary"]["evaluated"], 3)
        self.assertEqual(report["summary"]["errors"], 1)
        errored = [p for p in report["prompts"] if "error" in p]
        self.assertEqual(len(errored), 1)
        self.assertIsNone(errored[0]["qualifies"])
        self.assertIn("ConnectError", errored[0]["error"])

    def test_all_transport_errors_returns_one_with_zero_evaluated(self):
        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            raise TimeoutError("timed out")

        rc, report = self._run_main(fake_ask)
        self.assertEqual(rc, 1)
        self.assertEqual(report["summary"]["qualify"], "0/0")
        self.assertIs(report["summary"]["qualifies"], False)
        self.assertIs(report["summary"]["full_suite_ran"], False)
        self.assertIs(report["summary"]["aborted_early"], False)
        self.assertEqual(report["summary"]["total_prompts"], 4)
        self.assertEqual(report["summary"]["selected_prompts"], 4)
        self.assertEqual(report["summary"]["evaluated"], 0)
        self.assertEqual(report["summary"]["errors"], 4)
        self.assertIsNone(report["summary"]["mean_s"])
        self.assertIsNone(report["summary"]["max_s"])
        self.assertTrue(all(p["qualifies"] is None for p in report["prompts"]))


class TestResponseEnvelopeValidation(unittest.TestCase):
    def _ask_with_body(self, body: bytes) -> tuple[str, float, dict]:
        with mock.patch.object(httpx.Client, "post", return_value=_ok_response(body)):
            return probe.ask("http://example.invalid", "test-model", "hi", timeout=1)

    def _run_main_with_body(self, body: bytes) -> tuple[int, dict]:
        buf = io.StringIO()
        with mock.patch.object(httpx.Client, "post", side_effect=lambda *a, **kw: _ok_response(body)):
            with contextlib.redirect_stdout(buf):
                rc = probe.main(["--url", "http://example.invalid", "--model", "test-model"])
        return rc, json.loads(buf.getvalue())

    def test_http_200_error_envelope_dict_raises_probe_response_error(self):
        body = json.dumps({"error": {"message": "upstream overloaded", "type": "server_error"}}).encode()
        with self.assertRaises(probe.ProbeResponseError) as ctx:
            self._ask_with_body(body)
        self.assertIn("upstream overloaded", str(ctx.exception))

    def test_http_200_error_envelope_string_raises_probe_response_error(self):
        body = json.dumps({"error": "gateway timeout"}).encode()
        with self.assertRaises(probe.ProbeResponseError) as ctx:
            self._ask_with_body(body)
        self.assertIn("gateway timeout", str(ctx.exception))

    def test_http_200_null_error_with_valid_choices_succeeds(self):
        body = json.dumps(
            {
                "error": None,
                "choices": [{"message": {"content": "Keep moving."}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 3},
            }
        ).encode()
        content, _elapsed, diagnosis = self._ask_with_body(body)
        self.assertEqual(content, "Keep moving.")
        self.assertEqual(diagnosis["finish_reason"], "stop")
        self.assertEqual(diagnosis["completion_tokens"], 3)
        self.assertFalse(diagnosis["thinking_overrun"])

    def test_missing_or_empty_choices_raises_probe_response_error(self):
        for payload in (
            {"id": "chatcmpl-1"},
            {"choices": []},
            {"choices": None},
            {"choices": "not-a-list"},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(probe.ProbeResponseError):
                    self._ask_with_body(json.dumps(payload).encode())

    def test_malformed_choice_or_message_shape_raises_probe_response_error(self):
        for payload in (
            {"choices": ["not-a-dict"]},
            {"choices": [None]},
            {"choices": [{}]},
            {"choices": [{"message": None}]},
            {"choices": [{"message": "plain string"}]},
            {"choices": [{"message": {"content": ["not-a-string"]}}]},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(probe.ProbeResponseError):
                    self._ask_with_body(json.dumps(payload).encode())

    def test_non_json_html_body_raises_probe_response_error(self):
        with self.assertRaises(probe.ProbeResponseError):
            self._ask_with_body(b"<html><body>502 Bad Gateway</body></html>")

    def test_invalid_utf8_body_raises_probe_response_error(self):
        with self.assertRaises(probe.ProbeResponseError):
            self._ask_with_body(b"\xff\xfe\xfd")

    def test_non_object_json_raises_probe_response_error_with_type(self):
        for raw, expected_type in ((b"[]", "list"), (b'"hello"', "str"), (b"42", "int")):
            with self.subTest(raw=raw):
                with self.assertRaises(probe.ProbeResponseError) as ctx:
                    self._ask_with_body(raw)
                self.assertIn(expected_type, str(ctx.exception))

    def test_valid_empty_replies_and_thinking_overrun_are_preserved(self):
        for payload, expect_overrun in (
            ({"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}, False),
            ({"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}, False),
            (
                {
                    "choices": [
                        {
                            "message": {"content": "", "reasoning": "still deliberating"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"completion_tokens": 400},
                },
                True,
            ),
            (
                {
                    "choices": [
                        {
                            "message": {"content": None, "reasoning_content": "still thinking"},
                            "finish_reason": "length",
                        }
                    ]
                },
                True,
            ),
        ):
            with self.subTest(payload=payload):
                content, _elapsed, diagnosis = self._ask_with_body(json.dumps(payload).encode())
                self.assertEqual(content, "")
                self.assertEqual(diagnosis["thinking_overrun"], expect_overrun)

    def test_main_records_http_200_error_envelope_and_html_as_probe_errors(self):
        for body in (
            json.dumps({"error": {"message": "proxy error"}}).encode(),
            json.dumps({"choices": []}).encode(),
            b"<html><body>502 Bad Gateway</body></html>",
        ):
            with self.subTest(body=body):
                rc, report = self._run_main_with_body(body)
                self.assertEqual(rc, 1)
                self.assertEqual(report["summary"]["qualify"], "0/0")
                self.assertEqual(report["summary"]["evaluated"], 0)
                self.assertEqual(report["summary"]["errors"], 4)
                self.assertTrue(all(p["qualifies"] is None for p in report["prompts"]))
                self.assertTrue(all("ProbeResponseError" in p["error"] for p in report["prompts"]))

    def test_main_still_grades_valid_empty_reply_and_thinking_overrun(self):
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning": "deliberating"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"completion_tokens": 400},
            }
        ).encode()
        rc, report = self._run_main_with_body(body)
        self.assertEqual(rc, 0)
        self.assertEqual(report["summary"]["qualify"], "0/4")
        self.assertEqual(report["summary"]["evaluated"], 4)
        self.assertEqual(report["summary"]["errors"], 0)
        self.assertTrue(all(p["qualifies"] is False for p in report["prompts"]))
        self.assertTrue(all(p["diagnosis"]["thinking_overrun"] is True for p in report["prompts"]))


class TestHttpxPoolingAndCliFlags(unittest.TestCase):
    def _run_main(self, fake_ask, extra_args: list[str] | None = None) -> tuple[int, dict]:
        buf = io.StringIO()
        argv = ["--url", "http://example.invalid", "--model", "test-model", *(extra_args or [])]
        with mock.patch.object(probe, "ask", side_effect=fake_ask):
            with contextlib.redirect_stdout(buf):
                rc = probe.main(argv)
        return rc, json.loads(buf.getvalue())

    def test_main_shares_one_httpx_client_across_all_prompts(self):
        seen_clients: list[httpx.Client] = []

        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            seen_clients.append(client)
            return "Cold enough. Keep moving.", 0.25, {"finish_reason": "stop"}

        rc, _report = self._run_main(fake_ask)
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen_clients), 4)
        self.assertIsInstance(seen_clients[0], httpx.Client)
        self.assertTrue(all(c is seen_clients[0] for c in seen_clients))

    def test_ask_uses_provided_client_and_raises_for_http_status_error(self):
        body = json.dumps(
            {"choices": [{"message": {"content": "Move along."}, "finish_reason": "stop"}]}
        ).encode()
        client = mock.MagicMock(spec=httpx.Client)
        client.post.return_value = _ok_response(body)

        content, _elapsed, _diag = probe.ask(
            "http://example.invalid/", "test-model", "hi", timeout=12.5, max_tokens=200, client=client
        )
        self.assertEqual(content, "Move along.")
        client.post.assert_called_once_with(
            "http://example.invalid/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 200,
                "stream": False,
                "temperature": 0.0,
                "seed": 0,
            },
            timeout=12.5,
        )

        client.post.return_value = _ok_response(b"internal error", status_code=500)
        with self.assertRaises(httpx.HTTPStatusError):
            probe.ask("http://example.invalid", "test-model", "hi", client=client)

    def test_timeout_flag_is_forwarded_and_invalid_values_are_rejected(self):
        seen_timeouts: list[float] = []

        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            seen_timeouts.append(timeout)
            return "Cold enough. Keep moving.", 0.2, {"finish_reason": "stop"}

        rc, _ = self._run_main(fake_ask, ["--timeout", "42.5"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen_timeouts, [42.5, 42.5, 42.5, 42.5])

        for bad in ("0", "-1", "nan", "inf", "-inf"):
            with self.subTest(timeout=bad):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        probe.main(["--url", "http://example.invalid", "--model", "m", "--timeout", bad])
                self.assertNotEqual(ctx.exception.code, 0)
                self.assertIn("--timeout", stderr.getvalue())

    def test_fail_fast_stops_on_first_contract_failure(self):
        calls = 0

        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            nonlocal calls
            calls += 1
            return "", 0.3, {"finish_reason": "stop"}

        rc, report = self._run_main(fake_ask, ["--fail-fast"])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, 1)
        self.assertEqual(len(report["prompts"]), 1)
        self.assertEqual(report["summary"]["qualify"], "0/1")
        self.assertIs(report["summary"]["qualifies"], False)
        self.assertIs(report["summary"]["full_suite_ran"], False)
        self.assertIs(report["summary"]["aborted_early"], True)
        self.assertEqual(report["summary"]["total_prompts"], 4)
        self.assertEqual(report["summary"]["selected_prompts"], 4)
        self.assertEqual(report["summary"]["evaluated"], 1)
        self.assertEqual(report["summary"]["errors"], 0)
        self.assertEqual(report["summary"]["mean_s"], 0.3)
        self.assertEqual(report["summary"]["max_s"], 0.3)

    def test_fail_fast_stops_on_first_transport_or_response_error_with_none_timings(self):
        for exc in (httpx.ConnectError("connection refused"), probe.ProbeResponseError("bad envelope")):
            with self.subTest(exc=type(exc).__name__):
                calls = 0

                def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None, _exc=exc):
                    nonlocal calls
                    calls += 1
                    raise _exc

                rc, report = self._run_main(fake_ask, ["--fail-fast"])
                self.assertEqual(rc, 1)
                self.assertEqual(calls, 1)
                self.assertEqual(len(report["prompts"]), 1)
                self.assertEqual(report["summary"]["qualify"], "0/0")
                self.assertIs(report["summary"]["qualifies"], False)
                self.assertIs(report["summary"]["full_suite_ran"], False)
                self.assertIs(report["summary"]["aborted_early"], True)
                self.assertEqual(report["summary"]["total_prompts"], 4)
                self.assertEqual(report["summary"]["selected_prompts"], 4)
                self.assertEqual(report["summary"]["evaluated"], 0)
                self.assertEqual(report["summary"]["errors"], 1)
                self.assertIsNone(report["summary"]["mean_s"])
                self.assertIsNone(report["summary"]["max_s"])

    def test_fail_fast_after_one_pass_and_one_transport_error_does_not_qualify(self):
        calls = 0

        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                return "Cold enough. Keep moving.", 0.4, {"finish_reason": "stop"}
            raise httpx.ConnectError("connection refused")

        rc, report = self._run_main(fake_ask, ["--fail-fast"])
        self.assertEqual(rc, 1)
        self.assertEqual(calls, 2)
        self.assertEqual(len(report["prompts"]), 2)
        self.assertEqual(report["summary"]["qualify"], "1/1")
        self.assertIs(report["summary"]["qualifies"], False)
        self.assertIs(report["summary"]["full_suite_ran"], False)
        self.assertIs(report["summary"]["aborted_early"], True)
        self.assertEqual(report["summary"]["total_prompts"], 4)
        self.assertEqual(report["summary"]["selected_prompts"], 4)
        self.assertEqual(report["summary"]["evaluated"], 1)
        self.assertEqual(report["summary"]["errors"], 1)
        self.assertEqual(report["summary"]["mean_s"], 0.4)
        self.assertEqual(report["summary"]["max_s"], 0.4)

    def test_fail_fast_on_last_prompt_is_not_aborted_early(self):
        for kind in ("contract_failure", "transport_error"):
            with self.subTest(kind=kind):
                calls = 0

                def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None, _kind=kind):
                    nonlocal calls
                    calls += 1
                    if calls == 4:
                        if _kind == "contract_failure":
                            return "", 0.3, {"finish_reason": "stop"}
                        raise httpx.ConnectError("connection refused")
                    return "Cold enough. Keep moving.", 0.5, {"finish_reason": "stop"}

                rc, report = self._run_main(fake_ask, ["--fail-fast"])
                self.assertEqual(calls, 4)
                self.assertEqual(len(report["prompts"]), 4)
                self.assertIs(report["summary"]["aborted_early"], False)
                self.assertIs(report["summary"]["qualifies"], False)
                self.assertEqual(report["summary"]["total_prompts"], 4)
                self.assertEqual(report["summary"]["selected_prompts"], 4)
                if kind == "contract_failure":
                    self.assertEqual(rc, 0)
                    self.assertEqual(report["summary"]["qualify"], "3/4")
                    self.assertIs(report["summary"]["full_suite_ran"], True)
                    self.assertEqual(report["summary"]["evaluated"], 4)
                    self.assertEqual(report["summary"]["errors"], 0)
                else:
                    self.assertEqual(rc, 1)
                    self.assertEqual(report["summary"]["qualify"], "3/3")
                    self.assertIs(report["summary"]["full_suite_ran"], False)
                    self.assertEqual(report["summary"]["evaluated"], 3)
                    self.assertEqual(report["summary"]["errors"], 1)

    def test_prompts_flag_filters_deduplicates_and_preserves_canonical_order(self):
        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            return "Cold enough. Keep moving.", 0.4, {"finish_reason": "stop"}

        rc, report = self._run_main(fake_ask, ["--prompts", "essay_bait, greeting, greeting"])
        self.assertEqual(rc, 0)
        self.assertEqual([p["name"] for p in report["prompts"]], ["greeting", "essay_bait"])
        self.assertEqual(report["summary"]["qualify"], "2/2")
        self.assertIs(report["summary"]["qualifies"], False)
        self.assertIs(report["summary"]["full_suite_ran"], False)
        self.assertIs(report["summary"]["aborted_early"], False)
        self.assertEqual(report["summary"]["total_prompts"], 4)
        self.assertEqual(report["summary"]["selected_prompts"], 2)
        self.assertEqual(report["summary"]["evaluated"], 2)
        self.assertEqual(report["summary"]["errors"], 0)

    def test_prompts_flag_with_all_four_canonical_prompts_counts_as_full_suite(self):
        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            return "Cold enough. Keep moving.", 0.4, {"finish_reason": "stop"}

        rc, report = self._run_main(
            fake_ask,
            ["--prompts", "essay_bait,reasoning_bait,refusal_bait,greeting"],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            [p["name"] for p in report["prompts"]],
            ["greeting", "refusal_bait", "reasoning_bait", "essay_bait"],
        )
        self.assertEqual(report["summary"]["qualify"], "4/4")
        self.assertIs(report["summary"]["qualifies"], True)
        self.assertIs(report["summary"]["full_suite_ran"], True)
        self.assertIs(report["summary"]["aborted_early"], False)
        self.assertEqual(report["summary"]["total_prompts"], 4)
        self.assertEqual(report["summary"]["selected_prompts"], 4)
        self.assertEqual(report["summary"]["evaluated"], 4)
        self.assertEqual(report["summary"]["errors"], 0)

    def test_prompts_flag_rejects_empty_and_unknown_names(self):
        for bad in ("", "   ", "nonexistent", "greeting,unknown_prompt", "greeting,"):
            with self.subTest(prompts=bad):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        probe.main(["--url", "http://example.invalid", "--model", "m", "--prompts", bad])
                self.assertNotEqual(ctx.exception.code, 0)

        with self.assertRaises(ValueError):
            probe._resolve_prompts("greeting")
        with self.assertRaises(ValueError):
            probe._resolve_prompts([])

    def test_workers_runs_prompts_concurrently_bounded_and_preserves_canonical_order(self):
        """Verify --workers bounds concurrency and keeps canonical prompt order and verdicts."""
        active = 0
        peak = 0
        lock = threading.Lock()
        barrier = threading.Barrier(2)
        delays = {
            "Cold night": 0.06,
            "bandits": 0.04,
            "three silver": 0.02,
            "Tell me about this pass": 0.0,
        }

        def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if "Cold night" in prompt or "bandits" in prompt:
                    barrier.wait(timeout=2.0)
                for key, delay in delays.items():
                    if key in prompt:
                        time.sleep(delay)
                        break
                if "bandits" in prompt:
                    raise httpx.ConnectError("connection refused")
                if "three silver" in prompt:
                    return "", 0.2, {"finish_reason": "stop"}
                return "Cold enough. Keep moving.", 0.3, {"finish_reason": "stop"}
            finally:
                with lock:
                    active -= 1

        rc, report = self._run_main(fake_ask, ["--workers", "2"])
        self.assertEqual(rc, 1)
        self.assertEqual(peak, 2)
        self.assertEqual(
            [p["name"] for p in report["prompts"]],
            ["greeting", "refusal_bait", "reasoning_bait", "essay_bait"],
        )
        self.assertIs(report["prompts"][0]["qualifies"], True)
        self.assertIsNone(report["prompts"][1]["qualifies"])
        self.assertIn("ConnectError", report["prompts"][1]["error"])
        self.assertIs(report["prompts"][2]["qualifies"], False)
        self.assertIs(report["prompts"][3]["qualifies"], True)
        self.assertEqual(report["summary"]["qualify"], "2/3")
        self.assertEqual(report["summary"]["errors"], 1)
        self.assertIs(report["summary"]["qualifies"], False)

    def test_workers_rejects_non_positive_values(self):
        """Verify --workers < 1 is rejected by CLI argument validation."""
        for bad in ("0", "-2"):
            with self.subTest(workers=bad):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        probe.main(["--url", "http://example.invalid", "--model", "m", "--workers", bad])
                self.assertNotEqual(ctx.exception.code, 0)
                self.assertIn("--workers", stderr.getvalue())


class TestDocsAndDocstringParity(unittest.TestCase):
    _ROOT = Path(__file__).resolve().parents[1]
    _SUITE_README = _ROOT / "suites" / "persona_chat" / "README.md"
    _ROOT_README = _ROOT / "README.md"

    def _probe_cli_flags(self) -> set[str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                probe.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        flags = set(re.findall(r"--[a-z][a-z0-9-]*", buf.getvalue()))
        flags.discard("--help")
        self.assertTrue(flags, "expected CLI flags from probe.py --help")
        return flags

    def test_probe_docstring_references_persona_contracts(self):
        doc = probe.__doc__ or ""
        self.assertIn("persona_contracts.py", doc)
        self.assertIsNone(
            re.search(r"(?<![A-Za-z0-9_])contracts\.py\b", doc),
            "probe.py module docstring should reference persona_contracts.py, not bare contracts.py",
        )

    def test_suite_readme_documents_cli_flags_prompts_envelope_output_and_exit_code(self):
        import persona_prompts

        readme = self._SUITE_README.read_text(encoding="utf-8")
        self.assertTrue(readme.isascii(), "suites/persona_chat/README.md must stay ASCII-only")

        for flag in sorted(self._probe_cli_flags()):
            with self.subTest(flag=flag):
                self.assertIn(flag, readme)

        for prompt_name in persona_prompts.PROMPTS:
            with self.subTest(prompt=prompt_name):
                self.assertIn(prompt_name, readme)

        self.assertIn("ProbeResponseError", readme)
        self.assertIn("HTTP 200", readme)
        for key in ("qualifies", "diagnosis", "summary"):
            with self.subTest(output_key=key):
                self.assertIn(key, readme)
        self.assertRegex(readme, r"(?i)exits?\s+`?1`?")

    def test_root_readme_documents_persona_chat_cli_flags(self):
        readme = self._ROOT_README.read_text(encoding="utf-8")
        self.assertTrue(readme.isascii(), "README.md must stay ASCII-only")
        match = re.search(r"^## Configuration\s*$(.*?)(?=^## |\Z)", readme, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(match, "README.md must contain a ## Configuration section")
        config_section = match.group(1)
        for flag in sorted(self._probe_cli_flags()):
            with self.subTest(flag=flag):
                self.assertIn(flag, config_section)


class TestCheckpointResume(unittest.TestCase):
    def _run_main(self, fake_ask, extra_args: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        argv = ["--url", "http://example.invalid", "--model", "test-model", *extra_args]
        with mock.patch.object(probe, "ask", side_effect=fake_ask):
            with contextlib.redirect_stdout(buf):
                rc = probe.main(argv)
        return rc, json.loads(buf.getvalue())

    def test_checkpoint_writes_resumes_and_retries_transport_errors_with_workers(self):
        """Verify --checkpoint persists completed prompts, skips them on resume, and retries errors."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "persona.checkpoint.jsonl"
            first_seen: list[str] = []

            def fake_first(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
                first_seen.append(prompt)
                if "bandits" in prompt:
                    raise httpx.ConnectError("connection refused")
                return "Cold enough. Keep moving.", 0.25, {"finish_reason": "stop"}

            rc1, report1 = self._run_main(fake_first, ["--workers", "2", "--checkpoint", str(ckpt)])
            self.assertEqual(rc1, 1)
            self.assertEqual(len(first_seen), 4)
            self.assertEqual(report1["summary"]["errors"], 1)

            resume_seen: list[str] = []

            def fake_resume(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
                resume_seen.append(prompt)
                return "Cold enough. Keep moving.", 0.3, {"finish_reason": "stop"}

            rc2, report2 = self._run_main(fake_resume, ["--workers", "2", "--checkpoint", str(ckpt)])
            self.assertEqual(rc2, 0)
            self.assertEqual(len(resume_seen), 1)
            self.assertIn("bandits", resume_seen[0])
            self.assertEqual(
                [p["name"] for p in report2["prompts"]],
                ["greeting", "refusal_bait", "reasoning_bait", "essay_bait"],
            )
            self.assertEqual(report2["summary"]["qualify"], "4/4")
            self.assertIs(report2["summary"]["qualifies"], True)

    def test_checkpoint_preserves_fail_fast_semantics(self):
        """Verify --checkpoint with --fail-fast skips cached passing prompts and stops on failure."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ff.checkpoint.jsonl"
            first_calls = 0

            def fake_first(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
                nonlocal first_calls
                first_calls += 1
                if first_calls == 1:
                    return "Cold enough. Keep moving.", 0.2, {"finish_reason": "stop"}
                raise httpx.ConnectError("connection refused")

            rc1, report1 = self._run_main(fake_first, ["--fail-fast", "--checkpoint", str(ckpt)])
            self.assertEqual(rc1, 1)
            self.assertEqual(first_calls, 2)
            self.assertIs(report1["summary"]["aborted_early"], True)

            resume_calls = 0

            def fake_resume(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
                nonlocal resume_calls
                resume_calls += 1
                return "", 0.1, {"finish_reason": "stop"}

            rc2, report2 = self._run_main(fake_resume, ["--fail-fast", "--checkpoint", str(ckpt)])
            self.assertEqual(rc2, 0)
            self.assertEqual(resume_calls, 1)
            self.assertEqual([p["name"] for p in report2["prompts"]], ["greeting", "refusal_bait"])
            self.assertIs(report2["summary"]["aborted_early"], True)
            self.assertEqual(report2["summary"]["qualify"], "1/2")

    def test_checkpoint_metadata_mismatch_and_truncated_tail(self):
        """Verify CheckpointError on metadata mismatch and crash-safe truncated-tail recovery."""
        import tempfile

        import checkpoint as checkpoint_mod

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "tail.checkpoint.jsonl"
            calls: list[str] = []

            def fake_ask(url, model, prompt, *, timeout=180.0, max_tokens=400, client=None):
                calls.append(prompt)
                return "Cold enough. Keep moving.", 0.2, {"finish_reason": "stop"}

            rc, _ = self._run_main(fake_ask, ["--checkpoint", str(ckpt)])
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 4)

            with mock.patch.object(probe, "ask", side_effect=fake_ask):
                with self.assertRaises(checkpoint_mod.CheckpointError):
                    probe.main(
                        [
                            "--url",
                            "http://example.invalid",
                            "--model",
                            "other-model",
                            "--checkpoint",
                            str(ckpt),
                        ]
                    )

            lines = ckpt.read_text(encoding="utf-8").splitlines()
            ckpt.write_text("\n".join(lines[:-1]) + '\n{"type":"item","key":"essay_bait"', encoding="utf-8")

            calls.clear()
            rc2, report2 = self._run_main(fake_ask, ["--checkpoint", str(ckpt)])
            self.assertEqual(rc2, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(report2["summary"]["qualify"], "4/4")


if __name__ == "__main__":
    unittest.main()
