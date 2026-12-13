"""persona_chat/probe.py only talks HTTP.

The endpoint is an operator-supplied URL handed to urllib, which will also open
`file:` and other schemes. `_http_endpoint` refuses anything that is not http(s)
before any request is built.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

# Load by path: suites/spark_serving/probe.py has the same module name, and
# pytest's pythonpath lists both suite directories.
_PATH = Path(__file__).resolve().parents[1] / "suites" / "persona_chat" / "probe.py"
_spec = importlib.util.spec_from_file_location("persona_chat_probe", _PATH)
assert _spec is not None and _spec.loader is not None
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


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
    def _run_main(self, fake_ask) -> tuple[int, dict]:
        buf = io.StringIO()
        with mock.patch.object(probe, "ask", side_effect=fake_ask):
            with contextlib.redirect_stdout(buf):
                rc = probe.main(["--url", "http://example.invalid", "--model", "test-model"])
        return rc, json.loads(buf.getvalue())

    def test_clean_run_returns_zero_with_full_denominator(self):
        def fake_ask(url, model, prompt, *, max_tokens=400):
            return "Cold enough. Keep moving.", 0.5, {"finish_reason": "stop"}

        rc, report = self._run_main(fake_ask)
        self.assertEqual(rc, 0)
        self.assertEqual(report["summary"]["qualify"], "4/4")
        self.assertEqual(report["summary"]["evaluated"], 4)
        self.assertEqual(report["summary"]["errors"], 0)
        self.assertEqual(report["summary"]["mean_s"], 0.5)
        self.assertEqual(report["summary"]["max_s"], 0.5)

    def test_transport_error_is_recorded_as_none_excluded_from_denominator_and_exits_one(self):
        calls = 0

        def fake_ask(url, model, prompt, *, max_tokens=400):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise urllib.error.URLError("connection refused")
            if calls == 3:
                return "", 0.4, {"finish_reason": "stop"}
            return "Cold enough. Keep moving.", 0.6, {"finish_reason": "stop"}

        rc, report = self._run_main(fake_ask)
        self.assertEqual(rc, 1)
        self.assertEqual(report["summary"]["qualify"], "2/3")
        self.assertEqual(report["summary"]["evaluated"], 3)
        self.assertEqual(report["summary"]["errors"], 1)
        errored = [p for p in report["prompts"] if "error" in p]
        self.assertEqual(len(errored), 1)
        self.assertIsNone(errored[0]["qualifies"])
        self.assertIn("URLError", errored[0]["error"])

    def test_all_transport_errors_returns_one_with_zero_evaluated(self):
        def fake_ask(url, model, prompt, *, max_tokens=400):
            raise TimeoutError("timed out")

        rc, report = self._run_main(fake_ask)
        self.assertEqual(rc, 1)
        self.assertEqual(report["summary"]["qualify"], "0/0")
        self.assertEqual(report["summary"]["evaluated"], 0)
        self.assertEqual(report["summary"]["errors"], 4)
        self.assertIsNone(report["summary"]["mean_s"])
        self.assertIsNone(report["summary"]["max_s"])
        self.assertTrue(all(p["qualifies"] is None for p in report["prompts"]))


if __name__ == "__main__":
    unittest.main()
