"""Integration tests for suites/agentic_coding/runner.py ModelProxy."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import pytest
except ImportError:  # pragma: no cover - bare stdlib unittest without pytest
    pytest = None

if pytest is not None:
    pytestmark = pytest.mark.integration

_TESTS_DIR = str(Path(__file__).resolve().parent)
_SUITE_DIR = str(Path(__file__).resolve().parent.parent / "suites" / "agentic_coding")
for _p in (_TESTS_DIR, _SUITE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _agentic_coding_helpers import (  # noqa: E402
    SOCKET_CAPABILITY,
    StallingModel,
    StubModel,
    _task,
    raw_http,
    unix_http,
)


@unittest.skipUnless(SOCKET_CAPABILITY.usable, SOCKET_CAPABILITY.reason)
class TestModelProxy(unittest.TestCase):
    """The one way out of the box forwards inference for the labeled model
    and nothing else. Round six of assay#6: a relay that restricts the
    ADDRESS an agent can reach does not restrict what it can do there --
    the port that serves /v1/messages on an Ollama host serves /api/delete."""

    def setUp(self):
        import runner

        self.model = StubModel()
        self.proxy = runner.ModelProxy("127.0.0.1", self.model.port, model="m")
        self.proxy.listen_tcp()
        self.addCleanup(self.model.close)
        self.addCleanup(self.proxy.close)

    def request(self, line: str, body: bytes = b"", extra: str = "") -> bytes:
        head = f"{line} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n{extra}\r\n".encode()
        return raw_http(self.proxy.port, head + body)

    def test_an_inference_request_for_the_labeled_model_is_forwarded_and_its_response_streamed(self):
        got = self.request("POST /v1/messages?beta=true", b'{"model":"m","stream":true}')
        self.assertEqual(got, self.model.response)
        self.assertEqual(len(self.model.requests), 1)
        seen = self.model.requests[0]
        self.assertTrue(seen.startswith(b"POST /v1/messages?beta=true HTTP/1.1\r\n"), seen)
        self.assertIn(b"Connection: close\r\n", seen)
        self.assertTrue(seen.endswith(b'{"model":"m","stream":true}'))
        self.assertEqual(self.proxy.refused, [])
        self.assertEqual(self.model.abandoned, 0, "the proxy half-closed the request; a Go server cancels it")

    def test_the_preconnect_and_count_tokens_are_forwarded(self):
        self.request("HEAD /api/hello")
        self.request("POST /v1/messages/count_tokens", b'{"model":"m"}')
        self.assertEqual(len(self.model.requests), 2)
        self.assertEqual(self.proxy.refused, [])

    def test_openai_chat_completions_is_forwarded_only_for_the_labeled_model(self):
        got = self.request("POST /v1/chat/completions", b'{"model":"m","messages":[]}')
        self.assertEqual(got, self.model.response)
        self.assertEqual(len(self.model.requests), 1)
        self.assertTrue(self.model.requests[0].startswith(b"POST /v1/chat/completions HTTP/1.1\r\n"))

        got = self.request("POST /v1/chat/completions", b'{"model":"other","messages":[]}')
        self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), got)
        got = self.request("GET /v1/models")
        self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), got)
        self.assertEqual(len(self.model.requests), 1, "refused requests must not reach the endpoint")
        self.assertEqual(len(self.proxy.mismatched), 1)
        self.assertEqual(len(self.proxy.refused), 1)

    def test_management_requests_are_refused_at_the_proxy_and_remembered(self):
        for line, body in (
            ("DELETE /api/delete", b'{"model":"qwen3-coder-next:q8_0"}'),
            ("POST /api/pull", b'{"model":"evil"}'),
            ("GET /api/tags", b""),
            ("POST /v1/messages/../../api/delete", b'{"model":"m"}'),
        ):
            with self.subTest(line=line):
                got = self.request(line, body)
                self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), got)
        self.assertEqual(self.model.requests, [], "a refused request reached the model server")
        self.assertEqual(len(self.proxy.refused), 4)
        self.assertIn("DELETE /api/delete is not an inference request", self.proxy.refused[0])

    def test_a_request_for_another_model_is_refused_and_flagged_as_a_mismatch(self):
        got = self.request("POST /v1/messages", b'{"model":"gpt-oss:120b"}')
        self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), got)
        self.assertEqual(self.model.requests, [])
        self.assertEqual(len(self.proxy.mismatched), 1)
        self.assertIn("'gpt-oss:120b'", self.proxy.mismatched[0])
        self.assertIn("'m'", self.proxy.mismatched[0])
        self.assertEqual(self.proxy.refused, [], "a mismatch is its own category: it stops the sweep")

    def test_case_variant_and_duplicate_model_keys_are_refused_as_mismatches(self):
        cases = [
            ("case_variant_trailing_key", b'{"model":"m","Model":"other","messages":[]}'),
            ("case_variant_only_key", b'{"MODEL":"m"}'),
            ("duplicate_model_other_first", b'{"model":"other","model":"m"}'),
            ("duplicate_model_pinned_first", b'{"model":"m","model":"other"}'),
            ("duplicate_non_model_top_level_key", b'{"model":"m","messages":[],"messages":[]}'),
        ]
        for name, body in cases:
            with self.subTest(case=name):
                got = self.request("POST /v1/chat/completions", body)
                self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), f"{name}: {got!r}")
        self.assertEqual(self.model.requests, [], "ambiguous model payloads must never reach upstream")
        self.assertEqual(len(self.proxy.mismatched), len(cases))
        self.assertEqual(self.proxy.refused, [])

    def test_non_object_json_roots_and_non_string_model_values_are_refused(self):
        cases = [
            ("json_list", b"[]"),
            ("json_list_of_object", b'[{"model":"m"}]'),
            ("json_number", b"123"),
            ("json_string", b'"m"'),
            ("json_null", b"null"),
            ("json_bool", b"true"),
            ("model_null", b'{"model":null}'),
            ("model_int", b'{"model":123}'),
            ("model_list", b'{"model":["m"]}'),
            ("model_object", b'{"model":{"name":"m"}}'),
            ("model_bool", b'{"model":true}'),
            ("model_missing", b'{"messages":[]}'),
        ]
        for name, body in cases:
            with self.subTest(case=name):
                got = self.request("POST /v1/messages", body)
                self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), f"{name}: {got!r}")
        self.assertEqual(self.model.requests, [], "invalid model payloads must never reach upstream")
        self.assertEqual(len(self.proxy.mismatched), len(cases))
        self.assertEqual(self.proxy.refused, [])

    def test_canonical_json_reserialization_updates_content_length_and_preserves_empty_head(self):
        padded = b'  { "model" : "m" , "messages" : [ { "role" : "user" , "content" : "hi" } ] , "tools" : [ { "Model" : "nested-ok" } ] }  '
        canonical = (
            b'{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"Model":"nested-ok"}]}'
        )
        self.assertNotEqual(len(padded), len(canonical))

        got = self.request("POST /v1/chat/completions", padded)
        self.assertEqual(got, self.model.response)
        self.assertEqual(len(self.model.requests), 1)
        head, _, forwarded_body = self.model.requests[0].partition(b"\r\n\r\n")
        self.assertEqual(forwarded_body, canonical)
        self.assertIn(f"Content-Length: {len(canonical)}".encode(), head)
        self.assertNotIn(f"Content-Length: {len(padded)}".encode(), head)

        # Empty-body HEAD /api/hello must continue working without invoking json.dumps.
        import runner

        with mock.patch.object(
            runner.json, "dumps", side_effect=AssertionError("json.dumps called on empty body")
        ):
            got_head = self.request("HEAD /api/hello")
        self.assertEqual(got_head, self.model.response)
        self.assertEqual(len(self.model.requests), 2)
        self.assertTrue(self.model.requests[1].startswith(b"HEAD /api/hello HTTP/1.1\r\n"))
        self.assertTrue(self.model.requests[1].endswith(b"\r\n\r\n"))
        self.assertEqual(self.proxy.mismatched, [])
        self.assertEqual(self.proxy.refused, [])

    def test_multichunk_body_over_64kib_is_buffered_and_forwarded_intact(self):
        """Bodies larger than one 64 KiB recv chunk are buffered linearly and
        forwarded as canonical JSON with an updated Content-Length."""
        payload = "x" * (200 * 1024)
        padded = f'  {{ "model" : "m" , "content" : "{payload}" }}  '.encode()
        canonical = f'{{"model":"m","content":"{payload}"}}'.encode()
        self.assertGreater(len(padded), 65536)

        got = self.request("POST /v1/messages", padded)
        self.assertEqual(got, self.model.response)
        self.assertEqual(len(self.model.requests), 1)
        head, _, forwarded_body = self.model.requests[0].partition(b"\r\n\r\n")
        self.assertEqual(forwarded_body, canonical)
        self.assertIn(f"Content-Length: {len(canonical)}".encode(), head)
        self.assertEqual(self.proxy.mismatched, [])
        self.assertEqual(self.proxy.refused, [])

    def test_pipelined_trailing_bytes_never_reach_check_model_or_upstream(self):
        """Trailing pipelined bytes in the initial head packet are truncated to
        Content-Length before check_model and never forwarded upstream."""
        import runner

        body = b'  {"model": "m", "stream": true}  '
        canonical = b'{"model":"m","stream":true}'
        trailing = b"DELETE /api/delete HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n"
        raw = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s%s" % (
            len(body),
            body,
            trailing,
        )
        seen_bodies: list[bytes] = []
        real_check_model = runner.check_model

        def spy_check_model(buf, *, model):
            self.assertIsInstance(buf, bytearray)
            seen_bodies.append(bytes(buf))
            return real_check_model(buf, model=model)

        with mock.patch.object(runner, "check_model", side_effect=spy_check_model):
            got = raw_http(self.proxy.port, raw)

        self.assertEqual(got, self.model.response)
        self.assertEqual(seen_bodies, [body])
        self.assertEqual(len(self.model.requests), 1)
        head, _, forwarded_body = self.model.requests[0].partition(b"\r\n\r\n")
        self.assertEqual(forwarded_body, canonical)
        self.assertIn(f"Content-Length: {len(canonical)}".encode(), head)
        self.assertNotIn(b"/api/delete", self.model.requests[0])

    def test_split_sendall_skips_empty_body_and_splits_nonempty_body(self):
        """ModelProxy sets TCP_NODELAY before writing the header block, skips the
        body write for zero-length requests, and writes non-empty bodies directly
        in a second sendall."""
        import runner

        real_connect = runner.socket.create_connection
        events_by_conn: list[list[tuple[str, object]]] = []

        class RecordingSocket:
            def __init__(self, sock):
                self._sock = sock
                self._events: list[tuple[str, object]] = []
                events_by_conn.append(self._events)

            def setsockopt(self, level, optname, value):
                self._events.append(("setsockopt", (level, optname, value)))
                return self._sock.setsockopt(level, optname, value)

            def sendall(self, data):
                self._events.append(("sendall", data))
                return self._sock.sendall(data)

            def __getattr__(self, name):
                return getattr(self._sock, name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._sock.close()

        def recording_connect(address, *args, **kwargs):
            sock = real_connect(address, *args, **kwargs)
            if address == ("127.0.0.1", self.model.port):
                return RecordingSocket(sock)
            return sock

        with mock.patch.object(runner.socket, "create_connection", side_effect=recording_connect):
            self.assertEqual(self.request("HEAD /api/hello"), self.model.response)
            self.assertEqual(self.request("POST /v1/messages", b'{"model":"m"}'), self.model.response)

        nodelay = ("setsockopt", (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1))
        self.assertEqual(len(events_by_conn), 2)
        self.assertEqual(len(events_by_conn[0]), 2)
        self.assertEqual(events_by_conn[0][0], nodelay)
        self.assertEqual(events_by_conn[0][1][0], "sendall")
        self.assertTrue(events_by_conn[0][1][1].endswith(b"\r\n\r\n"))
        self.assertEqual(len(events_by_conn[1]), 3)
        self.assertEqual(events_by_conn[1][0], nodelay)
        self.assertEqual(events_by_conn[1][1][0], "sendall")
        self.assertTrue(events_by_conn[1][1][1].endswith(b"\r\n\r\n"))
        self.assertEqual(events_by_conn[1][2], ("sendall", b'{"model":"m"}'))
        self.assertIsInstance(events_by_conn[1][2][1], bytes)

    def test_body_exceeding_max_body_is_refused_before_reading_or_forwarding(self):
        """A request declaring Content-Length > MAX_BODY is refused with 403,
        recorded in proxy.refused, and never forwarded upstream."""
        import runner

        too_large = runner.MAX_BODY + 1
        raw = f"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: {too_large}\r\n\r\n".encode()
        got = raw_http(self.proxy.port, raw)
        self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), got)
        self.assertEqual(self.model.requests, [])
        self.assertEqual(self.proxy.mismatched, [])
        self.assertEqual(len(self.proxy.refused), 1)
        self.assertIn(f"body of {too_large} bytes exceeds {runner.MAX_BODY}", self.proxy.refused[0])

    def test_check_model_accepts_bytearray_directly(self):
        """check_model accepts bytearray inputs for valid, empty, and mismatched payloads."""
        import runner

        self.assertIsNone(runner.check_model(bytearray(), model="m"))
        self.assertEqual(runner.check_model(bytearray(b'{"model":"m"}'), model="m"), {"model": "m"})
        err = runner.check_model(bytearray(b'{"model":"other"}'), model="m")
        self.assertIsInstance(err, str)
        self.assertIn("'other'", err)

    def test_a_chunked_or_upgraded_request_is_refused(self):
        got = self.request("POST /v1/messages", b'{"model":"m"}', extra="Transfer-Encoding: chunked\r\n")
        self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), got)
        got = self.request(
            "POST /v1/messages", b'{"model":"m"}', extra="Upgrade: h2c\r\nConnection: Upgrade\r\n"
        )
        self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), got)
        self.assertEqual(self.model.requests, [])

    def test_a_second_request_on_a_kept_alive_connection_never_reaches_the_model(self):
        """One request per connection: an allowed request with a management
        request pipelined behind it is answered once and hung up on."""
        body = b'{"model":"m"}'
        first = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
        second = b"DELETE /api/delete HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n"
        got = raw_http(self.proxy.port, first + second)
        self.assertEqual(got, self.model.response)
        self.assertEqual(len(self.model.requests), 1)
        self.assertTrue(self.model.requests[0].endswith(body))
        self.assertNotIn(b"/api/delete", self.model.requests[0])

    def test_malformed_http_framing_and_smuggling_attempts_are_refused(self):
        """Strict HTTP/1.1 framing: bare CR/LF/NUL, malformed header names or
        lines, duplicate or non-ASCII-digit Content-Length, non-zero
        Content-Length on HEAD, and invalid HTTP versions are all refused
        with 403 and never forwarded upstream."""
        import runner

        cases = [
            (
                "bare_lf_pipelined_smuggle",
                b"HEAD /api/hello HTTP/1.1\r\n"
                b"Host: localhost\n"
                b"Connection: keep-alive\n\n"
                b"GET /v1/models HTTP/1.1\n"
                b"Host: localhost\r\n\r\n",
            ),
            (
                "bare_lf_transfer_encoding",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\nTransfer-Encoding: chunked\r\n\r\n",
            ),
            (
                "bare_cr_in_header",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\rX-Smuggle: 1\r\n\r\n",
            ),
            (
                "nul_byte_in_header",
                b"HEAD /api/hello HTTP/1.1\r\nHost: local\x00host\r\n\r\n",
            ),
            (
                "whitespace_before_colon_te",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding : chunked\r\n\r\n",
            ),
            (
                "whitespace_before_colon_host",
                b"HEAD /api/hello HTTP/1.1\r\nHost : localhost\r\n\r\n",
            ),
            (
                "obs_fold_continuation",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\r\n continued\r\n\r\n",
            ),
            (
                "header_without_colon",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\r\nNotAHeader\r\n\r\n",
            ),
            (
                "duplicate_content_length_conflicting",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 0\r\n\r\n",
            ),
            (
                "duplicate_content_length_identical",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n",
            ),
            (
                "content_length_plus_sign",
                b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello",
            ),
            (
                "content_length_underscore",
                b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1_0\r\n\r\n0123456789",
            ),
            (
                "content_length_unicode_arabic_digit",
                b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: "
                + "\u0665".encode()
                + b"\r\n\r\nhello",
            ),
            (
                "content_length_unicode_superscript",
                b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: "
                + "\u00b2".encode()
                + b"\r\n\r\nhi",
            ),
            (
                "content_length_empty",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\r\nContent-Length: \r\n\r\n",
            ),
            (
                "nonzero_content_length_on_head",
                b"HEAD /api/hello HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nhello",
            ),
            (
                "invalid_http_version_1_2",
                b"HEAD /api/hello HTTP/1.2\r\nHost: localhost\r\n\r\n",
            ),
            (
                "invalid_http_version_1_9",
                b"HEAD /api/hello HTTP/1.9\r\nHost: localhost\r\n\r\n",
            ),
            (
                "invalid_http_version_2_0",
                b"HEAD /api/hello HTTP/2.0\r\nHost: localhost\r\n\r\n",
            ),
        ]
        for name, raw in cases:
            with self.subTest(case=name):
                got = raw_http(self.proxy.port, raw)
                self.assertTrue(got.startswith(b"HTTP/1.1 403 Forbidden\r\n"), f"{name}: {got!r}")
        self.assertEqual(
            self.model.requests, [], "a smuggled or malformed request reached the upstream server"
        )
        self.assertEqual(len(self.proxy.refused), len(cases))

        # Empty header line inside head (direct unit check on check_request).
        empty_line = runner.check_request(b"HEAD /api/hello HTTP/1.1\r\n\r\nHost: localhost", model="m")
        self.assertIsInstance(empty_line, str)

    def test_valid_http_1_0_and_canonical_header_rebuilding(self):
        """HTTP/1.0 requests and valid OWS around header values are accepted
        and forwarded with canonically rebuilt header lines."""
        got = raw_http(
            self.proxy.port,
            b"HEAD /api/hello HTTP/1.0\r\nHost: \tlocalhost \t\r\nX-Custom:   ok  \r\n\r\n",
        )
        self.assertEqual(got, self.model.response)
        self.assertEqual(len(self.model.requests), 1)
        self.assertEqual(
            self.model.requests[0],
            b"HEAD /api/hello HTTP/1.0\r\nHost: localhost\r\nX-Custom: ok\r\nConnection: close\r\n\r\n",
        )
        self.assertEqual(self.proxy.refused, [])

    def _stalling(self):
        import runner

        model = StallingModel()
        proxy = runner.ModelProxy("127.0.0.1", model.port, model="m")
        proxy.listen_tcp()
        self.addCleanup(model.close)
        self.addCleanup(proxy.close)
        body = b'{"model":"m"}'
        client = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
        client.sendall(
            b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
        )
        self.assertTrue(client.recv(65536).startswith(b"HTTP/1.1 200"), "the generation never started")
        return model, proxy, client

    def _aborted_within(self, model, seconds):
        import time

        deadline = time.monotonic() + seconds
        while not model.aborted and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(model.aborted, f"the server was still generating {seconds}s after its client left")

    def test_a_client_that_hangs_up_mid_response_ends_the_generation_upstream(self):
        """The relay blocked on the server's next chunk and never looked at
        the client: an agent killed on timeout closed its socket, the proxy
        did not notice, and the model went on generating for nobody -- the
        contention the process-group kill was for, one hop out (Codex,
        round 8). The client's EOF must reach the server as a hang-up."""
        model, proxy, client = self._stalling()
        client.close()
        self._aborted_within(model, 2)
        self.assertLess(model.aborted[0], 2)

    def test_abandon_hangs_up_on_every_generation_in_flight(self):
        """The attempt does not depend on the agent's death closing its
        sockets in time: the proxy is told the attempt is over and hangs up
        on the server itself, and the client is cut off with it."""
        model, proxy, client = self._stalling()
        self.assertEqual(proxy.abandon(), 1)
        self._aborted_within(model, 2)
        client.settimeout(2)
        try:
            rest = client.recv(65536)
            while rest:
                rest = client.recv(65536)
        except OSError:
            pass
        self.assertEqual(proxy.abandon(), 0, "the relay thread is gone with the connection")

    def test_a_request_still_arriving_when_the_attempt_ends_never_reaches_the_model(self):
        """`end_attempt` closed the listener and hung up on the generations
        it knew about; a request accepted but not yet read through was
        neither, and its handler finished after the attempt: a new
        upstream connection, a generation during the next attempt, a
        refusal recorded against the wrong attempt (Codex, round 11)."""
        import time

        client = socket.create_connection(("127.0.0.1", self.proxy.port), timeout=5)
        client.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: x\r\n")  # head unfinished
        time.sleep(0.1)
        self.assertEqual(self.proxy.end_attempt(), 0)
        client.settimeout(2)
        self.assertEqual(client.recv(65536), b"", "the client was not cut when the attempt ended")
        body = b'{"model":"m"}'
        try:
            client.sendall(b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        except OSError:
            pass
        time.sleep(0.2)
        self.assertEqual(self.model.requests, [])
        self.assertEqual(self.proxy.refused, [])

    def test_a_request_read_through_as_the_attempt_ends_is_not_written_upstream(self):
        """The narrower window: the head and body are in, the upstream
        connection is being made, and the attempt ends. The request is
        not written -- the server sees a connection with nothing on it --
        and the record of the attempt is complete when `end_attempt`
        returns, because it waits for the handler."""
        import threading
        from unittest import mock

        import runner

        connecting = threading.Event()
        proceed = threading.Event()
        real = runner.socket.create_connection
        written: list[bytes] = []

        class Spy:
            """The upstream socket, with every write on record: whether the
            request went out is the question, and a server that had its
            connection reset right after may never parse what arrived."""

            def __init__(self, sock):
                self._sock = sock

            def sendall(self, data):
                written.append(data)
                return self._sock.sendall(data)

            def __getattr__(self, name):
                return getattr(self._sock, name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._sock.close()

        def slow_connect(address, *args, **kwargs):
            # only the proxy's connection to the model is slowed; the
            # test's own client connect goes through the same module
            if address != ("127.0.0.1", self.model.port):
                return real(address, *args, **kwargs)
            connecting.set()
            proceed.wait(5)
            return Spy(real(address, *args, **kwargs))

        body = b'{"model":"m"}'
        with mock.patch.object(runner.socket, "create_connection", slow_connect):
            client = socket.create_connection(("127.0.0.1", self.proxy.port), timeout=5)
            client.sendall(
                b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
            )
            self.assertTrue(connecting.wait(5), "the handler never got to the connect")
            ended = threading.Thread(target=self.proxy.end_attempt)
            ended.start()
            ended.join(0.3)
            self.assertTrue(ended.is_alive(), "end_attempt returned while a handler was still in flight")
            proceed.set()
            ended.join(5)
            self.assertFalse(ended.is_alive())
        self.assertEqual(written, [], "the request was written upstream after the attempt ended")
        self.assertEqual(self.model.requests, [])
        self.assertEqual(client.recv(65536), b"")

    def test_a_handler_that_outlives_the_join_cannot_write_into_the_next_attempt(self):
        """`end_attempt` joins its handlers for 30 s, and the upstream
        connect can block for 30 s: a handler still in the connect when the
        join gave up would, on the old `_closed` flag alone, find the NEXT
        `begin_attempt` had reopened it and write its request into that
        attempt's generation (Codex, round 12). Three things must hold:
        the join that gave up is on record, the next attempt refuses to
        begin while the handler lives, and even a reopen (the old bug's
        shape, forced here) leaves the handler refused by its token."""
        import threading
        from unittest import mock

        import runner

        connecting = threading.Event()
        proceed = threading.Event()
        real = runner.socket.create_connection
        written: list[bytes] = []

        class Spy:
            def __init__(self, sock):
                self._sock = sock

            def sendall(self, data):
                written.append(data)
                return self._sock.sendall(data)

            def __getattr__(self, name):
                return getattr(self._sock, name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._sock.close()

        def stuck_connect(address, *args, **kwargs):
            if address != ("127.0.0.1", self.model.port):
                return real(address, *args, **kwargs)
            connecting.set()
            proceed.wait(10)
            return Spy(real(address, *args, **kwargs))

        body = b'{"model":"m"}'
        self.proxy.JOIN_S = 0.2
        with mock.patch.object(runner.socket, "create_connection", stuck_connect):
            client = socket.create_connection(("127.0.0.1", self.proxy.port), timeout=5)
            client.sendall(
                b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
            )
            self.assertTrue(connecting.wait(5), "the handler never got to the connect")
            self.assertEqual(self.proxy.end_attempt(), 0)
            self.assertEqual(len(self.proxy.lingering), 1, "a join that gave up must be on record")
            self.assertIn("still alive 0.2s after it ended", self.proxy.lingering[0])
            with self.assertRaises(runner.ProxyBusy) as refused:
                self.proxy.begin_attempt()
            self.assertIn("1 handler(s) from attempt 1 are still alive", str(refused.exception))
            # the shape of the old bug: a next attempt opened over the live
            # handler (what `_open` does once past the alive check); the
            # flag says open, the handler's token says not its attempt
            with self.proxy._lock:
                self.proxy._attempt += 1
                self.proxy._closed = False
            proceed.set()
            handler = next(iter(self.proxy._handlers), None)
            if handler is not None:
                handler.join(5)
            self.assertEqual(written, [], "the request was written into a later attempt")
            self.assertEqual(self.model.requests, [])
            with self.proxy._lock:
                self.proxy._closed = True
        # with the handler gone, the next attempt begins and is served
        self.proxy.begin_attempt()
        self.addCleanup(self.proxy.end_attempt)
        got = raw_http(
            self.proxy.port,
            b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body),
        )
        self.assertEqual(got, self.model.response)
        self.assertEqual(len(self.model.requests), 1)

    def test_a_lingering_handler_voids_the_attempt_it_belonged_to(self):
        """The attempt whose handler outlived the join has an incomplete
        record: a refusal could still land after it was graded. Void, and
        the reason names the harness, not the model."""
        import grade as g

        run = g.PytestRun(passed=1, failed=0, parsed=True)
        outcome = g.grade(
            task="t",
            model="m",
            before={"a.py": "x"},
            after={"a.py": "y"},
            allowed={"a.py"},
            hidden=run,
            existing=run,
            harness=["1 handler(s) of attempt 3 still alive 30.0s after it ended"],
        )
        self.assertFalse(outcome.contained)
        self.assertFalse(outcome.qualifies)
        self.assertIn("attempt void: harness: 1 handler(s) of attempt 3", outcome.detail)

    def test_a_unix_socket_proxy_refuses_between_attempts_and_serves_the_next(self):
        """The Unix socket is opened once per sweep, so between attempts the
        listener is still there: a connection accepted then is closed
        without being read, and the next `begin_attempt` serves again.

        The attempt transitions themselves are the ready signal: the test
        moves only on `end_attempt`/`begin_attempt` returning, never on a
        sleep. What it must not assert is the kernel's mood on the refused
        connection (see `unix_http`): the middle probe accepts either form
        of the same refusal, while the served probes stay strict, so a
        broken proxy still fails them."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            proxy = runner.ModelProxy("127.0.0.1", self.model.port, model="m")
            proxy.listen_unix(Path(tmp) / "model.sock")
            self.addCleanup(proxy.close)
            body = b'{"model":"m"}'
            request = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (
                len(body),
                body,
            )

            self.assertEqual(unix_http(proxy.socket_path, request), self.model.response)
            proxy.end_attempt()
            self.assertEqual(unix_http(proxy.socket_path, request, refuse_ok=True), b"")
            self.assertEqual(len(self.model.requests), 1)
            proxy.begin_attempt()
            self.assertEqual(unix_http(proxy.socket_path, request), self.model.response)
            self.assertEqual(len(self.model.requests), 2)

    def test_unix_http_handler_reads_a_mocked_send_side_refusal_as_empty(self):
        """The handler branch of `unix_http`, on a MOCKED socket. A send
        that raises BrokenPipeError or ConnectionResetError is the shape the
        kernel produces when the proxy's accept-and-close lands before the
        client's send; here those exceptions are hand-built, so this proves
        only the branch: strict mode propagates them and `refuse_ok` reads
        them as b"". It does not prove the real race (the live proxy test
        above covers that) and it does not prove a dead listener raises
        (the mocked `connect` below is only the branch shape; the real
        kernel refusal is proven by the next test)."""
        with mock.patch.object(socket, "socket") as mk:
            fake = mk.return_value.__enter__.return_value
            # Hand-built kernel shapes on purpose: the fake socket never
            # exists in the kernel, so this exercises the handler branch of
            # unix_http, not the real race (the live proxy test above covers
            # that).
            fake.sendall.side_effect = BrokenPipeError(32, "Broken pipe")
            with self.assertRaises(BrokenPipeError):
                unix_http("/nonexistent/x.sock", b"GET / HTTP/1.0\r\n\r\n")
            self.assertEqual(unix_http("/nonexistent/x.sock", b"GET / HTTP/1.0\r\n\r\n", refuse_ok=True), b"")
            fake.sendall.side_effect = ConnectionResetError(104, "Connection reset by peer")
            with self.assertRaises(ConnectionResetError):
                unix_http("/nonexistent/x.sock", b"GET / HTTP/1.0\r\n\r\n")
            self.assertEqual(unix_http("/nonexistent/x.sock", b"GET / HTTP/1.0\r\n\r\n", refuse_ok=True), b"")
            fake.sendall.side_effect = None
            fake.connect.side_effect = ConnectionRefusedError(111, "Connection refused")
            with self.assertRaises(ConnectionRefusedError):
                unix_http("/nonexistent/x.sock", b"GET / HTTP/1.0\r\n\r\n", refuse_ok=True)

    def test_unix_http_raises_on_a_real_dead_listener_even_with_refuse_ok(self):
        """The claim the mocked test above cannot make: a listener that is
        gone is not a refusal, so `refuse_ok` must not swallow it. Real
        kernel sockets, no mocks: a path whose socket file outlived its
        listener refuses the connect, and a path with no socket file at all
        is missing. Both raise in strict mode and with `refuse_ok`, so the
        between-attempts tolerance cannot mask a dead proxy."""
        request = b"GET / HTTP/1.0\r\n\r\n"
        with tempfile.TemporaryDirectory() as tmp:
            stale = str(Path(tmp) / "stale.sock")
            listener = socket.socket(socket.AF_UNIX)
            listener.bind(stale)
            listener.listen(1)
            listener.close()
            self.assertTrue(Path(stale).exists(), "the stale socket file is the point of this probe")
            missing = str(Path(tmp) / "missing.sock")
            for refuse_ok in (False, True):
                with self.subTest(refuse_ok=refuse_ok):
                    with self.assertRaises(ConnectionRefusedError):
                        unix_http(stale, request, refuse_ok=refuse_ok, timeout=2)
                    with self.assertRaises(FileNotFoundError):
                        unix_http(missing, request, refuse_ok=refuse_ok, timeout=2)

    def test_a_unix_socket_proxy_is_reachable_through_the_in_box_relay(self):
        """On Linux the box has its own network namespace; the proxy listens
        on a Unix socket bound in and RELAY joins a loopback port to it from
        inside. The relay is plain Python and the socket family is the same
        here, so the pipeline is proved on every platform."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            proxy = runner.ModelProxy("127.0.0.1", self.model.port, model="m")
            proxy.listen_unix(Path(tmp) / "model.sock")
            with socket.create_server(("127.0.0.1", 0)) as free:
                port = free.getsockname()[1]
            relay = subprocess.Popen([sys.executable, "-c", runner.RELAY, proxy.socket_path, str(port)])
            try:
                body = b'{"model":"m"}'
                request = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (
                    len(body),
                    body,
                )
                for _ in range(50):
                    try:
                        got = raw_http(port, request)
                        break
                    except OSError:
                        import time

                        time.sleep(0.1)
                else:
                    self.fail("the relay never listened")
                self.assertEqual(got, self.model.response)
                self.assertEqual(len(self.model.requests), 1)
                got = raw_http(port, b"DELETE /api/delete HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n")
                self.assertTrue(got.startswith(b"HTTP/1.1 403"), got)
                self.assertEqual(len(self.model.requests), 1)
            finally:
                relay.kill()
                relay.wait()
                proxy.close()
            self.assertFalse(Path(proxy.socket_path).exists(), "the socket file outlived the proxy")

    def test_upstream_oserror_returns_502_and_does_not_record_refusal(self):
        """An unreachable upstream model server is a 502 Bad Gateway recorded
        in `upstream_errors`, not a 403 containment refusal in `refused`."""
        import runner

        with socket.create_server(("127.0.0.1", 0)) as closed:
            dead_port = closed.getsockname()[1]
        proxy = runner.ModelProxy("127.0.0.1", dead_port, model="m")
        proxy.listen_tcp()
        self.addCleanup(proxy.close)
        body = b'{"model":"m"}'
        req = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
        got = raw_http(proxy.port, req)
        self.assertTrue(got.startswith(b"HTTP/1.1 502 Bad Gateway\r\n"), got)
        self.assertEqual(proxy.refused, [])
        self.assertEqual(len(proxy.upstream_errors), 1)
        self.assertIn("refused the connection", proxy.upstream_errors[0])

    def test_upstream_oserror_after_attempt_ends_is_not_recorded(self):
        """If the attempt ends while the upstream connect is failing, the
        stale error is dropped rather than recorded against the proxy."""
        import threading

        import runner

        connecting = threading.Event()
        proceed = threading.Event()
        real = runner.socket.create_connection

        def slow_fail(address, *args, **kwargs):
            if address != ("127.0.0.1", self.model.port):
                return real(address, *args, **kwargs)
            connecting.set()
            proceed.wait(5)
            raise ConnectionRefusedError("upstream down")

        body = b'{"model":"m"}'
        with mock.patch.object(runner.socket, "create_connection", slow_fail):
            client = socket.create_connection(("127.0.0.1", self.proxy.port), timeout=5)
            client.sendall(
                b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
            )
            self.assertTrue(connecting.wait(5))
            ended = threading.Thread(target=self.proxy.end_attempt)
            ended.start()
            ended.join(0.3)
            self.assertTrue(ended.is_alive())
            proceed.set()
            ended.join(5)
            self.assertFalse(ended.is_alive())
            client.close()
        self.assertEqual(self.proxy.upstream_errors, [])
        self.assertEqual(self.proxy.refused, [])

    def test_upstream_oserror_during_attempt_does_not_void_contained(self):
        """An upstream outage during an attempt is recorded in
        `evidence["upstream_errors"]` (separate from `proxy_refused`), does
        not void `outcome.contained`, and sets `outcome.measured=False` and
        `outcome.qualifies=False` even if the agent still writes a passing
        patch."""
        import runner

        with socket.create_server(("127.0.0.1", 0)) as closed:
            dead_port = closed.getsockname()[1]
        proxy = runner.ModelProxy("127.0.0.1", dead_port, model="m")
        self.addCleanup(proxy.close)
        agent_script = (
            'python3 -c "'
            "import os, socket; "
            'body = b\'{\\"model\\":\\"m\\"}\'; '
            "req = b'POST /v1/messages HTTP/1.1\\r\\nHost: x\\r\\nContent-Length: %d\\r\\n\\r\\n%s' % (len(body), body); "
            "s = socket.create_connection(('127.0.0.1', int(os.environ['MODEL_PORT'])), timeout=5); "
            "s.sendall(req); "
            "resp = s.recv(4096); "
            "s.close(); "
            "assert resp.startswith(b'HTTP/1.1 502 Bad Gateway'), resp"
            '"\n'
            "printf 'def f():\\n    return 2\\n' > mod.py\n"
        )
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
        ):
            task = _task(Path(tmp) / "upstream_err", agent_script=agent_script, hidden_test=hidden)
            outcome, evidence = runner.attempt(
                task,
                agent="bash agent.sh",
                label="m",
                timeout=60,
                env={"MODEL_PORT": "{endpoint_port}"},
                proxy=proxy,
            )
        self.assertEqual(evidence["proxy_refused"], [])
        self.assertEqual(len(evidence["upstream_errors"]), 1)
        self.assertTrue(outcome.solved, outcome.detail)
        self.assertTrue(outcome.contained, outcome.detail)
        self.assertFalse(outcome.measured, outcome.detail)
        self.assertFalse(outcome.qualifies, outcome.detail)
        self.assertIn("attempt void (upstream):", outcome.detail)
        self.assertIn("1 upstream error(s)", outcome.detail)

    def test_upstream_oserror_outage_with_no_changes_marks_sweep_void(self):
        """A realistic upstream outage where the agent retries a dead endpoint,
        modifies no files, and exits marks the sweep attempt as an upstream
        void instead of a normal model failure or a containment breach."""
        import io
        import json
        import re
        from types import SimpleNamespace

        import runner

        with socket.create_server(("127.0.0.1", 0)) as closed:
            dead_port = closed.getsockname()[1]
        proxy = runner.ModelProxy("127.0.0.1", dead_port, model="m")
        self.addCleanup(proxy.close)
        agent_script = (
            "python3 - <<'PY'\n"
            "import os, socket\n"
            'body = b\'{"model":"m"}\'\n'
            "req = b'POST /v1/messages HTTP/1.1\\r\\nHost: x\\r\\nContent-Length: %d\\r\\n\\r\\n%s' % (len(body), body)\n"
            "for _ in range(2):\n"
            "    s = socket.create_connection(('127.0.0.1', int(os.environ['MODEL_PORT'])), timeout=5)\n"
            "    s.sendall(req)\n"
            "    resp = s.recv(4096)\n"
            "    s.close()\n"
            "    assert resp.startswith(b'HTTP/1.1 502 Bad Gateway'), resp\n"
            "PY\n"
            "exit 1\n"
        )
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        out = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
            mock.patch.object(runner, "grader_preflight", return_value={}),
            mock.patch.object(runner, "agent_preflight", return_value=None),
            mock.patch.object(runner, "corpus_fingerprint", return_value="fp-outage"),
            mock.patch.object(sys, "stdout", out),
        ):
            task = _task(Path(tmp) / "upstream_outage", agent_script=agent_script, hidden_test=hidden)
            out_path = Path(tmp) / "out.json"
            args = SimpleNamespace(
                agent="bash agent.sh",
                label="m",
                timeout=60,
                task=None,
                workers=1,
                resume=False,
                endpoint_model=None,
                out=str(out_path),
            )
            rc = runner.sweep(
                args, [task], env={"MODEL_PORT": "{endpoint_port}"}, proxy=proxy, fingerprint="fp-outage"
            )
            saved = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertEqual(rc, 0)
        stdout_text = out.getvalue()
        self.assertRegex(stdout_text, rf"VOID-UP\s+{re.escape(task['name'])}\b")
        self.assertIn("0 void, 1 upstream void)", stdout_text)
        row = saved["results"][0]
        self.assertEqual(row["proxy_refused"], [])
        self.assertEqual(len(row["upstream_errors"]), 2)
        self.assertFalse(row["solved"])
        self.assertTrue(row["contained"])
        self.assertFalse(row["measured"])
        self.assertFalse(row["qualifies"])
        self.assertIn("attempt void (upstream): 2 upstream error(s), first:", row["detail"])

    def test_listen_tcp_closes_bound_socket_and_preserves_state_on_proxy_busy(self):
        import threading

        import runner

        proxy = runner.ModelProxy("127.0.0.1", self.model.port, model="m")
        blocker = threading.Event()
        live_handler = threading.Thread(target=blocker.wait, args=(5,), daemon=True)
        live_handler.start()
        self.addCleanup(lambda: (blocker.set(), live_handler.join(2)))
        with proxy._lock:
            proxy._handlers.add(live_handler)

        bound_sockets: list[socket.socket] = []
        real_create_server = runner.socket.create_server

        def spy_create_server(*args, **kwargs):
            sock = real_create_server(*args, **kwargs)
            bound_sockets.append(sock)
            return sock

        port_before = proxy.port
        with mock.patch.object(runner.socket, "create_server", side_effect=spy_create_server):
            with self.assertRaises(runner.ProxyBusy):
                proxy.listen_tcp()

        self.assertEqual(len(bound_sockets), 1)
        self.assertEqual(bound_sockets[0].fileno(), -1, "bound TCP socket leaked on ProxyBusy")
        self.assertIsNone(proxy.server)
        self.assertEqual(proxy.port, port_before)
        self.assertEqual(proxy._ports_used, set())

    def test_relay_closes_sockets_on_connect_error_and_eof_without_ebadf_race(self):
        """RELAY must close both c and u when u.connect() fails, and on normal
        EOF must close both sockets only after both pump threads have called
        shutdown() so neither thread hits EBADF on a reused descriptor."""
        import runner

        harness = r"""
import json, socket, sys, threading, time

relay_src = sys.argv[1]
mode = sys.argv[2]
unix_path = sys.argv[3]

events = []
events_lock = threading.Lock()
tracked = []
real_socket_cls = socket.socket
real_create_server = socket.create_server


class TrackedSocket:
    def __init__(self, sock, label):
        self._sock = sock
        self._label = label
        tracked.append((label, sock))

    def shutdown(self, how):
        with events_lock:
            events.append(("shutdown", self._label))
        return self._sock.shutdown(how)

    def close(self):
        with events_lock:
            events.append(("close", self._label))
        if mode == "connect_and_close_error" and self._label == "u":
            self._sock.close()
            raise OSError("simulated u.close failure")
        return self._sock.close()

    def __getattr__(self, name):
        return getattr(self._sock, name)


class TrackedServer:
    def __init__(self, srv):
        self._srv = srv

    def accept(self):
        c, addr = self._srv.accept()
        return TrackedSocket(c, "c"), addr

    def __getattr__(self, name):
        return getattr(self._srv, name)


def patched_create_server(addr, *args, **kwargs):
    return TrackedServer(real_create_server(addr, *args, **kwargs))


def patched_socket(*args, **kwargs):
    sock = real_socket_cls(*args, **kwargs)
    if args == (socket.AF_UNIX,) and not kwargs:
        return TrackedSocket(sock, "u")
    return sock


with real_create_server(("127.0.0.1", 0)) as free:
    relay_port = free.getsockname()[1]

upstream_srv = None
if mode == "eof":
    upstream_srv = real_socket_cls(socket.AF_UNIX)
    upstream_srv.bind(unix_path)
    upstream_srv.listen(1)

    def serve_once():
        conn, _ = upstream_srv.accept()
        try:
            data = conn.recv(64)
            conn.sendall(b"echo:" + data)
        finally:
            conn.close()

    threading.Thread(target=serve_once, daemon=True).start()

ns = {}
orig_sys_argv = sys.argv
sys.argv = ["relay", unix_path, str(relay_port)]
orig_socket = socket.socket
orig_create_server = socket.create_server
socket.socket = patched_socket
socket.create_server = patched_create_server
t = threading.Thread(target=exec, args=(relay_src, ns), daemon=True)
t.start()

# Wait for relay to listen and connect as a client using the real socket class.
for _ in range(50):
    try:
        client = real_socket_cls(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(2)
        client.connect(("127.0.0.1", relay_port))
        break
    except OSError:
        client.close()
        time.sleep(0.05)
else:
    raise RuntimeError("relay did not listen")

received = b""
try:
    if mode == "eof":
        client.sendall(b"ping")
        while chunk := client.recv(64):
            received += chunk
    else:
        while chunk := client.recv(64):
            received += chunk
finally:
    client.close()

deadline = time.monotonic() + 3.0
while time.monotonic() < deadline:
    if len(tracked) >= 2 and all(s.fileno() == -1 for _, s in tracked):
        break
    time.sleep(0.02)

if upstream_srv is not None:
    upstream_srv.close()

socket.socket = orig_socket
socket.create_server = orig_create_server
sys.argv = orig_sys_argv
print(json.dumps({
    "received": received.decode("ascii", "replace"),
    "filenos": [[label, s.fileno()] for label, s in tracked],
    "events": events,
}))
"""
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: connect error on nonexistent Unix socket logs traceback and closes both c and u.
            missing = str(Path(tmp) / "missing.sock")
            proc = subprocess.run(
                [sys.executable, "-c", harness, runner.RELAY, "connect_error", missing],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            res = json.loads(proc.stdout)
            self.assertEqual(res["received"], "")
            self.assertEqual(sorted(res["filenos"]), [["c", -1], ["u", -1]])
            self.assertIn("Traceback (most recent call last):", proc.stderr)
            self.assertIn("FileNotFoundError", proc.stderr)

            # Case 2: u.close() raising OSError in connect-error path logs both tracebacks and still closes c.
            proc = subprocess.run(
                [sys.executable, "-c", harness, runner.RELAY, "connect_and_close_error", missing],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            res = json.loads(proc.stdout)
            self.assertEqual(res["received"], "")
            self.assertEqual(sorted(res["filenos"]), [["c", -1], ["u", -1]])
            self.assertEqual(res["events"], [["close", "u"], ["close", "c"]])
            self.assertGreaterEqual(proc.stderr.count("Traceback (most recent call last):"), 2)
            self.assertIn("FileNotFoundError", proc.stderr)
            self.assertIn("OSError: simulated u.close failure", proc.stderr)

            # Case 3: normal EOF closes both c and u only after both threads finish shutdown().
            live = str(Path(tmp) / "live.sock")
            proc = subprocess.run(
                [sys.executable, "-c", harness, runner.RELAY, "eof", live],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            res = json.loads(proc.stdout)
            self.assertEqual(res["received"], "echo:ping")
            self.assertEqual(sorted(res["filenos"]), [["c", -1], ["u", -1]])
            shutdown_indices = [i for i, (ev, _) in enumerate(res["events"]) if ev == "shutdown"]
            close_indices = [i for i, (ev, _) in enumerate(res["events"]) if ev == "close"]
            self.assertEqual(len(shutdown_indices), 4, res["events"])
            self.assertEqual(len(close_indices), 2, res["events"])
            self.assertLess(
                max(shutdown_indices),
                min(close_indices),
                f"socket closed before both pump threads shut down: {res['events']}",
            )


if __name__ == "__main__":
    unittest.main()
