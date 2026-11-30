"""Optional telemetry parses trace context headers in bounded time."""

import subprocess
import sys

import pytest

trace = pytest.importorskip("opentelemetry.trace")
tracecontext = pytest.importorskip("opentelemetry.trace.propagation.tracecontext")


def test_tracestate_optional_whitespace_and_normal_input():
    assert list(trace.TraceState.from_header(["a=b"]).items()) == [("a", "b")]
    assert list(trace.TraceState.from_header(["  a=b  ,  c=d  "]).items()) == [("a", "b"), ("c", "d")]


def test_tracestate_pathological_whitespace_is_bounded():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from opentelemetry.trace import TraceState; TraceState.from_header(['a=b' + ' ' * 100000 + 'x'])",
        ],
        check=True,
        timeout=5,
        capture_output=True,
    )


TRACEPARENT = "00-" + "1" * 32 + "-" + "2" * 16 + "-01"


def test_traceparent_normal_input_extracts():
    context = tracecontext.TraceContextTextMapPropagator().extract({"traceparent": TRACEPARENT})
    span = trace.get_current_span(context).get_span_context()
    assert (span.trace_id, span.span_id) == (int("1" * 32, 16), int("2" * 16, 16))


def test_traceparent_pathological_whitespace_is_bounded():
    # A valid prefix, a long whitespace run and an embedded newline made the
    # traceparent regex backtrack in quadratic time (GHSA-mf5v-w3w3-f6cg).
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator; "
            f"TraceContextTextMapPropagator().extract({{'traceparent': {TRACEPARENT!r} + '-' + ' ' * 100000 + '\\nx'}})",
        ],
        check=True,
        timeout=5,
        capture_output=True,
    )
