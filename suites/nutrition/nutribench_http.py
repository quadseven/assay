"""Shared persistent httpx.Client pool for the NutriBench suite.

Delegates to ``tools/http_client.py`` so all evaluation suites share a single
thread-safe lazily initialized ``httpx.Client`` with process-exit cleanup.
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx as httpx  # re-exported for callers/tests patching httpx.Client

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from http_client import (  # noqa: E402 -- must follow the sys.path insert above
    close_http_client as close_http_client,
)
from http_client import (  # noqa: E402 -- must follow the sys.path insert above
    get_http_client as get_http_client,
)
