"""Pure classifier for degraded Grug - Elder check-run titles.

Shared by historical graders (`suites/lane_review/lr_score.py` and
`suites/pr_review/prr_history.py`) and `suites/pr_review/prr_runner.py`
`--rescore` so degraded check runs are excluded consistently across suites.
Zero IO and standard library only.
"""

from __future__ import annotations

import re

_LIVING_HUNT_PREFIX_RE = re.compile(
    r"^living\s+hunt\s+[0-9a-f]+\.\.[0-9a-f]+\s*-\s*",
    re.IGNORECASE,
)

_DEGRADED_TITLE_PATTERNS = (
    re.compile(r"^warn\s+grug\s+eyes\s+clouded\b", re.IGNORECASE),
    re.compile(r"^warn\s+elder\s+review\s+coverage\s+partial\b", re.IGNORECASE),
    re.compile(r"^degraded\s+review\b", re.IGNORECASE),
)


def is_degraded_title(title: str | None) -> bool:
    """Return True when an Elder check-run title indicates a degraded review."""
    text = (title or "").strip()
    if not text:
        return False
    body = _LIVING_HUNT_PREFIX_RE.sub("", text, count=1).strip()
    return any(pattern.search(body) is not None for pattern in _DEGRADED_TITLE_PATTERNS)
