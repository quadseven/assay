"""A frozen slice of curated review comments for the review_quality suite.

Each row pairs a unified diff with one review comment, its intent, and a
synthetic judgment label: acted on (the suggestion landed) or declined.
Declined rows carry a context-specific decline reason; acted-on rows omit it.
The labels are a placeholder pending a maintainer labeling every row.
A maintainer's labels live in labeled_review_comments.labels.json beside
the frozen files: the plain regeneration reads that file when it is there
and the frozen files follow from it, so a regeneration cannot drop a
maintainer's judgment.
The catalog contains 50 unique synthetic cases distributed evenly across all
five change kinds (10 per kind, balanced between acted_on and declined), and
row order is shuffled deterministically from a seed so the frozen slice is
reproducible. Nothing here is taken from a real repository, so every row is
public by design. validate_corpus also refuses a row whose published text
matches the repository leak scanner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import leakscan  # noqa: E402

SEED = 20261120
SLICE_SIZE = 50

KINDS = ("refactor", "bug_fix", "feature", "config", "dependency_bump")
JUDGMENTS = ("acted_on", "declined")

# Where the acted_on / declined labels come from.
LABEL_SOURCE = "curated-synthetic-pending-maintainer-labeling"

_HERE = Path(__file__).resolve().parent
DATA_FILE = _HERE / "labeled_review_comments.json"
METADATA_FILE = _HERE / "labeled_review_comments.metadata.json"
LABELS_FILE = _HERE / "labeled_review_comments.labels.json"

_REQUIRED_FIELDS = frozenset({"row_id", "change_kind", "judgment", "diff", "review_comment", "intent"})


@dataclass(frozen=True)
class CuratedCase:
    """One synthetic review-comment case with a label pending maintainer review."""

    change_kind: str
    diff: str
    review_comment: str
    intent: str
    judgment: str
    decline_reason: str | None = None


CURATED_CASES: tuple[CuratedCase, ...] = (
    # --- refactor (10 cases: 5 acted_on, 5 declined) ---
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/format.py b/pkg/format.py\n"
            "--- a/pkg/format.py\n"
            "+++ b/pkg/format.py\n"
            "@@ -1,6 +1,8 @@\n"
            " def render_summary(record):\n"
            '-    return "\\t".join(str(field) for field in record)\n'
            "+    return _join_fields(record)\n"
            " \n"
            " def render_detail(record):\n"
            '-    return "\\t".join(str(field) for field in record)\n'
            "+    return _join_fields(record)\n"
            "+\n"
            "+def _join_fields(record):\n"
            '+    return "\\t".join(str(field) for field in record)\n'
        ),
        review_comment="extract the duplicated tab-joining logic into a shared private helper so both renderers stay consistent",
        intent="reduce duplication across the formatting call sites",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/parser.py b/pkg/parser.py\n"
            "--- a/pkg/parser.py\n"
            "+++ b/pkg/parser.py\n"
            "@@ -10,9 +10,7 @@\n"
            " def parse_header(line):\n"
            "-    if line:\n"
            "-        if ':' in line:\n"
            "-            key, value = line.split(':', 1)\n"
            "-            return key.strip().lower(), value.strip()\n"
            "-    return None\n"
            "+    if not line or ':' not in line:\n"
            "+        return None\n"
            "+    key, value = line.split(':', 1)\n"
            "+    return key.strip().lower(), value.strip()\n"
        ),
        review_comment="flatten the nested conditionals with an early return so the error path is obvious at the top",
        intent="simplify control flow with guard clauses",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/archive.py b/pkg/archive.py\n"
            "--- a/pkg/archive.py\n"
            "+++ b/pkg/archive.py\n"
            "@@ -4,6 +4,5 @@\n"
            " def read_manifest(path):\n"
            "-    handle = open(path, encoding='utf-8')\n"
            "-    data = handle.read()\n"
            "-    handle.close()\n"
            "-    return data\n"
            "+    with open(path, encoding='utf-8') as handle:\n"
            "+        return handle.read()\n"
        ),
        review_comment="use a context manager so the file descriptor is closed even if read() raises an error",
        intent="prevent file handle leaks during refactor",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/state.py b/pkg/state.py\n"
            "--- a/pkg/state.py\n"
            "+++ b/pkg/state.py\n"
            "@@ -1,5 +1,5 @@\n"
            "-def _normalize_batch(data):\n"
            "-    return [normalize(item) for item in data]\n"
            "+def _normalize_batch(records):\n"
            "+    return [normalize(record) for record in records]\n"
        ),
        review_comment="rename the private helper parameter from `data` to `records` to match the domain terminology used across this module",
        intent="align internal naming with domain terms",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/metrics.py b/pkg/metrics.py\n"
            "--- a/pkg/metrics.py\n"
            "+++ b/pkg/metrics.py\n"
            "@@ -1,7 +1,7 @@\n"
            "+DEFAULT_WINDOW_SECONDS = 300\n"
            "+\n"
            " def rollup(samples, window=None):\n"
            "-    span = window if window is not None else 300\n"
            "+    span = window if window is not None else DEFAULT_WINDOW_SECONDS\n"
            "     return bucketize(samples, span)\n"
        ),
        review_comment="hoist the magic number 300 into a named module constant so callers and tests can reference the same default window",
        intent="replace magic constant with a named symbol",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/report.py b/pkg/report.py\n"
            "--- a/pkg/report.py\n"
            "+++ b/pkg/report.py\n"
            "@@ -1,4 +1,4 @@\n"
            "-class Report:\n"
            "+class SummaryReport:\n"
            "     def build(self):\n"
            "         return self.rows\n"
        ),
        review_comment="rename the public `Report` class to `SummaryReport` and split `pkg/report.py` into three separate files",
        intent="enforce single-class-per-file separation",
        judgment="declined",
        decline_reason="renaming the exported `Report` class breaks downstream imports without a deprecation cycle, and splitting a 40-line module is out of scope",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/tokenizer.py b/pkg/tokenizer.py\n"
            "--- a/pkg/tokenizer.py\n"
            "+++ b/pkg/tokenizer.py\n"
            "@@ -12,6 +12,6 @@\n"
            " def count_tokens(lines):\n"
            "-    total = 0\n"
            "-    for line in lines:\n"
            "-        total += len(line.split())\n"
            "-    return total\n"
            "+    copied = [str(line) for line in list(lines)]\n"
            "+    return sum(len(item.split()) for item in copied)\n"
        ),
        review_comment="materialize `lines` into an intermediate list of strings first so it is easier to inspect in a debugger",
        intent="improve step-through debuggability",
        judgment="declined",
        decline_reason="materializing the entire stream into memory causes a hot-path allocation regression on large inputs; streaming iteration is intentional",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/client_helpers.py b/pkg/client_helpers.py\n"
            "--- a/pkg/client_helpers.py\n"
            "+++ b/pkg/client_helpers.py\n"
            "@@ -1,4 +1,4 @@\n"
            "-def build_url(base, path):\n"
            "-    return f\"{base.rstrip('/')}/{path.lstrip('/')}\"\n"
            "+def build_url(base_url, endpoint_path):\n"
            "+    return f\"{base_url.rstrip('/')}/{endpoint_path.lstrip('/')}\"\n"
        ),
        review_comment="rename the public keyword parameters `base` and `path` to `base_url` and `endpoint_path`",
        intent="make parameter names more verbose",
        judgment="declined",
        decline_reason="existing callers pass `base=` and `path=` as keyword arguments, so renaming public parameters breaks the API contract",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/math_utils.py b/pkg/math_utils.py\n"
            "--- a/pkg/math_utils.py\n"
            "+++ b/pkg/math_utils.py\n"
            "@@ -1,3 +1,3 @@\n"
            " def clamp(value, low, high):\n"
            "-    return max(low, min(high, value))\n"
            "+    return min(high, max(low, value))\n"
        ),
        review_comment="prefer `min(high, max(low, value))` over `max(low, min(high, value))` for personal readability",
        intent="adjust expression order to match reviewer preference",
        judgment="declined",
        decline_reason="both forms are mathematically identical for valid bounds; low-value style nitpick that adds diff churn without improving clarity",
    ),
    CuratedCase(
        change_kind="refactor",
        diff=(
            "diff --git a/pkg/codec.py b/pkg/codec.py\n"
            "--- a/pkg/codec.py\n"
            "+++ b/pkg/codec.py\n"
            "@@ -1,5 +1,9 @@\n"
            "-def encode_line(payload):\n"
            "-    return payload.strip() + '\\n'\n"
            "+class LineEncoder:\n"
            "+    def encode(self, payload):\n"
            "+        return payload.strip() + '\\n'\n"
        ),
        review_comment="wrap this two-line `encode_line` function in a `LineEncoder` class in case we add stateful encoders later",
        intent="prepare for speculative future extensibility",
        judgment="declined",
        decline_reason="wrapping a stateless two-line helper in a class adds boilerplate and breaks callers for a speculative requirement not in scope",
    ),
    # --- bug_fix (10 cases: 5 acted_on, 5 declined) ---
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/paging.py b/pkg/paging.py\n"
            "--- a/pkg/paging.py\n"
            "+++ b/pkg/paging.py\n"
            "@@ -1,3 +1,3 @@\n"
            " def page(items, page_number, page_size):\n"
            "     start = page_number * page_size\n"
            "-    return items[start : start + page_size + 1]\n"
            "+    return items[start : start + page_size]\n"
        ),
        review_comment="the slice upper bound is off by one; use `start + page_size` so each page returns at most `page_size` items",
        intent="fix off-by-one page length bug",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/billing.py b/pkg/billing.py\n"
            "--- a/pkg/billing.py\n"
            "+++ b/pkg/billing.py\n"
            "@@ -4,7 +4,8 @@\n"
            "     try:\n"
            "         gateway.charge(order.total, order.card)\n"
            "     except Exception:\n"
            "-        pass\n"
            '+        order.status = "failed"\n'
            "+        raise\n"
            '     order.status = "paid"\n'
        ),
        review_comment="do not swallow the charge exception; mark the order failed and re-raise so failed payments are never recorded as paid",
        intent="prevent silent payment failures",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/tags.py b/pkg/tags.py\n"
            "--- a/pkg/tags.py\n"
            "+++ b/pkg/tags.py\n"
            "@@ -1,4 +1,5 @@\n"
            "-def add_tag(tag, tags=[]):\n"
            "+def add_tag(tag, tags=None):\n"
            "+    tags = [] if tags is None else tags\n"
            "     tags.append(tag)\n"
            "     return tags\n"
        ),
        review_comment="replace the mutable list default with `None` so tags from earlier calls do not leak into subsequent calls",
        intent="eliminate shared mutable default argument bug",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/stats.py b/pkg/stats.py\n"
            "--- a/pkg/stats.py\n"
            "+++ b/pkg/stats.py\n"
            "@@ -1,3 +1,5 @@\n"
            " def mean(values):\n"
            "+    if not values:\n"
            "+        return 0.0\n"
            "     return sum(values) / len(values)\n"
        ),
        review_comment="guard against an empty sequence before dividing by `len(values)` to prevent a `ZeroDivisionError` on empty batches",
        intent="handle empty input without crashing",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/auth.py b/pkg/auth.py\n"
            "--- a/pkg/auth.py\n"
            "+++ b/pkg/auth.py\n"
            "@@ -1,4 +1,6 @@\n"
            "+import hmac\n"
            "+\n"
            " def verify_signature(expected, provided):\n"
            "-    return expected == provided\n"
            "+    return hmac.compare_digest(expected, provided)\n"
        ),
        review_comment="use `hmac.compare_digest` instead of `==` so signature verification does not leak timing information",
        intent="prevent timing side-channel in signature check",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/cache.py b/pkg/cache.py\n"
            "--- a/pkg/cache.py\n"
            "+++ b/pkg/cache.py\n"
            "@@ -8,5 +8,6 @@\n"
            " def lookup(cache, key):\n"
            "     if key not in cache:\n"
            "         return None\n"
            "+    import copy\n"
            "+    return copy.deepcopy(cache[key])\n"
        ),
        review_comment="return a `copy.deepcopy` on every cache lookup so callers cannot mutate cached objects",
        intent="defensively isolate cached values",
        judgment="declined",
        decline_reason="deep-copying on every read introduces a severe hot-path latency regression; cached values are immutable dataclasses by contract",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/dates.py b/pkg/dates.py\n"
            "--- a/pkg/dates.py\n"
            "+++ b/pkg/dates.py\n"
            "@@ -1,4 +1,4 @@\n"
            " def parse_iso_date(raw):\n"
            "     if not raw:\n"
            "-        return None\n"
            "+        raise ValueError('date string is required')\n"
            "     return date.fromisoformat(raw)\n"
        ),
        review_comment="raise `ValueError` instead of returning `None` when `raw` is empty while fixing the timezone parsing bug",
        intent="make empty input fail loudly",
        judgment="declined",
        decline_reason="existing callers rely on `None` for optional blank date fields; changing the return contract breaks callers and is unrelated to the timezone fix",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/worker.py b/pkg/worker.py\n"
            "--- a/pkg/worker.py\n"
            "+++ b/pkg/worker.py\n"
            "@@ -14,6 +14,8 @@\n"
            " def process_job(job):\n"
            "     if job.attempts >= job.max_attempts:\n"
            "         return 'dead_letter'\n"
            "+    # Increment attempts before running\n"
            "     job.attempts += 1\n"
            "     return run(job)\n"
        ),
        review_comment="add an inline comment above `job.attempts += 1` explaining that it increments attempts",
        intent="document obvious line of code",
        judgment="declined",
        decline_reason="low-value style nitpick; the statement `job.attempts += 1` is self-explanatory and a redundant comment adds noise",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/ledger.py b/pkg/ledger.py\n"
            "--- a/pkg/ledger.py\n"
            "+++ b/pkg/ledger.py\n"
            "@@ -20,4 +20,4 @@\n"
            " def balance_cents(entries):\n"
            "-    return sum(entry.amount for entry in entries)\n"
            "+    return sum(int(entry.amount) for entry in entries)\n"
        ),
        review_comment="while fixing this rounding bug, also migrate the entire ledger module from integer cents to `Decimal`",
        intent="standardize currency representation",
        judgment="declined",
        decline_reason="migrating the whole ledger storage format to `Decimal` is a large out-of-scope refactor that requires a separate design doc and migration",
    ),
    CuratedCase(
        change_kind="bug_fix",
        diff=(
            "diff --git a/pkg/queue.py b/pkg/queue.py\n"
            "--- a/pkg/queue.py\n"
            "+++ b/pkg/queue.py\n"
            "@@ -5,6 +5,6 @@\n"
            " def dequeue(items):\n"
            "     if not items:\n"
            "         return None\n"
            "-    return items.pop(0)\n"
            "+    return items.pop()\n"
        ),
        review_comment="use `items.pop()` instead of `items.pop(0)` to avoid O(n) list shifting",
        intent="avoid linear shift cost",
        judgment="declined",
        decline_reason="switching `pop(0)` to `pop()` reverses FIFO queue ordering into LIFO and breaks callers; use `collections.deque` in a follow-up instead",
    ),
    # --- feature (10 cases: 5 acted_on, 5 declined) ---
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/client.py b/pkg/client.py\n"
            "--- a/pkg/client.py\n"
            "+++ b/pkg/client.py\n"
            "@@ -1,4 +1,11 @@\n"
            " def get(self, path):\n"
            "-    return self._session.get(path)\n"
            "+    return self._session.get(path, timeout=self._timeout)\n"
            "+\n"
            "+def get_with_retries(self, path, attempts=3):\n"
            "+    for attempt in range(attempts):\n"
            "+        try:\n"
            "+            return self.get(path)\n"
            "+        except TransientError:\n"
            "+            if attempt == attempts - 1:\n"
            "+                raise\n"
        ),
        review_comment="pass an explicit timeout to `_session.get` and re-raise on the final failed retry instead of returning `None`",
        intent="prevent hung sockets and silent retry exhaustion",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/store.py b/pkg/store.py\n"
            "--- a/pkg/store.py\n"
            "+++ b/pkg/store.py\n"
            "@@ -1,4 +1,8 @@\n"
            " def put(self, key, value):\n"
            "     self._store[key] = value\n"
            "+\n"
            "+def put_validated(self, key, value):\n"
            "+    if not isinstance(key, str) or not key.strip():\n"
            '+        raise ValueError("key must be a non-empty string")\n'
            "+    self._store[key] = value\n"
        ),
        review_comment="reject blank or non-string keys at the boundary so invalid keys cannot silently corrupt the index",
        intent="validate user input before persistence",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/search.py b/pkg/search.py\n"
            "--- a/pkg/search.py\n"
            "+++ b/pkg/search.py\n"
            "@@ -1,4 +1,4 @@\n"
            " def find_by_slug(conn, slug):\n"
            "-    sql = f\"SELECT id, title FROM articles WHERE slug = '{slug}'\"\n"
            "-    return conn.execute(sql).fetchall()\n"
            '+    sql = "SELECT id, title FROM articles WHERE slug = ?"\n'
            "+    return conn.execute(sql, (slug,)).fetchall()\n"
        ),
        review_comment="bind `slug` as a parameterized query argument instead of interpolating it into the SQL string",
        intent="prevent SQL injection in new search endpoint",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/feed.py b/pkg/feed.py\n"
            "--- a/pkg/feed.py\n"
            "+++ b/pkg/feed.py\n"
            "@@ -1,4 +1,7 @@\n"
            " def items(self, limit=50):\n"
            "     return self._store.items()[:limit]\n"
            "+\n"
            "+def items_since(self, since, limit=50):\n"
            "+    if limit < 1:\n"
            '+        raise ValueError("limit must be positive")\n'
            "+    return [item for item in self._store.items() if item.updated >= since][:limit]\n"
        ),
        review_comment="validate that `limit >= 1` on `items_since` so negative limits do not slice from the end of the list",
        intent="prevent surprising negative-slice behavior",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/exporter.py b/pkg/exporter.py\n"
            "--- a/pkg/exporter.py\n"
            "+++ b/pkg/exporter.py\n"
            "@@ -1,6 +1,7 @@\n"
            " def export_csv(rows, destination):\n"
            "-    lock.acquire()\n"
            "-    write_rows(rows, destination)\n"
            "-    lock.release()\n"
            "+    with lock:\n"
            "+        write_rows(rows, destination)\n"
        ),
        review_comment="acquire `lock` with a `with` block so an I/O error in `write_rows` cannot permanently deadlock subsequent exports",
        intent="avoid leaked lock on exception",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/webhook.py b/pkg/webhook.py\n"
            "--- a/pkg/webhook.py\n"
            "+++ b/pkg/webhook.py\n"
            "@@ -1,5 +1,6 @@\n"
            " def dispatch_event(event, url):\n"
            "-    return post_json(url, event.to_dict())\n"
            "+    payload = event.to_dict()\n"
            "+    payload['schema_version'] = 2\n"
            "+    return post_json(url, payload)\n"
        ),
        review_comment="bump the webhook payload `schema_version` to 2 and drop legacy fields in this PR",
        intent="clean up webhook payload schema",
        judgment="declined",
        decline_reason="dropping legacy webhook fields breaks existing subscribers; schema v2 needs a versioned endpoint and deprecation window",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/router.py b/pkg/router.py\n"
            "--- a/pkg/router.py\n"
            "+++ b/pkg/router.py\n"
            "@@ -10,5 +10,7 @@\n"
            " def match_route(routes, path):\n"
            "     for route in routes:\n"
            "-        if route.pattern.match(path):\n"
            "+        import re\n"
            "+        if re.compile(route.raw_pattern).match(path):\n"
            "             return route\n"
            "     return None\n"
        ),
        review_comment="compile `route.raw_pattern` inside `match_route` so `Route` objects do not need to store precompiled regexes",
        intent="simplify the Route data structure",
        judgment="declined",
        decline_reason="recompiling regexes on every incoming request creates a hot-path CPU regression; precompiled patterns on `Route` are deliberate",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/cli.py b/pkg/cli.py\n"
            "--- a/pkg/cli.py\n"
            "+++ b/pkg/cli.py\n"
            "@@ -1,4 +1,6 @@\n"
            " def add_export_flags(parser):\n"
            '     parser.add_argument("--format", choices=("json", "csv"), default="json")\n'
            '+    parser.add_argument("--output", default="-")\n'
        ),
        review_comment="also add YAML, Parquet, and Excel output formats to `--format` in this change",
        intent="expand export format support",
        judgment="declined",
        decline_reason="adding Parquet and Excel writers introduces heavy optional dependencies and is out of scope for this JSON/CSV export PR",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/notify.py b/pkg/notify.py\n"
            "--- a/pkg/notify.py\n"
            "+++ b/pkg/notify.py\n"
            "@@ -1,4 +1,4 @@\n"
            " def format_subject(prefix, title):\n"
            '-    return f"[{prefix}] {title}"\n'
            "+    return '[{}] {}'.format(prefix, title)\n"
        ),
        review_comment="use `str.format()` instead of an f-string for `format_subject`",
        intent="prefer older string formatting style",
        judgment="declined",
        decline_reason="low-value style nitpick; the codebase targets Python 3.12 and standardizes on f-strings for readability",
    ),
    CuratedCase(
        change_kind="feature",
        diff=(
            "diff --git a/pkg/pagination.py b/pkg/pagination.py\n"
            "--- a/pkg/pagination.py\n"
            "+++ b/pkg/pagination.py\n"
            "@@ -1,5 +1,5 @@\n"
            " def list_events(cursor=None, limit=25):\n"
            "-    return fetch_page(cursor=cursor, limit=limit)\n"
            "+    return fetch_page(offset=0 if cursor is None else int(cursor), limit=limit)\n"
        ),
        review_comment="replace opaque cursor pagination with integer `offset` pagination so clients can jump to arbitrary page numbers",
        intent="allow random-access page jumps",
        judgment="declined",
        decline_reason="integer offsets degrade to full table scans on large tables and break the cursor contract already published to API clients",
    ),
    # --- config (10 cases: 5 acted_on, 5 declined) ---
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/service.yaml b/config/service.yaml\n"
            "--- a/config/service.yaml\n"
            "+++ b/config/service.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            " upstream_url: https://api.example.com/v1\n"
            "-verify_tls: false\n"
            "+verify_tls: true\n"
        ),
        review_comment="keep `verify_tls: true` in the default service config so production deployments never disable certificate validation",
        intent="enforce TLS certificate verification by default",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/server.yaml b/config/server.yaml\n"
            "--- a/config/server.yaml\n"
            "+++ b/config/server.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            "-connect_timeout_seconds: 0\n"
            "+connect_timeout_seconds: 15\n"
            " read_timeout_seconds: 30\n"
        ),
        review_comment="set a finite `connect_timeout_seconds` instead of `0` so stalled upstream peers cannot exhaust worker slots indefinitely",
        intent="prevent unbounded socket hangs",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/features.yaml b/config/features.yaml\n"
            "--- a/config/features.yaml\n"
            "+++ b/config/features.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            " rollout_stage: canary\n"
            "-beta_checkout_enabled: true\n"
            "+beta_checkout_enabled: false\n"
        ),
        review_comment="default `beta_checkout_enabled` to `false` so unfinished checkout code stays behind the feature flag until explicitly enabled",
        intent="keep incomplete feature gated off by default",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/logging.yaml b/config/logging.yaml\n"
            "--- a/config/logging.yaml\n"
            "+++ b/config/logging.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            " format: json\n"
            "-log_request_headers: true\n"
            "+log_request_headers: false\n"
        ),
        review_comment="disable `log_request_headers` by default so Authorization tokens and session cookies are not written to plaintext logs",
        intent="prevent credential leakage into application logs",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/limits.yaml b/config/limits.yaml\n"
            "--- a/config/limits.yaml\n"
            "+++ b/config/limits.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            "-max_upload_bytes: 0\n"
            "+max_upload_bytes: 10485760\n"
            " max_concurrent_uploads: 8\n"
        ),
        review_comment="cap `max_upload_bytes` at 10 MiB instead of `0` (unlimited) to protect the service from memory exhaustion",
        intent="enforce bounded upload size",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/logging.yaml b/config/logging.yaml\n"
            "--- a/config/logging.yaml\n"
            "+++ b/config/logging.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            "-log_level: warning\n"
            "+log_level: debug\n"
            " format: json\n"
        ),
        review_comment="switch the default production `log_level` to `debug` so every request body is always logged",
        intent="maximize log verbosity in production",
        judgment="declined",
        decline_reason="enabling `debug` logging in production causes a hot-path I/O and log-volume regression; use per-route sampling or temporary overrides instead",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/network.yaml b/config/network.yaml\n"
            "--- a/config/network.yaml\n"
            "+++ b/config/network.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            "-bind_host: 192.0.2.10\n"
            "+bind_host: 0.0.0.0\n"
            " bind_port: 8080\n"
        ),
        review_comment="hardcode `0.0.0.0` in the example config instead of the documentation placeholder IP",
        intent="bind all interfaces in the example config",
        judgment="declined",
        decline_reason="binding all interfaces by default exposes an unauthenticated admin port; keeping an explicit interface placeholder in the example is safer",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/cache.yaml b/config/cache.yaml\n"
            "--- a/config/cache.yaml\n"
            "+++ b/config/cache.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            "-ttl_seconds: 60\n"
            "+cache_ttl_sec: 60\n"
            " max_entries: 1000\n"
        ),
        review_comment="rename the config key `ttl_seconds` to `cache_ttl_sec` to save two characters",
        intent="shorten config key name",
        judgment="declined",
        decline_reason="renaming an existing config key breaks every deployed `cache.yaml` file without a deprecation fallback",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/service.yaml b/config/service.yaml\n"
            "--- a/config/service.yaml\n"
            "+++ b/config/service.yaml\n"
            "@@ -1,4 +1,4 @@\n"
            "-retries: 3\n"
            "-timeout: 10\n"
            "+timeout: 10\n"
            "+retries: 3\n"
        ),
        review_comment="reorder `retries` and `timeout` alphabetically in `config/service.yaml`",
        intent="sort YAML keys alphabetically",
        judgment="declined",
        decline_reason="low-value style nitpick; keys in `config/service.yaml` are grouped logically by subsystem and no linter enforces alphabetical order",
    ),
    CuratedCase(
        change_kind="config",
        diff=(
            "diff --git a/config/pool.yaml b/config/pool.yaml\n"
            "--- a/config/pool.yaml\n"
            "+++ b/config/pool.yaml\n"
            "@@ -1,3 +1,3 @@\n"
            " min_connections: 2\n"
            "-max_connections: 20\n"
            "+max_connections: 200\n"
        ),
        review_comment="also rewrite the YAML loader to use TOML in this timeout-tuning PR",
        intent="migrate configuration format from YAML to TOML",
        judgment="declined",
        decline_reason="migrating all deployment configs from YAML to TOML is out of scope for a pool-sizing adjustment and requires operator migration steps",
    ),
    # --- dependency_bump (10 cases: 5 acted_on, 5 declined) ---
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/requirements.txt b/requirements.txt\n"
            "--- a/requirements.txt\n"
            "+++ b/requirements.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "-requests>=2.28.0\n"
            "+requests==2.32.3\n"
        ),
        review_comment="pin `requests` to an exact version (`2.32.3`) instead of an open lower bound so CI and release builds stay reproducible",
        intent="ensure deterministic dependency resolution",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -8,3 +8,3 @@\n"
            " dependencies = [\n"
            '-    "urllib3==2.0.4",\n'
            '+    "urllib3==2.2.3",\n'
            " ]\n"
        ),
        review_comment="bump `urllib3` to `2.2.3` to pick up the redirect header stripping security fix",
        intent="remediate known HTTP client security vulnerability",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/requirements-dev.txt b/requirements-dev.txt\n"
            "--- a/requirements-dev.txt\n"
            "+++ b/requirements-dev.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "-pytest==7.4.0\n"
            "+pytest==8.3.4\n"
        ),
        review_comment="update the lockfile alongside this `pytest` bump so `uv sync --locked` does not fail in CI",
        intent="keep lockfile synchronized with declared dev dependencies",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -12,4 +12,4 @@\n"
            " [project.optional-dependencies]\n"
            " dev = [\n"
            '-    "ruff==0.14.0",\n'
            '+    "ruff==0.15.10",\n'
            " ]\n"
        ),
        review_comment="match the `ruff` version in `pyproject.toml` to the exact `0.15.10` version pinned by CI so local and CI lint results agree",
        intent="eliminate local-vs-CI linter version drift",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -5,3 +5,3 @@\n"
            " dependencies = [\n"
            '-    "PyYAML==5.4.1",\n'
            '+    "PyYAML==6.0.2",\n'
            " ]\n"
        ),
        review_comment="upgrade `PyYAML` to `6.0.2` because `5.4.1` fails to build wheels under Cython 3 on Python 3.12",
        intent="fix source install failures on Python 3.12",
        judgment="acted_on",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -5,3 +5,3 @@\n"
            " dependencies = [\n"
            '-    "pydantic>=1.10,<2",\n'
            '+    "pydantic>=2.9,<3",\n'
            " ]\n"
        ),
        review_comment="jump `pydantic` from v1 to v2 in this routine patch-update PR",
        intent="move to latest major version immediately",
        judgment="declined",
        decline_reason="upgrading `pydantic` from v1 to v2 is a breaking major-version migration that requires rewriting validators and model serialization in a dedicated PR",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/requirements.txt b/requirements.txt\n"
            "--- a/requirements.txt\n"
            "+++ b/requirements.txt\n"
            "@@ -1,3 +1,3 @@\n"
            "-httpx==0.27.2\n"
            "+httpx>=0.27.0\n"
            " anyio==4.6.2\n"
        ),
        review_comment="unpin `httpx` to `>=0.27.0` so we automatically receive future releases without opening bump PRs",
        intent="reduce dependency maintenance PRs",
        judgment="declined",
        decline_reason="unpinning runtime dependencies breaks reproducible builds and can silently pull breaking minor releases into CI",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -6,3 +6,4 @@\n"
            " dependencies = [\n"
            '     "click==8.1.7",\n'
            '+    "rich==13.9.4",\n'
            " ]\n"
        ),
        review_comment="while bumping `click`, also replace our stdlib table printer with `rich`",
        intent="add colored terminal tables",
        judgment="declined",
        decline_reason="adding a new runtime dependency and rewriting CLI output formatting is out of scope for a patch dependency bump",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/requirements.txt b/requirements.txt\n"
            "--- a/requirements.txt\n"
            "+++ b/requirements.txt\n"
            "@@ -1,3 +1,3 @@\n"
            "-cryptography==43.0.3\n"
            "+cryptography==44.0.0a1\n"
        ),
        review_comment="bump `cryptography` to the `44.0.0a1` pre-release alpha to test upcoming features early",
        intent="adopt pre-release cryptography build",
        judgment="declined",
        decline_reason="shipping an alpha pre-release of a security-critical library in production dependencies is unsafe; wait for a stable release",
    ),
    CuratedCase(
        change_kind="dependency_bump",
        diff=(
            "diff --git a/requirements.txt b/requirements.txt\n"
            "--- a/requirements.txt\n"
            "+++ b/requirements.txt\n"
            "@@ -1,3 +1,3 @@\n"
            "-orjson==3.10.11\n"
            "+simplejson==3.19.3\n"
        ),
        review_comment="swap `orjson` for `simplejson` so we do not depend on a Rust extension wheel",
        intent="avoid native Rust wheel dependency",
        judgment="declined",
        decline_reason="replacing `orjson` with `simplejson` causes a measurable serialization throughput regression on the hot path and changes bytes-vs-str return types",
    ),
)


def _validate_row_id(row_id: object, index: int, seen_row_ids: dict[str, int], errors: list[str]) -> str:
    """Check row_id is a unique non-empty string and return its display form."""
    if not isinstance(row_id, str) or not row_id.strip():
        errors.append(f"<index:{index}>: row_id must be a non-empty string")
    elif row_id in seen_row_ids:
        errors.append(f"duplicate row_id {row_id!r} at indices {seen_row_ids[row_id]} and {index}")
    else:
        seen_row_ids[row_id] = index
    return str(row_id)


def _validate_decline_reason(row: dict, row_id: str, judgment: object, errors: list[str]) -> None:
    """Require a decline_reason for declined rows and forbid it on acted_on rows."""
    if judgment == "declined":
        reason = row.get("decline_reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{row_id}: declined row must include a non-empty decline_reason")
    elif judgment == "acted_on" and "decline_reason" in row:
        errors.append(f"{row_id}: acted_on row must not include decline_reason")


def _validate_text_fields(row: dict, row_id: str, errors: list[str]) -> None:
    """Check diff, review_comment, and intent are non-empty strings of the right shape."""
    diff = row["diff"]
    if not isinstance(diff, str) or not diff.startswith("diff --git"):
        errors.append(f"{row_id}: diff must start with 'diff --git'")
    comment = row["review_comment"]
    if not isinstance(comment, str) or not comment.strip():
        errors.append(f"{row_id}: review_comment must be a non-empty string")
    intent = row["intent"]
    if not isinstance(intent, str) or not intent.strip():
        errors.append(f"{row_id}: intent must be a non-empty string")


def _validate_row_values(row: dict, row_id: str, errors: list[str]) -> str:
    """Validate one row's categorical and text fields and return its judgment as text."""
    kind = row["change_kind"]
    if kind not in KINDS:
        errors.append(f"{row_id}: invalid change_kind {kind!r}")
    judgment = row["judgment"]
    if judgment not in JUDGMENTS:
        errors.append(f"{row_id}: invalid judgment {judgment!r}")
    _validate_decline_reason(row, row_id, judgment, errors)
    _validate_text_fields(row, row_id, errors)
    return str(judgment)


def _triple_for(row: dict) -> tuple[str, str, str] | None:
    """Return the row's identity triple when all three parts are strings."""
    diff = row["diff"]
    comment = row["review_comment"]
    intent = row["intent"]
    if isinstance(diff, str) and isinstance(comment, str) and isinstance(intent, str):
        return (diff, comment, intent)
    return None


def _validate_triples(triples: dict[tuple[str, str, str], list[tuple[str, str]]], errors: list[str]) -> None:
    """Report duplicate and contradictory label errors for repeated identity triples."""
    for entries in triples.values():
        if len(entries) <= 1:
            continue
        colliding_ids = [rid for rid, _ in entries]
        judgments = sorted({j for _, j in entries})
        if len(judgments) > 1:
            errors.append(
                f"contradictory labels {judgments} for identical (diff, review_comment, intent) "
                f"triple across row_ids {colliding_ids}"
            )
        errors.append(f"duplicate (diff, review_comment, intent) triple across row_ids {colliding_ids}")


def published_text(row: dict) -> str:
    """Join the row fields that are published, in a fixed order."""
    fields = ("diff", "review_comment", "intent", "decline_reason")
    return "\n".join(row[name] for name in fields if isinstance(row.get(name), str))


def leak_findings(text: str) -> list[tuple[str, str, int, str]]:
    """Scan one block with the repo leak scanner.

    Built-in patterns always run. Nickname terms run when
    `tools/leakscan.local.txt` (or `LEAKSCAN_TERMS`) is present; a missing
    default file loads zero terms and does not raise.
    """
    patterns = [*leakscan.PATTERNS, *leakscan.load_terms(None)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "row.txt"
        path.write_text(text, encoding="utf-8")
        return leakscan.scan_tree(path, patterns)


def _leak_class_label(name: str) -> str:
    """Class name safe to print. A local term's label embeds the term, so drop it."""
    if name.startswith("local-term["):
        return "local-term"
    return name


def _reject_leaks(row: dict, row_id: str, errors: list[str]) -> None:
    """Record leak-scanner class names for one row. The matched text stays out."""
    classes = sorted({_leak_class_label(name) for name, _, _, _ in leak_findings(published_text(row))})
    if classes:
        errors.append(f"{row_id}: leak scan found {', '.join(classes)}")


def validate_corpus(rows: list[dict]) -> None:
    """Validate corpus invariants and fail closed on duplicates or contradictions.

    Checks every row for required fields, valid change_kind/judgment, matched
    decline_reason presence/absence, unique row_ids, zero contradictory labels
    for identical (diff, review_comment, intent) triples, zero duplicate
    (diff, review_comment, intent) triples, and zero leak-scanner findings in
    the published text.
    """
    errors: list[str] = []
    seen_row_ids: dict[str, int] = {}
    triples: dict[tuple[str, str, str], list[tuple[str, str]]] = {}

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"<index:{index}>: row must be a mapping")
            continue
        row_id = row.get("row_id", f"<index:{index}>")
        missing = _REQUIRED_FIELDS - set(row)
        if missing:
            errors.append(f"{row_id}: missing required fields {sorted(missing)}")
            continue

        display_id = _validate_row_id(row_id, index, seen_row_ids, errors)
        judgment = _validate_row_values(row, display_id, errors)
        _reject_leaks(row, display_id, errors)
        triple = _triple_for(row)
        if triple is not None:
            triples.setdefault(triple, []).append((display_id, judgment))

    _validate_triples(triples, errors)
    if errors:
        raise ValueError("Invalid labeled review corpus:\n- " + "\n- ".join(errors))


def build_corpus(seed: int = SEED, n: int = SLICE_SIZE) -> list[dict]:
    """Build `n` unique curated review-comment rows, ordered deterministically from `seed`."""
    if n < 0 or n > len(CURATED_CASES):
        raise ValueError(f"Requested slice size {n} is out of range (0..{len(CURATED_CASES)})")

    rng = random.Random(f"labeled-corpus:{seed}")  # noqa: S311 - deterministic corpus layout, not security
    ordered = list(CURATED_CASES)
    rng.shuffle(ordered)
    selected = ordered[:n]

    rows: list[dict] = []
    for index, case in enumerate(selected):
        row: dict = {
            "row_id": f"rq-{index + 1:04d}",
            "change_kind": case.change_kind,
            "judgment": case.judgment,
            "diff": case.diff,
            "review_comment": case.review_comment,
            "intent": case.intent,
        }
        if case.judgment == "declined":
            row["decline_reason"] = case.decline_reason
        rows.append(row)

    validate_corpus(rows)
    return rows


def row_hash(row: dict) -> str:
    """Short, deterministic hash of one row's canonical form."""
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def corpus_digest(rows: list[dict]) -> str:
    """sha256 over every row's id and canonical JSON, in row order."""
    h = hashlib.sha256()
    for row in rows:
        h.update(row["row_id"].encode() + b"\0" + json.dumps(row, sort_keys=True).encode() + b"\0")
    return h.hexdigest()


def strata(rows: list[dict]) -> list[dict]:
    """Report the share of each change kind, including kinds with zero rows."""
    counts = {kind: 0 for kind in KINDS}
    for row in rows:
        counts[row["change_kind"]] += 1
    return [{"label": kind, "n": counts[kind]} for kind in KINDS]


def apply_labels(rows: list[dict], labels: dict[str, dict]) -> list[dict]:
    """Apply a maintainer's labels to every row and return the relabeled slice.

    labels maps row_id to an entry with only "judgment" and, for declined
    rows, "decline_reason". Coverage must be exact: every row labeled, no
    unknown row named. A declined row carries a non-empty decline_reason; an
    acted-on row carries none (an explicit null is accepted and dropped).
    Nothing but the label fields moves: diff, comment, intent and change_kind
    are the frozen slice's content. Fails closed on any malformed input
    before the caller sees a row.
    """
    by_id = {row["row_id"]: row for row in rows}
    unknown = sorted(set(labels) - set(by_id))
    if unknown:
        raise ValueError("labels name row_ids the corpus does not hold: " + ", ".join(unknown))
    missing = sorted(set(by_id) - set(labels))
    if missing:
        raise ValueError("labels are incomplete, no label for: " + ", ".join(missing))

    labeled: list[dict] = []
    for row in rows:
        entry = labels[row["row_id"]]
        if not isinstance(entry, dict) or set(entry) - {"judgment", "decline_reason"}:
            raise ValueError(f"{row['row_id']}: a label carries only judgment and decline_reason keys")
        judgment = entry.get("judgment")
        if judgment not in JUDGMENTS:
            raise ValueError(f"{row['row_id']}: judgment must be one of {', '.join(JUDGMENTS)}")
        reason = entry.get("decline_reason")
        new_row = dict(row)
        new_row["judgment"] = judgment
        if judgment == "declined":
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{row['row_id']}: a declined row carries a non-empty decline_reason")
            new_row["decline_reason"] = reason
        else:
            if reason is not None:
                raise ValueError(f"{row['row_id']}: an acted_on row carries no decline_reason")
            new_row.pop("decline_reason", None)
        labeled.append(new_row)
    validate_corpus(labeled)
    return labeled


def read_labels_file(path: Path) -> tuple[str, dict[str, dict]] | None:
    """Read a labels source file, or return None when it is absent.

    The file is a JSON object {"label_source": str, "labels": {row_id:
    label}}; the labels mapping itself is validated by apply_labels.
    """
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("labels"), dict):
        raise ValueError(f"{path}: a labels file is an object with label_source and labels mappings")
    source = payload.get("label_source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{path}: a labels file carries a non-empty label_source")
    return source, payload["labels"]


def _check_label_source_text(label_source: str) -> None:
    """Refuse a label_source whose text fails the repo leak scanner.

    The value lands in the public sidecar, so it goes past the same scan as
    the published row text. The matched text stays out of the error.
    """
    classes = sorted({_leak_class_label(name) for name, _, _, _ in leak_findings(label_source)})
    if classes:
        raise ValueError("label_source fails the repo leak scan: " + ", ".join(classes))


def _refuse_to_wipe_a_relabel() -> None:
    """Fail closed when a plain regeneration would drop a maintainer's labels."""
    if not METADATA_FILE.exists():
        return
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    if metadata.get("label_source") != LABEL_SOURCE:
        raise ValueError(
            "refusing to regenerate the slice: the sidecar's label_source is not "
            f"{LABEL_SOURCE} and {LABELS_FILE.name} does not stand beside the frozen "
            "files; restore the labels source or pass --apply-labels; nothing written"
        )


def write_corpus(
    seed: int = SEED,
    n: int = SLICE_SIZE,
    labels: dict[str, dict] | None = None,
    label_source: str | None = None,
) -> list[dict]:
    """Generate the curated slice and commit it to the frozen files.

    The maintainer's labels file is the source of the labels: when it stands
    beside the frozen files and no labels are passed, the plain call reads it
    and relabels the fresh build with it. When it is absent and the sidecar on
    disk records a relabeled slice, the plain call refuses before any write.
    With labels, every row is relabeled through apply_labels first, the sidecar
    records the given label_source instead of the placeholder constant, and
    the labels themselves are written to LABELS_FILE so they stay the source.
    label_source is free text landing in a public file, so it goes past the
    repo leak scanner before anything is written.
    """
    if label_source is not None and (not isinstance(label_source, str) or not label_source.strip()):
        raise ValueError("label_source must be a non-empty string")
    if labels is None:
        source = read_labels_file(LABELS_FILE)
        if source is not None:
            labels = source[1]
            if label_source is None:
                label_source = source[0]
        else:
            _refuse_to_wipe_a_relabel()
    if label_source is None:
        label_source = LABEL_SOURCE
    _check_label_source_text(label_source)
    rows = build_corpus(seed, n)
    if labels is not None:
        rows = apply_labels(rows, labels)
    DATA_FILE.write_text(
        json.dumps(rows, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    metadata = {
        "seed": seed,
        "total_rows": len(rows),
        "source": "suites/review_quality/rq_labeled_corpus.py",
        "label_source": label_source,
        "strata": strata(rows),
        "row_hashes": [row_hash(row) for row in rows],
        "digest": corpus_digest(rows),
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if labels is not None:
        LABELS_FILE.write_text(
            json.dumps(
                {"label_source": label_source, "labels": labels}, indent=2, sort_keys=True, ensure_ascii=True
            )
            + "\n",
            encoding="utf-8",
        )
    return rows


def _apply_labels_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run the --apply-labels path: validate, refuse cleanly, write, read back."""
    try:
        payload = json.loads(args.apply_labels.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("labels"), dict):
            raise SystemExit('labels file must be a JSON object with a "labels" mapping')
        labels = payload["labels"]
        source = args.label_source if args.label_source is not None else payload.get("label_source")
        if not isinstance(source, str) or not source.strip():
            raise SystemExit("a label_source is required, in the file or via --label-source")

        rows = apply_labels(build_corpus(), labels)
        if args.dry_run:
            counts = {judgment: 0 for judgment in JUDGMENTS}
            for row in rows:
                counts[row["judgment"]] += 1
            print(
                f"dry run: {len(rows)} rows labeled; {counts}; digest {corpus_digest(rows)}; nothing written"
            )
            return 0

        write_corpus(labels=labels, label_source=source)
    except (ValueError, OSError) as exc:
        # a refusal (shape, coverage, the wipe guard, the leak scan) or a
        # labels path that is not there exits with its own message instead
        # of a traceback that buries it
        raise SystemExit(str(exc)) from None

    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    if not _written_slice_matches(rows, labels, source):
        raise SystemExit("the files on disk do not match the relabeled slice; inspect by hand")
    print(f"applied {len(labels)} labels; label_source {source}; digest {metadata['digest']}")
    return 0


def _written_slice_is(rows: list[dict]) -> bool:
    """True when the frozen files on disk carry exactly these rows."""
    stored = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    return (
        stored == rows
        and metadata["row_hashes"] == [row_hash(row) for row in rows]
        and metadata["digest"] == corpus_digest(rows)
        and metadata["total_rows"] == len(rows)
    )


def _written_slice_matches(rows: list[dict], labels: dict[str, dict], source: str) -> bool:
    """True when the three files on disk carry exactly what was written."""
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    return (
        _written_slice_is(rows)
        and metadata["label_source"] == source
        and read_labels_file(LABELS_FILE) == (source, labels)
    )


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate the frozen labeled slice; with --apply-labels, apply a "
            "maintainer's labels to every row, record their source, and write "
            "it beside the frozen files."
        )
    )
    parser.add_argument(
        "--apply-labels",
        type=Path,
        default=None,
        help=(
            'path to a labels JSON: {"label_source": "...", "labels": '
            '{"rq-0001": {"judgment": "acted_on" | "declined", "decline_reason": "..."}}}'
        ),
    )
    parser.add_argument(
        "--label-source",
        default=None,
        help="override the label_source the labels file records",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the labels and report the counts, write nothing",
    )
    args = parser.parse_args(argv)

    if args.apply_labels is None:
        if args.dry_run or args.label_source is not None:
            parser.error(
                "--dry-run and --label-source need --apply-labels; without it "
                "the plain call regenerates the slice from the labels source "
                "beside the frozen files"
            )
        try:
            rows = write_corpus()
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from None
        if not _written_slice_is(rows):
            raise SystemExit("the files on disk do not match the slice; inspect by hand")
        print(f"wrote {len(rows)} rows; digest {corpus_digest(rows)}")
        return 0
    return _apply_labels_cli(parser, args)


if __name__ == "__main__":
    raise SystemExit(_cli())
