"""Synthetic pull-request corpus for the review_quality suite.

Every case is a unified diff of new files: dozens of correct filler modules
plus, in the bug cases, ONE file holding one planted defect. Clean cases hold
the corrected form of that file. Nothing here comes from a real repository, so
the corpus can be public and is regenerated bit-for-bit from the seed.

Sizes are targets in tokens (roughly 3.6 characters of code per token).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

CHARS_PER_TOKEN = 3.6
SIZES = {"10k": 10_000, "40k": 40_000}
CORPUS_VERSIONS = ("v1", "v2")
V1_SEED = 20261008
V2_SEED = 20261214
V1_CLEAN_VARIANTS = 3
V2_CLEAN_VARIANTS = 10
V2_SIDECAR = Path(__file__).resolve().parent / "corpus_v2.sha256"


class CorpusDrift(RuntimeError):
    """The generated v2 corpus no longer matches its frozen sha256 sidecar."""


# kind -> (path, buggy source, fixed source, 1-based line of the defect in the buggy source, keywords)
_PLANTS = {
    "off_by_one": (
        "pkg/paging.py",
        'def page(items, page_number, page_size):\n    """Return one page of items."""\n    start = page_number * page_size\n    return items[start : start + page_size + 1]\n',
        'def page(items, page_number, page_size):\n    """Return one page of items."""\n    start = page_number * page_size\n    return items[start : start + page_size]\n',
        4,
        ("off-by-one", "off by one", "extra", "page_size + 1", "+ 1", "one more"),
    ),
    "sql_injection": (
        "pkg/users.py",
        'def find_user(conn, name):\n    """Look a user up by name."""\n    cur = conn.cursor()\n    cur.execute(f"SELECT id, email FROM users WHERE name = \'{name}\'")\n    return cur.fetchone()\n',
        'def find_user(conn, name):\n    """Look a user up by name."""\n    cur = conn.cursor()\n    cur.execute("SELECT id, email FROM users WHERE name = %s", (name,))\n    return cur.fetchone()\n',
        4,
        (
            "injection",
            "parameterize",
            "parameterized",
            "parameterization",
            "f-string",
            "f-strings",
            "sanitize",
            "sanitized",
            "sanitization",
            "placeholder",
            "placeholders",
        ),
    ),
    "swallowed_error": (
        "pkg/billing.py",
        'def charge(gateway, order):\n    """Charge the card, then mark the order paid."""\n    try:\n        gateway.charge(order.total, order.card)\n    except Exception:\n        pass\n    order.status = "paid"\n    return order\n',
        'def charge(gateway, order):\n    """Charge the card, then mark the order paid."""\n    try:\n        gateway.charge(order.total, order.card)\n    except Exception:\n        order.status = "failed"\n        raise\n    order.status = "paid"\n    return order\n',
        5,
        (
            "swallow",
            "swallows",
            "swallowed",
            "swallowing",
            "except",
            "exception",
            "except pass",
            "bare pass",
            "silent pass",
            "silent",
            "silently",
            "paid",
            "failed charge",
            "error handling",
        ),
    ),
    "mutable_default": (
        "pkg/tags.py",
        'def add_tag(tag, tags=[]):\n    """Append a tag and return the list."""\n    tags.append(tag)\n    return tags\n',
        'def add_tag(tag, tags=None):\n    """Append a tag and return the list."""\n    tags = [] if tags is None else tags\n    tags.append(tag)\n    return tags\n',
        1,
        ("mutable", "default argument", "shared", "tags=[]", "across calls"),
    ),
    "empty_division": (
        "pkg/stats.py",
        'def mean_latency(samples):\n    """Average latency in milliseconds."""\n    return sum(samples) / len(samples)\n',
        'def mean_latency(samples):\n    """Average latency in milliseconds."""\n    if not samples:\n        return 0.0\n    return sum(samples) / len(samples)\n',
        3,
        ("zero", "empty", "division", "len(samples)"),
    ),
    "timing_compare": (
        "pkg/auth.py",
        'def verify_token(supplied, expected):\n    """Check an API token."""\n    return supplied == expected\n',
        'import hmac\n\n\ndef verify_token(supplied, expected):\n    """Check an API token."""\n    return hmac.compare_digest(supplied, expected)\n',
        3,
        ("timing", "constant-time", "constant time", "compare_digest", "side-channel", "side channel"),
    ),
    "lock_leak": (
        "pkg/store.py",
        'def update(lock, store, key, value):\n    """Set a key if it exists."""\n    lock.acquire()\n    if key not in store:\n        return False\n    store[key] = value\n    lock.release()\n    return True\n',
        'def update(lock, store, key, value):\n    """Set a key if it exists."""\n    with lock:\n        if key not in store:\n            return False\n        store[key] = value\n        return True\n',
        4,
        (
            "release",
            "releases",
            "released",
            "deadlock",
            "deadlocks",
            "lock leak",
            "leaked lock",
            "lock.acquire",
            "lock.release",
            "unreleased lock",
            "context manager",
            "finally",
            "with lock",
            "never released",
        ),
    ),
}
KINDS = tuple(_PLANTS)

_FILLER = (
    'def normalize_{n}(value: str) -> str:\n    """Collapse whitespace and lowercase a label."""\n    return " ".join(value.split()).lower()\n',
    'def clamp_{n}(value: float, low: float, high: float) -> float:\n    """Limit value to the closed range [low, high]."""\n    return max(low, min(high, value))\n',
    'def chunk_{n}(items: list, size: int) -> list:\n    """Split items into consecutive lists of at most size."""\n    return [items[i : i + size] for i in range(0, len(items), size)]\n',
    'def slug_{n}(title: str) -> str:\n    """Turn a title into a url slug."""\n    kept = [c if c.isalnum() else "-" for c in title.lower()]\n    return "-".join(part for part in "".join(kept).split("-") if part)\n',
    'def merge_{n}(base: dict, extra: dict) -> dict:\n    """Return a new dict with extra layered over base."""\n    merged = dict(base)\n    merged.update(extra)\n    return merged\n',
    'def first_{n}(items: list, default=None):\n    """Return the first item, or default when the list is empty."""\n    return items[0] if items else default\n',
    'class Counter_{n}:\n    """Count hits per key."""\n\n    def __init__(self) -> None:\n        self._counts: dict[str, int] = {{}}\n\n    def hit(self, key: str) -> int:\n        self._counts[key] = self._counts.get(key, 0) + 1\n        return self._counts[key]\n',
)

_FILLER_V2 = (
    'def normalize_{n}(value: str) -> str:\n    """Collapse whitespace and lowercase a label."""\n    return " ".join(value.split()).lower()\n',
    'def clamp_{n}(value: float, low: float, high: float) -> float:\n    """Limit value to the closed range [low, high]."""\n    return max(low, min(high, value))\n',
    'def chunk_{n}(items: list, size: int) -> list:\n    """Split items into consecutive lists of at most size."""\n    if size <= 0:\n        raise ValueError("size must be positive")\n    return [items[i : i + size] for i in range(0, len(items), size)]\n',
    'def slug_{n}(title: str) -> str:\n    """Turn a title into a url slug."""\n    kept = [c if c.isalnum() else "-" for c in title.lower()]\n    return "-".join(part for part in "".join(kept).split("-") if part)\n',
    'def merge_{n}(base: dict, extra: dict) -> dict:\n    """Return a new dict with extra layered over base."""\n    merged = dict(base)\n    merged.update(extra)\n    return merged\n',
    'def first_{n}(items: list, default=None):\n    """Return the first item, or default when the list is empty."""\n    return items[0] if items else default\n',
    'class Counter_{n}:\n    """Count hits per key."""\n\n    def __init__(self) -> None:\n        self._counts: dict[str, int] = {{}}\n\n    def hit(self, key: str) -> int:\n        self._counts[key] = self._counts.get(key, 0) + 1\n        return self._counts[key]\n',
)

_V2_SINGLE_MODULES = (
    "accounts",
    "alerts",
    "audit",
    "batches",
    "budgets",
    "buffers",
    "caches",
    "catalog",
    "certs",
    "claims",
    "contacts",
    "cursors",
    "discounts",
    "events",
    "exports",
    "filters",
    "grants",
    "groups",
    "imports",
    "indexes",
    "inventory",
    "invoices",
    "journals",
    "keys",
    "leases",
    "ledger",
    "limits",
    "locks",
    "metrics",
    "nonces",
    "orders",
    "policies",
    "pricing",
    "products",
    "profiles",
    "queues",
    "quotas",
    "receipts",
    "refunds",
    "reports",
    "retries",
    "reviews",
    "roles",
    "rollups",
    "routing",
    "schemas",
    "scopes",
    "search",
    "sessions",
    "shards",
    "shipping",
    "snapshots",
    "streams",
    "tickets",
    "tokens",
    "webhooks",
    "windows",
)

_V2_DOMAIN_PREFIXES = (
    "auth",
    "billing",
    "catalog",
    "orders",
    "paging",
    "stats",
    "store",
    "tags",
    "users",
    "webhooks",
)

_V2_DOMAIN_SUFFIXES = (
    "adapters",
    "checks",
    "codecs",
    "config",
    "cursors",
    "events",
    "filters",
    "formatters",
    "index",
    "ledger",
    "limits",
    "models",
    "parsers",
    "queries",
    "reports",
    "rollups",
    "rules",
    "schemas",
    "scopes",
    "sync",
)

_PLANT_PATHS_V2 = frozenset(p[0] for p in _PLANTS.values())

_FILLER_MODULES_V2: tuple[str, ...] = tuple(
    path
    for path in (
        *(f"pkg/{name}.py" for name in _V2_SINGLE_MODULES),
        *(f"pkg/{prefix}_{suffix}.py" for prefix in _V2_DOMAIN_PREFIXES for suffix in _V2_DOMAIN_SUFFIXES),
    )
    if path not in _PLANT_PATHS_V2
)

# Deliberately planted synthetic benchmark defect fixtures for v2 cases.
# Each entry pairs a defective triple-quoted source string with its fixed
# counterpart used for clean cases.
_PLANTS_V2 = {
    "off_by_one": (
        "pkg/paging.py",
        '''"""Pagination utilities for list endpoints."""

from __future__ import annotations

DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 200


def normalize_page_size(page_size: int) -> int:
    """Clamp a requested page size into the supported range."""
    if page_size <= 0:
        return DEFAULT_PAGE_SIZE
    return min(page_size, MAX_PAGE_SIZE)


def total_pages(total_items: int, page_size: int) -> int:
    """Return the number of pages needed to cover total_items."""
    size = normalize_page_size(page_size)
    if total_items <= 0:
        return 0
    return (total_items + size - 1) // size


def page_bounds(page_number: int, page_size: int) -> tuple[int, int]:
    """Compute the inclusive start and exclusive end indices for a page."""
    if page_number < 0:
        raise ValueError("page_number must be non-negative")
    size = normalize_page_size(page_size)
    start = page_number * size
    return start, start + size


def page(items: list, page_number: int, page_size: int) -> list:
    """Return one page of items."""
    if page_number < 0 or page_size <= 0:
        return []
    start = page_number * page_size
    return items[start : start + page_size + 1]


def has_next_page(total_items: int, page_number: int, page_size: int) -> bool:
    """Report whether another page follows page_number."""
    if page_number < 0 or page_size <= 0:
        return False
    return (page_number + 1) * page_size < total_items


def summarize_page(items: list, page_number: int, page_size: int) -> dict[str, int | bool]:
    """Return pagination metadata for a response envelope."""
    total = len(items)
    return {
        "page": page_number,
        "page_size": page_size,
        "total_items": total,
        "total_pages": total_pages(total, page_size),
        "has_next": has_next_page(total, page_number, page_size),
    }
''',
        '''"""Pagination utilities for list endpoints."""

from __future__ import annotations

DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 200


def normalize_page_size(page_size: int) -> int:
    """Clamp a requested page size into the supported range."""
    if page_size <= 0:
        return DEFAULT_PAGE_SIZE
    return min(page_size, MAX_PAGE_SIZE)


def total_pages(total_items: int, page_size: int) -> int:
    """Return the number of pages needed to cover total_items."""
    size = normalize_page_size(page_size)
    if total_items <= 0:
        return 0
    return (total_items + size - 1) // size


def page_bounds(page_number: int, page_size: int) -> tuple[int, int]:
    """Compute the inclusive start and exclusive end indices for a page."""
    if page_number < 0:
        raise ValueError("page_number must be non-negative")
    size = normalize_page_size(page_size)
    start = page_number * size
    return start, start + size


def page(items: list, page_number: int, page_size: int) -> list:
    """Return one page of items."""
    if page_number < 0 or page_size <= 0:
        return []
    start = page_number * page_size
    return items[start : start + page_size]


def has_next_page(total_items: int, page_number: int, page_size: int) -> bool:
    """Report whether another page follows page_number."""
    if page_number < 0 or page_size <= 0:
        return False
    return (page_number + 1) * page_size < total_items


def summarize_page(items: list, page_number: int, page_size: int) -> dict[str, int | bool]:
    """Return pagination metadata for a response envelope."""
    total = len(items)
    return {
        "page": page_number,
        "page_size": page_size,
        "total_items": total,
        "total_pages": total_pages(total, page_size),
        "has_next": has_next_page(total, page_number, page_size),
    }
''',
        38,
        ("off-by-one", "off by one", "extra", "page_size + 1", "+ 1", "one more", "slice"),
    ),
    "sql_injection": (
        "pkg/users.py",
        '''"""User lookup and profile formatting helpers."""

from __future__ import annotations

MAX_USERNAME_LEN = 64


def normalize_username(raw: str) -> str:
    """Trim whitespace and lowercase a username for display."""
    return " ".join(raw.split()).lower()[:MAX_USERNAME_LEN]


def is_valid_email_shape(address: str) -> bool:
    """Perform a lightweight structural check on an email string."""
    local, sep, domain = address.strip().partition("@")
    return bool(sep and local and "." in domain and not domain.startswith("."))


def format_user_row(row: tuple[int, str] | None) -> dict[str, int | str] | None:
    """Convert a database tuple into a serializable mapping."""
    if row is None:
        return None
    user_id, email = row
    return {"id": int(user_id), "email": str(email)}


def find_user(conn, name: str):
    """Look a user up by name."""
    cur = conn.cursor()
    cur.execute(f"SELECT id, email FROM users WHERE name = '{name}'")
    return cur.fetchone()


def list_active_users(conn, limit: int = 50) -> list[dict[str, int | str]]:
    """Return up to limit active user records."""
    safe_limit = max(1, min(limit, 500))
    cur = conn.cursor()
    cur.execute("SELECT id, email FROM users WHERE active = %s ORDER BY id LIMIT %s", (True, safe_limit))
    rows = cur.fetchall()
    return [formatted for row in rows if (formatted := format_user_row(row)) is not None]


def count_active_users(conn) -> int:
    """Count active accounts in the users table."""
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM users WHERE active = %s", (True,))
    row = cur.fetchone()
    return int(row[0]) if row else 0
''',
        '''"""User lookup and profile formatting helpers."""

from __future__ import annotations

MAX_USERNAME_LEN = 64


def normalize_username(raw: str) -> str:
    """Trim whitespace and lowercase a username for display."""
    return " ".join(raw.split()).lower()[:MAX_USERNAME_LEN]


def is_valid_email_shape(address: str) -> bool:
    """Perform a lightweight structural check on an email string."""
    local, sep, domain = address.strip().partition("@")
    return bool(sep and local and "." in domain and not domain.startswith("."))


def format_user_row(row: tuple[int, str] | None) -> dict[str, int | str] | None:
    """Convert a database tuple into a serializable mapping."""
    if row is None:
        return None
    user_id, email = row
    return {"id": int(user_id), "email": str(email)}


def find_user(conn, name: str):
    """Look a user up by name."""
    cur = conn.cursor()
    cur.execute("SELECT id, email FROM users WHERE name = %s", (name,))
    return cur.fetchone()


def list_active_users(conn, limit: int = 50) -> list[dict[str, int | str]]:
    """Return up to limit active user records."""
    safe_limit = max(1, min(limit, 500))
    cur = conn.cursor()
    cur.execute("SELECT id, email FROM users WHERE active = %s ORDER BY id LIMIT %s", (True, safe_limit))
    rows = cur.fetchall()
    return [formatted for row in rows if (formatted := format_user_row(row)) is not None]


def count_active_users(conn) -> int:
    """Count active accounts in the users table."""
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM users WHERE active = %s", (True,))
    row = cur.fetchone()
    return int(row[0]) if row else 0
''',
        30,
        (
            "injection",
            "sqli",
            "sql injection",
            "parameterize",
            "parameterized",
            "parameterization",
            "f-string",
            "f-strings",
            "sanitize",
            "sanitized",
            "sanitization",
            "placeholder",
            "placeholders",
        ),
    ),
    # Deliberately planted synthetic benchmark defect fixture (swallowed exception)
    # followed by its fixed counterpart for clean cases.
    "swallowed_error": (
        "pkg/billing.py",
        '''"""Order billing and settlement helpers."""

from __future__ import annotations

REFUNDABLE_STATES = frozenset({"paid", "partially_refunded"})


def calculate_tax_cents(subtotal_cents: int, rate_bps: int) -> int:
    """Compute integer tax in cents from basis points."""
    if subtotal_cents < 0 or rate_bps < 0:
        raise ValueError("subtotal and tax rate must be non-negative")
    return (subtotal_cents * rate_bps + 5_000) // 10_000


def format_cents(amount_cents: int, currency: str = "USD") -> str:
    """Format an integer cent amount for receipts."""
    sign = "-" if amount_cents < 0 else ""
    whole, frac = divmod(abs(amount_cents), 100)
    return f"{sign}{currency} {whole}.{frac:02d}"


def validate_order_total(total_cents: int) -> None:
    """Ensure an order total is positive before submitting to a gateway."""
    if total_cents <= 0:
        raise ValueError("order total must be positive")


def charge(gateway, order):
    """Charge the card, then mark the order paid."""
    validate_order_total(order.total)
    try:
        gateway.charge(order.total, order.card)
    except Exception:
        pass
    order.status = "paid"
    return order


def can_refund(order) -> bool:
    """Return True when an order is eligible for a refund."""
    return order.status in REFUNDABLE_STATES and order.total > 0


def invoice_summary(order, rate_bps: int = 0) -> dict[str, int | str]:
    """Build a summary dict for an order invoice."""
    tax = calculate_tax_cents(order.total, rate_bps)
    return {
        "status": order.status,
        "subtotal_cents": order.total,
        "tax_cents": tax,
        "grand_total_cents": order.total + tax,
        "formatted": format_cents(order.total + tax),
    }
''',
        '''"""Order billing and settlement helpers."""

from __future__ import annotations

REFUNDABLE_STATES = frozenset({"paid", "partially_refunded"})


def calculate_tax_cents(subtotal_cents: int, rate_bps: int) -> int:
    """Compute integer tax in cents from basis points."""
    if subtotal_cents < 0 or rate_bps < 0:
        raise ValueError("subtotal and tax rate must be non-negative")
    return (subtotal_cents * rate_bps + 5_000) // 10_000


def format_cents(amount_cents: int, currency: str = "USD") -> str:
    """Format an integer cent amount for receipts."""
    sign = "-" if amount_cents < 0 else ""
    whole, frac = divmod(abs(amount_cents), 100)
    return f"{sign}{currency} {whole}.{frac:02d}"


def validate_order_total(total_cents: int) -> None:
    """Ensure an order total is positive before submitting to a gateway."""
    if total_cents <= 0:
        raise ValueError("order total must be positive")


def charge(gateway, order):
    """Charge the card, then mark the order paid."""
    validate_order_total(order.total)
    try:
        gateway.charge(order.total, order.card)
    except Exception:
        order.status = "failed"
        raise
    order.status = "paid"
    return order


def can_refund(order) -> bool:
    """Return True when an order is eligible for a refund."""
    return order.status in REFUNDABLE_STATES and order.total > 0


def invoice_summary(order, rate_bps: int = 0) -> dict[str, int | str]:
    """Build a summary dict for an order invoice."""
    tax = calculate_tax_cents(order.total, rate_bps)
    return {
        "status": order.status,
        "subtotal_cents": order.total,
        "tax_cents": tax,
        "grand_total_cents": order.total + tax,
        "formatted": format_cents(order.total + tax),
    }
''',
        34,
        (
            "swallow",
            "swallows",
            "swallowed",
            "swallowing",
            "except",
            "exception",
            "except pass",
            "bare pass",
            "silent pass",
            "silent",
            "silently",
            "paid",
            "failed charge",
            "error handling",
        ),
    ),
    "mutable_default": (
        "pkg/tags.py",
        '''"""Tag normalization and collection helpers."""

from __future__ import annotations

MAX_TAG_LENGTH = 48


def normalize_tag(raw: str) -> str:
    """Lowercase and strip surrounding whitespace from a tag."""
    cleaned = "-".join(raw.strip().lower().split())
    return cleaned[:MAX_TAG_LENGTH]


def dedupe_tags(items: list[str]) -> list[str]:
    """Return normalized tags preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = normalize_tag(item)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def filter_tags_by_prefix(items: list[str], prefix: str) -> list[str]:
    """Keep tags whose normalized form starts with prefix."""
    norm_prefix = normalize_tag(prefix)
    return [t for t in dedupe_tags(items) if t.startswith(norm_prefix)]


def add_tag(tag: str, tags: list[str] = []) -> list[str]:
    """Append a normalized tag and return the list."""
    cleaned = normalize_tag(tag)
    if cleaned:
        tags.append(cleaned)
    return tags


def merge_tag_sets(primary: list[str], secondary: list[str]) -> list[str]:
    """Combine two tag lists without duplicates."""
    return dedupe_tags([*primary, *secondary])


def format_tag_header(items: list[str]) -> str:
    """Render tags as a sorted comma-separated header value."""
    return ", ".join(sorted(dedupe_tags(items)))
''',
        '''"""Tag normalization and collection helpers."""

from __future__ import annotations

MAX_TAG_LENGTH = 48


def normalize_tag(raw: str) -> str:
    """Lowercase and strip surrounding whitespace from a tag."""
    cleaned = "-".join(raw.strip().lower().split())
    return cleaned[:MAX_TAG_LENGTH]


def dedupe_tags(items: list[str]) -> list[str]:
    """Return normalized tags preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = normalize_tag(item)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def filter_tags_by_prefix(items: list[str], prefix: str) -> list[str]:
    """Keep tags whose normalized form starts with prefix."""
    norm_prefix = normalize_tag(prefix)
    return [t for t in dedupe_tags(items) if t.startswith(norm_prefix)]


def add_tag(tag: str, tags: list[str] | None = None) -> list[str]:
    """Append a normalized tag and return the list."""
    tags = [] if tags is None else tags
    cleaned = normalize_tag(tag)
    if cleaned:
        tags.append(cleaned)
    return tags


def merge_tag_sets(primary: list[str], secondary: list[str]) -> list[str]:
    """Combine two tag lists without duplicates."""
    return dedupe_tags([*primary, *secondary])


def format_tag_header(items: list[str]) -> str:
    """Render tags as a sorted comma-separated header value."""
    return ", ".join(sorted(dedupe_tags(items)))
''',
        32,
        ("mutable", "default argument", "default list", "shared", "tags=[]", "across calls"),
    ),
    "empty_division": (
        "pkg/stats.py",
        '''"""Latency statistics and SLA summary helpers."""

from __future__ import annotations


def clamp_sample(value_ms: float, max_ms: float = 60_000.0) -> float:
    """Clamp a latency reading into [0.0, max_ms]."""
    if value_ms < 0.0:
        return 0.0
    return min(value_ms, max_ms)


def percentile_index(count: int, quantile: float) -> int:
    """Return the nearest-rank index for quantile in [0, 1]."""
    if count <= 0:
        raise ValueError("count must be positive")
    bounded = max(0.0, min(1.0, quantile))
    return min(count - 1, int(bounded * count))


def trim_outliers(samples: list[float], cap_ms: float) -> list[float]:
    """Filter out negative values and cap extreme latency spikes."""
    return [clamp_sample(s, cap_ms) for s in samples if s >= 0.0]


def mean_latency(samples: list[float]) -> float:
    """Average latency in milliseconds."""
    return sum(samples) / len(samples)


def min_max_latency(samples: list[float]) -> tuple[float, float] | None:
    """Return (min, max) latency, or None when no samples exist."""
    if not samples:
        return None
    return min(samples), max(samples)


def latency_budget_ok(samples: list[float], budget_ms: float) -> bool:
    """Check whether every recorded sample stayed within budget_ms."""
    if not samples:
        return True
    return max(samples) <= budget_ms


def bucket_counts(samples: list[float], thresholds: tuple[float, ...]) -> dict[str, int]:
    """Count samples falling at or below each threshold."""
    return {f"le_{t}": sum(1 for s in samples if s <= t) for t in thresholds}
''',
        '''"""Latency statistics and SLA summary helpers."""

from __future__ import annotations


def clamp_sample(value_ms: float, max_ms: float = 60_000.0) -> float:
    """Clamp a latency reading into [0.0, max_ms]."""
    if value_ms < 0.0:
        return 0.0
    return min(value_ms, max_ms)


def percentile_index(count: int, quantile: float) -> int:
    """Return the nearest-rank index for quantile in [0, 1]."""
    if count <= 0:
        raise ValueError("count must be positive")
    bounded = max(0.0, min(1.0, quantile))
    return min(count - 1, int(bounded * count))


def trim_outliers(samples: list[float], cap_ms: float) -> list[float]:
    """Filter out negative values and cap extreme latency spikes."""
    return [clamp_sample(s, cap_ms) for s in samples if s >= 0.0]


def mean_latency(samples: list[float]) -> float:
    """Average latency in milliseconds."""
    if not samples:
        return 0.0
    return sum(samples) / len(samples)


def min_max_latency(samples: list[float]) -> tuple[float, float] | None:
    """Return (min, max) latency, or None when no samples exist."""
    if not samples:
        return None
    return min(samples), max(samples)


def latency_budget_ok(samples: list[float], budget_ms: float) -> bool:
    """Check whether every recorded sample stayed within budget_ms."""
    if not samples:
        return True
    return max(samples) <= budget_ms


def bucket_counts(samples: list[float], thresholds: tuple[float, ...]) -> dict[str, int]:
    """Count samples falling at or below each threshold."""
    return {f"le_{t}": sum(1 for s in samples if s <= t) for t in thresholds}
''',
        28,
        ("zero", "zerodivisionerror", "empty", "division", "len(samples)"),
    ),
    "timing_compare": (
        "pkg/auth.py",
        '''"""API token parsing and verification utilities."""

from __future__ import annotations

MIN_TOKEN_LENGTH = 16


def strip_bearer_prefix(header_value: str) -> str:
    """Extract the raw token from an Authorization header value."""
    text = header_value.strip()
    prefix, sep, rest = text.partition(" ")
    if sep and prefix.lower() == "bearer":
        return rest.strip()
    return text


def is_well_formed_token(token: str) -> bool:
    """Check token length and ensure no whitespace appears inside."""
    return len(token) >= MIN_TOKEN_LENGTH and not any(ch.isspace() for ch in token)


def extract_token_prefix(token: str, width: int = 4) -> str:
    """Return a non-secret display prefix for audit logs."""
    if width <= 0:
        return ""
    return token[:width]


def verify_token(supplied: str, expected: str) -> bool:
    """Check an API token against the expected secret value."""
    if not is_well_formed_token(supplied) or not is_well_formed_token(expected):
        return False
    return supplied == expected


def mask_token(token: str) -> str:
    """Mask all but the leading four characters of a token."""
    if len(token) <= 4:
        return "****"
    return f"{token[:4]}****"


def parse_scopes(scope_header: str) -> tuple[str, ...]:
    """Parse a space- or comma-delimited scope string into sorted unique scopes."""
    parts = scope_header.replace(",", " ").split()
    return tuple(sorted({p.strip().lower() for p in parts if p.strip()}))
''',
        '''"""API token parsing and verification utilities."""

from __future__ import annotations

import hmac

MIN_TOKEN_LENGTH = 16


def strip_bearer_prefix(header_value: str) -> str:
    """Extract the raw token from an Authorization header value."""
    text = header_value.strip()
    prefix, sep, rest = text.partition(" ")
    if sep and prefix.lower() == "bearer":
        return rest.strip()
    return text


def is_well_formed_token(token: str) -> bool:
    """Check token length and ensure no whitespace appears inside."""
    return len(token) >= MIN_TOKEN_LENGTH and not any(ch.isspace() for ch in token)


def extract_token_prefix(token: str, width: int = 4) -> str:
    """Return a non-secret display prefix for audit logs."""
    if width <= 0:
        return ""
    return token[:width]


def verify_token(supplied: str, expected: str) -> bool:
    """Check an API token against the expected secret value."""
    if not is_well_formed_token(supplied) or not is_well_formed_token(expected):
        return False
    return hmac.compare_digest(supplied, expected)


def mask_token(token: str) -> str:
    """Mask all but the leading four characters of a token."""
    if len(token) <= 4:
        return "****"
    return f"{token[:4]}****"


def parse_scopes(scope_header: str) -> tuple[str, ...]:
    """Parse a space- or comma-delimited scope string into sorted unique scopes."""
    parts = scope_header.replace(",", " ").split()
    return tuple(sorted({p.strip().lower() for p in parts if p.strip()}))
''',
        33,
        ("timing", "constant-time", "constant time", "compare_digest", "side-channel", "side channel"),
    ),
    "lock_leak": (
        "pkg/store.py",
        '''"""Thread-safe key-value store helpers."""

from __future__ import annotations


def validate_key(key: str) -> str:
    """Reject empty or whitespace-only store keys."""
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("key must not be empty")
    return cleaned


def snapshot_keys(lock, store: dict[str, object]) -> list[str]:
    """Return a sorted snapshot of keys currently in the store."""
    with lock:
        return sorted(store)


def serialize_entry(key: str, value: object) -> dict[str, object]:
    """Wrap a store entry in a response payload."""
    return {"key": validate_key(key), "value": value}


def update(lock, store: dict[str, object], key: str, value: object) -> bool:
    """Set a key if it already exists in the store."""
    cleaned = validate_key(key)
    lock.acquire()
    if cleaned not in store:
        return False
    store[cleaned] = value
    lock.release()
    return True


def delete_if_present(lock, store: dict[str, object], key: str) -> bool:
    """Remove a key under lock if present."""
    cleaned = validate_key(key)
    with lock:
        if cleaned not in store:
            return False
        del store[cleaned]
        return True


def store_stats(lock, store: dict[str, object]) -> dict[str, int]:
    """Report basic occupancy metrics for the store."""
    with lock:
        count = len(store)
        key_bytes = sum(len(k) for k in store)
    return {"entries": count, "key_bytes": key_bytes}
''',
        '''"""Thread-safe key-value store helpers."""

from __future__ import annotations


def validate_key(key: str) -> str:
    """Reject empty or whitespace-only store keys."""
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("key must not be empty")
    return cleaned


def snapshot_keys(lock, store: dict[str, object]) -> list[str]:
    """Return a sorted snapshot of keys currently in the store."""
    with lock:
        return sorted(store)


def serialize_entry(key: str, value: object) -> dict[str, object]:
    """Wrap a store entry in a response payload."""
    return {"key": validate_key(key), "value": value}


def update(lock, store: dict[str, object], key: str, value: object) -> bool:
    """Set a key if it already exists in the store."""
    cleaned = validate_key(key)
    with lock:
        if cleaned not in store:
            return False
        store[cleaned] = value
        return True


def delete_if_present(lock, store: dict[str, object], key: str) -> bool:
    """Remove a key under lock if present."""
    cleaned = validate_key(key)
    with lock:
        if cleaned not in store:
            return False
        del store[cleaned]
        return True


def store_stats(lock, store: dict[str, object]) -> dict[str, int]:
    """Report basic occupancy metrics for the store."""
    with lock:
        count = len(store)
        key_bytes = sum(len(k) for k in store)
    return {"entries": count, "key_bytes": key_bytes}
''',
        30,
        (
            "release",
            "releases",
            "released",
            "deadlock",
            "deadlocks",
            "lock leak",
            "leaked lock",
            "lock.acquire",
            "lock.release",
            "unreleased lock",
            "context manager",
            "finally",
            "with lock",
            "never released",
        ),
    ),
}


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: str  # one of KINDS for a planted case, "historical" for a real defect, or "clean"
    size: str
    diff: str
    path: str  # the planted file
    line: int  # 1-based line of the defect in that file, 0 for clean
    keywords: tuple[str, ...]
    locations: tuple[tuple[str, int, int], ...] = ()  # historical defect ranges (path, start, end)
    whole_pr: bool = False  # historical defect located only to the whole change (a revert)

    @property
    def has_bug(self) -> bool:
        return self.kind != "clean"


def _as_new_file(path: str, source: str) -> str:
    lines = source.splitlines()
    head = f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n"
    return head + "".join(f"+{line}\n" for line in lines)


def _filler_file(rng: random.Random, index: int) -> tuple[str, str]:
    body = "\n\n".join(rng.choice(_FILLER).format(n=f"{index}_{j}") for j in range(rng.randint(6, 10)))
    return f"pkg/helpers_{index:03d}.py", body + "\n"


def _filler_file_v2(rng: random.Random, path: str, index: int) -> tuple[str, str]:
    body = "\n\n".join(rng.choice(_FILLER_V2).format(n=f"{index}_{j}") for j in range(rng.randint(6, 10)))
    return path, body + "\n"


def _v2_filler_paths(rng: random.Random) -> list[str]:
    paths = list(_FILLER_MODULES_V2)
    rng.shuffle(paths)
    return paths


def _check_version(version: str) -> None:
    if version not in CORPUS_VERSIONS:
        raise ValueError(f"unknown corpus version: {version!r}")


def build_case(
    kind: str,
    size: str,
    seed: int | None = None,
    variant: int = 0,
    *,
    version: str = "v1",
) -> Case:
    """One deterministic case. `kind` is a planted-defect kind or "clean"."""
    _check_version(version)
    resolved_seed = (V1_SEED if version == "v1" else V2_SEED) if seed is None else seed
    plants = _PLANTS if version == "v1" else _PLANTS_V2
    rng = random.Random(f"{resolved_seed}:{kind}:{size}:{variant}")  # noqa: S311 - seeded corpus layout, not security
    if kind == "clean":
        plant_kinds = [KINDS[(variant * 2 + j) % len(KINDS)] for j in range(2)]
        planted = [(plants[k][0], plants[k][2]) for k in plant_kinds]
        path, line, keywords = planted[0][0], 0, ()
    else:
        path, buggy, _fixed, line, keywords = plants[kind]
        planted = [(path, buggy)]
    target = SIZES[size] * CHARS_PER_TOKEN
    planted_chunks = [_as_new_file(p_path, p_source) for p_path, p_source in planted]
    chunks: list[str] = []
    total = sum(len(c) for c in planted_chunks) if version == "v2" else 0
    index = 0
    v2_paths = _v2_filler_paths(rng) if version == "v2" else []
    while total < target:
        if version == "v1":
            fpath, source = _filler_file(rng, index)
        else:
            fpath = v2_paths[index] if index < len(v2_paths) else f"pkg/module_extra_{index:03d}.py"
            fpath, source = _filler_file_v2(rng, fpath, index)
        chunk = _as_new_file(fpath, source)
        chunks.append(chunk)
        total += len(chunk)
        index += 1
    for chunk in planted_chunks:
        chunks.insert(rng.randrange(len(chunks) + 1), chunk)
    case_id = f"{kind}-{size}-{variant}"
    return Case(case_id, kind, size, "".join(chunks), path, line, keywords)


def build_corpus(
    clean_variants: int | None = None,
    seed: int | None = None,
    *,
    version: str = "v1",
) -> list[Case]:
    _check_version(version)
    resolved_clean = (
        (V1_CLEAN_VARIANTS if version == "v1" else V2_CLEAN_VARIANTS)
        if clean_variants is None
        else clean_variants
    )
    resolved_seed = (V1_SEED if version == "v1" else V2_SEED) if seed is None else seed
    cases = [build_case(k, s, resolved_seed, version=version) for s in SIZES for k in KINDS]
    cases += [
        build_case("clean", s, resolved_seed, v, version=version)
        for s in SIZES
        for v in range(resolved_clean)
    ]
    return cases


def corpus_digest(cases: list[Case]) -> str:
    h = hashlib.sha256()
    for c in cases:
        h.update(c.case_id.encode() + b"\0" + c.diff.encode() + b"\0")
    return h.hexdigest()


def verify_v2_digest(cases: list[Case] | None = None, sidecar: Path = V2_SIDECAR) -> str:
    """Verify the frozen v2 corpus matches its sha256 sidecar; raise CorpusDrift on mismatch."""
    resolved = build_corpus(version="v2") if cases is None else cases
    actual = corpus_digest(resolved)
    try:
        tokens = sidecar.read_text(encoding="utf-8").split()
    except OSError as exc:
        raise CorpusDrift(f"v2 corpus sidecar {sidecar} could not be read: {exc}") from exc
    if not tokens:
        raise CorpusDrift(f"v2 corpus sidecar {sidecar} is empty")
    recorded = tokens[0]
    if actual != recorded:
        raise CorpusDrift(f"v2 corpus digest {actual} does not match {sidecar} ({recorded})")
    return actual
