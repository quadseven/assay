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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import rq_plants_v2

CHARS_PER_TOKEN = 3.6
SIZES = {"10k": 10_000, "40k": 40_000}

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


def build_case(kind: str, size: str, seed: int = 20261008, variant: int = 0) -> Case:
    """One deterministic case. `kind` is a planted-defect kind or "clean"."""
    rng = random.Random(f"{seed}:{kind}:{size}:{variant}")  # noqa: S311 - seeded corpus layout, not security
    if kind == "clean":
        plant_kinds = [KINDS[(variant * 2 + j) % len(KINDS)] for j in range(2)]
        planted = [(_PLANTS[k][0], _PLANTS[k][2]) for k in plant_kinds]
        path, line, keywords = planted[0][0], 0, ()
    else:
        path, buggy, _fixed, line, keywords = _PLANTS[kind]
        planted = [(path, buggy)]
    target = SIZES[size] * CHARS_PER_TOKEN
    chunks: list[str] = []
    total, index = 0, 0
    while total < target:
        fpath, source = _filler_file(rng, index)
        chunk = _as_new_file(fpath, source)
        chunks.append(chunk)
        total += len(chunk)
        index += 1
    for p_path, p_source in planted:
        chunks.insert(rng.randrange(len(chunks) + 1), _as_new_file(p_path, p_source))
    case_id = f"{kind}-{size}-{variant}"
    return Case(case_id, kind, size, "".join(chunks), path, line, keywords)


def build_corpus(clean_variants: int = 3, seed: int = 20261008) -> list[Case]:
    cases = [build_case(k, s, seed) for s in SIZES for k in KINDS]
    cases += [build_case("clean", s, seed, v) for s in SIZES for v in range(clean_variants)]
    return cases


def corpus_digest(cases: list[Case]) -> str:
    h = hashlib.sha256()
    for c in cases:
        h.update(c.case_id.encode() + b"\0" + c.diff.encode() + b"\0")
    return h.hexdigest()


T = TypeVar("T")
V2_SEED = 20261215
DEFAULT_CLEAN_VARIANTS_V2 = 10

_V2_QUALIFIERS = ("", "batch", "sync", "audit", "ops", "core", "rules", "views")
_V2_DOMAINS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "billing",
        ("ledger", "invoices", "proration", "discounts"),
        (
            'def prorate_cents(amount_cents: int, active_days: int, period_days: int) -> int:\n    """Prorate an integer cent amount across a billing period."""\n    if period_days <= 0:\n        raise ValueError("period_days must be positive")\n    clamped = max(0, min(active_days, period_days))\n    return (amount_cents * clamped) // period_days\n',
            'def summarize_ledger(entries: list[tuple[str, int]]) -> dict[str, int]:\n    """Accumulate signed cent amounts by ledger account code."""\n    totals: dict[str, int] = {}\n    for account, delta in entries:\n        totals[account] = totals.get(account, 0) + delta\n    return totals\n',
            'def apply_volume_discount(subtotal_cents: int, rate_bps: int) -> int:\n    """Apply a basis-point discount bounded to [0, 10000]."""\n    if not 0 <= rate_bps <= 10_000:\n        raise ValueError("rate_bps out of range")\n    return subtotal_cents - (subtotal_cents * rate_bps) // 10_000\n',
            'def format_invoice_line(sku: str, quantity: int, unit_cents: int) -> str:\n    """Render a deterministic invoice line summary."""\n    if quantity < 0:\n        raise ValueError("quantity must be non-negative")\n    return f"{sku.strip().upper()} x{quantity} = {quantity * unit_cents}"\n',
            'def split_installments(total_cents: int, count: int) -> list[int]:\n    """Split total_cents into count balanced installments."""\n    if count <= 0:\n        raise ValueError("count must be positive")\n    base, rem = divmod(total_cents, count)\n    return [base + (1 if idx < rem else 0) for idx in range(count)]\n',
        ),
    ),
    (
        "inventory",
        ("stock", "allocations", "warehouse", "replenish"),
        (
            'def available_units(on_hand: int, reserved: int) -> int:\n    """Return non-negative units available for new orders."""\n    return max(0, on_hand - reserved)\n',
            'def allocate_lots(lots: list[tuple[str, int]], requested: int) -> list[tuple[str, int]]:\n    """Allocate requested units across lots in FIFO order."""\n    if requested < 0:\n        raise ValueError("requested must be non-negative")\n    picked: list[tuple[str, int]] = []\n    remaining = requested\n    for lot_id, qty in lots:\n        if remaining == 0:\n            break\n        take = min(max(0, qty), remaining)\n        if take > 0:\n            picked.append((lot_id, take))\n            remaining -= take\n    return picked\n',
            'def reorder_deficit(on_hand: int, safety_stock: int, incoming: int) -> int:\n    """Compute units needed to reach the safety stock floor."""\n    return max(0, safety_stock - (on_hand + incoming))\n',
            'def merge_bin_counts(primary: dict[str, int], secondary: dict[str, int]) -> dict[str, int]:\n    """Combine two warehouse bin count maps without mutating inputs."""\n    merged = dict(primary)\n    for bin_id, count in secondary.items():\n        merged[bin_id] = merged.get(bin_id, 0) + count\n    return merged\n',
            'def normalize_sku(raw: str) -> str:\n    """Normalize a catalog SKU for case-insensitive lookup."""\n    return "-".join(raw.strip().upper().split())\n',
        ),
    ),
    (
        "webhooks",
        ("dispatch", "signing", "retry", "endpoints"),
        (
            'def compute_backoff_seconds(attempt: int, base_seconds: float, cap_seconds: float) -> float:\n    """Compute capped exponential backoff for webhook retries."""\n    if attempt < 0 or base_seconds <= 0 or cap_seconds <= 0:\n        raise ValueError("invalid backoff parameters")\n    return min(cap_seconds, base_seconds * (2**attempt))\n',
            'def parse_signature_header(header: str) -> dict[str, str]:\n    """Parse comma-separated key=value signature directives."""\n    parsed: dict[str, str] = {}\n    for part in header.split(","):\n        key, sep, value = part.strip().partition("=")\n        if sep and key:\n            parsed[key.strip()] = value.strip()\n    return parsed\n',
            'def filter_subscribed_events(events: list[str], allowed: set[str]) -> list[str]:\n    """Keep subscribed event names in original delivery order."""\n    return [name for name in events if name in allowed]\n',
            'def redact_delivery_headers(headers: dict[str, str], hidden: set[str]) -> dict[str, str]:\n    """Return a copy of headers with sensitive keys masked."""\n    masked = {name.lower() for name in hidden}\n    return {k: "[redacted]" if k.lower() in masked else v for k, v in headers.items()}\n',
            'def should_retry_status(status_code: int) -> bool:\n    """Return True for rate-limit and 5xx delivery responses."""\n    return status_code == 429 or 500 <= status_code < 600\n',
        ),
    ),
    (
        "permissions",
        ("policy", "grants", "scopes", "roles"),
        (
            'def effective_scopes(role_scopes: dict[str, set[str]], assigned_roles: list[str]) -> set[str]:\n    """Resolve the union of scopes granted by assigned roles."""\n    resolved: set[str] = set()\n    for role in assigned_roles:\n        resolved.update(role_scopes.get(role, ()))\n    return resolved\n',
            'def is_action_permitted(granted: set[str], required: set[str]) -> bool:\n    """Return True when every required scope is granted."""\n    return required.issubset(granted)\n',
            'def narrow_grants(granted: set[str], ceiling: set[str]) -> set[str]:\n    """Intersect granted scopes with a maximum ceiling set."""\n    return granted & ceiling\n',
            'def format_audit_subject(tenant: str, actor: str) -> str:\n    """Format a canonical tenant:actor identifier for audit logs."""\n    return f"{tenant.strip().lower()}:{actor.strip().lower()}"\n',
            'def partition_principals(principals: list[str], batch_size: int) -> list[list[str]]:\n    """Split principals into non-empty batches of at most batch_size."""\n    if batch_size <= 0:\n        raise ValueError("batch_size must be positive")\n    return [principals[i : i + batch_size] for i in range(0, len(principals), batch_size)]\n',
        ),
    ),
    (
        "scheduling",
        ("windows", "calendar", "slots", "shifts"),
        (
            'def merge_time_windows(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    """Sort and merge overlapping [start, end] minute intervals."""\n    if not windows:\n        return []\n    merged: list[tuple[int, int]] = []\n    for start, end in sorted(windows):\n        if not merged or start > merged[-1][1]:\n            merged.append((start, end))\n        else:\n            merged[-1] = (merged[-1][0], max(merged[-1][1], end))\n    return merged\n',
            'def window_duration_minutes(start_min: int, end_min: int) -> int:\n    """Return duration in minutes for a valid [start, end] window."""\n    if end_min < start_min:\n        raise ValueError("end_min must not precede start_min")\n    return end_min - start_min\n',
            'def next_aligned_slot(minute: int, step: int) -> int:\n    """Round a minute offset up to the next step boundary."""\n    if step <= 0:\n        raise ValueError("step must be positive")\n    rem = minute % step\n    return minute if rem == 0 else minute + (step - rem)\n',
            'def count_overlapping_shifts(shifts: list[tuple[int, int]], point: int) -> int:\n    """Count shifts active at a given minute point."""\n    return sum(1 for start, end in shifts if start <= point < end)\n',
            'def slice_schedule(entries: list[str], page_limit: int) -> list[list[str]]:\n    """Paginate schedule entries into slices of at most page_limit."""\n    if page_limit <= 0:\n        raise ValueError("page_limit must be positive")\n    return [entries[i : i + page_limit] for i in range(0, len(entries), page_limit)]\n',
        ),
    ),
)


def _chunk_v2(items: Sequence[T], size: int) -> list[list[T]]:
    """Split items into consecutive lists of at most size; fail loudly on size <= 0."""
    if isinstance(size, bool) or size <= 0:
        raise ValueError("size must be a positive integer")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _v2_module_path(domain: str, stems: tuple[str, ...], cycle: int) -> str:
    stem = stems[cycle % len(stems)]
    qual_idx = cycle // len(stems)
    if qual_idx == 0:
        filename = f"{stem}.py"
    elif qual_idx < len(_V2_QUALIFIERS):
        filename = f"{stem}_{_V2_QUALIFIERS[qual_idx]}.py"
    else:
        filename = f"{stem}_{qual_idx}.py"
    return f"services/{domain}/{filename}"


def build_filler_module_v2(rng: random.Random, index: int) -> tuple[str, str]:
    """Build one deterministic, domain-matched, syntactically valid v2 Python module."""
    if isinstance(index, bool) or index < 0:
        raise ValueError("index must be a non-negative integer")
    domain, stems, templates = _V2_DOMAINS[index % len(_V2_DOMAINS)]
    path = _v2_module_path(domain, stems, index // len(_V2_DOMAINS))
    chosen = list(rng.sample(templates, k=rng.randint(4, len(templates))))
    limit = rng.choice((25, 50, 100, 200))
    header = f'"""Domain utilities for {domain} ({path})."""\n\nDEFAULT_BATCH_LIMIT = {limit}\n\n\n'
    return path, header + "\n\n".join(chosen)


def build_clean_case_v2(size: str, seed: int = V2_SEED, variant: int = 0) -> Case:
    """Build one deterministic v2 clean diff scaled to the requested target size."""
    if size not in SIZES:
        raise ValueError(f"unknown size: {size!r}")
    if isinstance(variant, bool) or variant < 0:
        raise ValueError("variant must be a non-negative integer")
    rng = random.Random(f"v2:{seed}:clean:{size}:{variant}")  # noqa: S311 - seeded corpus layout, not security
    target = SIZES[size] * CHARS_PER_TOKEN
    chunks: list[str] = []
    paths: list[str] = []
    total, index = 0, 0
    while total < target:
        fpath, source = build_filler_module_v2(rng, index)
        chunk = _as_new_file(fpath, source)
        chunks.append(chunk)
        paths.append(fpath)
        total += len(chunk)
        index += 1
    order = list(range(len(chunks)))
    rng.shuffle(order)
    ordered_chunks = [chunks[i] for i in order]
    primary_path = paths[order[0]]
    return Case(f"v2-clean-{size}-{variant:02d}", "clean", size, "".join(ordered_chunks), primary_path, 0, ())


def build_clean_items_v2(
    clean_variants: int = DEFAULT_CLEAN_VARIANTS_V2,
    seed: int = V2_SEED,
    sizes: tuple[str, ...] = tuple(SIZES),
) -> list[Case]:
    """Build deterministic v2 clean-variant diffs for every requested size."""
    if isinstance(clean_variants, bool) or clean_variants <= 0:
        raise ValueError("clean_variants must be a positive integer")
    return [build_clean_case_v2(size, seed=seed, variant=v) for size in sizes for v in range(clean_variants)]


CORPUS_V2_DIGEST_PATH = Path(__file__).resolve().parent / "corpus_v2.sha256"


class CorpusDrift(RuntimeError):
    """Generated v2 corpus no longer matches the recorded sha256 sidecar."""


def _build_planted_case_v2(plant: rq_plants_v2.Plant, size: str, seed: int = V2_SEED) -> Case:
    """Build one deterministic v2 planted-defect diff scaled to the requested target size."""
    if size not in SIZES:
        raise ValueError(f"unknown size: {size!r}")
    rng = random.Random(f"v2:{seed}:{plant.kind}:{size}")  # noqa: S311 - seeded corpus layout, not security
    plant_chunk = _as_new_file(plant.path, plant.source)
    target = SIZES[size] * CHARS_PER_TOKEN
    chunks = [plant_chunk]
    total, index = len(plant_chunk), 0
    while total < target:
        fpath, source = build_filler_module_v2(rng, index)
        chunk = _as_new_file(fpath, source)
        chunks.append(chunk)
        total += len(chunk)
        index += 1
    rng.shuffle(chunks)
    return Case(
        f"v2-{plant.kind}-{size}", plant.kind, size, "".join(chunks), plant.path, plant.line, plant.keywords
    )


def build_corpus_v2(
    clean_variants: int = DEFAULT_CLEAN_VARIANTS_V2,
    seed: int = V2_SEED,
    sizes: tuple[str, ...] = tuple(SIZES),
) -> list[Case]:
    """Build the deterministic v2 synthetic corpus of planted-defect and clean diffs."""
    if not sizes:
        raise ValueError("sizes must not be empty")
    plants = rq_plants_v2.load_plants_v2()
    planted = [_build_planted_case_v2(plant, size, seed=seed) for size in sizes for plant in plants]
    clean = build_clean_items_v2(clean_variants=clean_variants, seed=seed, sizes=sizes)
    return planted + clean


def verify_v2_digest(
    cases: Sequence[Case] | None = None,
    *,
    sidecar_path: Path = CORPUS_V2_DIGEST_PATH,
) -> str:
    """Verify the v2 corpus sha256 digest against the frozen sidecar file."""
    try:
        raw = sidecar_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorpusDrift(f"cannot read v2 corpus digest sidecar {sidecar_path}: {exc}") from exc
    tokens = raw.split()
    if not tokens:
        raise CorpusDrift(f"empty v2 corpus digest sidecar: {sidecar_path}")
    expected = tokens[0]
    resolved = build_corpus_v2() if cases is None else list(cases)
    actual = corpus_digest(resolved)
    if actual != expected:
        raise CorpusDrift(f"v2 corpus digest mismatch: expected {expected}, got {actual}")
    return actual
