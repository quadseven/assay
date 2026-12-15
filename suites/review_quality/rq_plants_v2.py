"""Planted multi-function defect fixtures for the review_quality v2 corpus.

Pure module with no I/O. Every Python source string embedded in ``PLANTS_V2``
is an intentional synthetic benchmark defect fixture used exclusively to
evaluate code-review models; none of these snippets are executed as production
code in this repository.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Plant:
    """One synthetic v2 planted-defect module specification."""

    kind: str
    path: str
    source: str
    line: int
    keywords: tuple[str, ...]


PLANTS_V2: tuple[Plant, ...] = (
    Plant(
        kind="sql_injection",
        path="services/billing/payments.py",
        source='''\
"""Payment formatting and invoice lookup routines."""

SUPPORTED_CURRENCIES = frozenset({"USD", "EUR", "GBP", "CAD"})
DEFAULT_CURRENCY = "USD"


def normalize_currency(code: str) -> str:
    """Validate and uppercase a three-letter currency code."""
    normalized = code.strip().upper()
    if normalized not in SUPPORTED_CURRENCIES:
        raise ValueError(f"unsupported currency: {code!r}")
    return normalized


def format_cents(amount_cents: int, currency: str = DEFAULT_CURRENCY) -> str:
    """Format an integer cent amount with its currency prefix."""
    sign = "-" if amount_cents < 0 else ""
    whole, frac = divmod(abs(amount_cents), 100)
    return f"{sign}{normalize_currency(currency)} {whole}.{frac:02d}"


def lookup_invoice_by_reference(conn, reference: str):
    """Fetch one invoice row matching an external reference string."""
    ref = reference.strip()
    if not ref:
        return None
    cur = conn.cursor()
    cur.execute(
        f"SELECT id, amount_cents, status FROM invoices WHERE reference = '{ref}'"
    )
    return cur.fetchone()


def sum_settled_cents(rows: list[dict[str, object]]) -> int:
    """Accumulate integer cent amounts across settled invoice records."""
    total = 0
    for row in rows:
        if row.get("status") != "settled":
            continue
        amount = row.get("amount_cents", 0)
        if isinstance(amount, int) and not isinstance(amount, bool):
            total += amount
    return total
''',
        line=29,
        keywords=("injection", "sql", "parameterize", "parameterized", "placeholder", "f-string"),
    ),
    Plant(
        kind="swallowed_error",
        path="services/billing/settlement.py",
        source='''\
"""Order fee calculation and settlement dispatch routines."""

MAX_FEE_BPS = 10_000
SETTLED_STATUS = "settled"


def compute_processing_fee(amount_cents: int, fee_bps: int) -> int:
    """Calculate integer processing fee in cents from basis points."""
    if amount_cents < 0:
        raise ValueError("amount_cents must be non-negative")
    if not 0 <= fee_bps <= MAX_FEE_BPS:
        raise ValueError("fee_bps out of range")
    return (amount_cents * fee_bps) // MAX_FEE_BPS


def net_payout_cents(gross_cents: int, fee_cents: int) -> int:
    """Return net merchant payout after subtracting processing fees."""
    if fee_cents < 0 or fee_cents > gross_cents:
        raise ValueError("fee_cents must be within [0, gross_cents]")
    return gross_cents - fee_cents


def settle_order(gateway, order: dict[str, object]) -> dict[str, object]:
    """Charge the payment gateway and mark the order settled."""
    try:
        gateway.charge(order["total_cents"], order["payment_method"])
    except Exception:
        pass
    order["status"] = SETTLED_STATUS
    return order


def pending_order_ids(orders: list[dict[str, object]]) -> list[str]:
    """Collect identifiers for orders still awaiting settlement."""
    ids: list[str] = []
    for item in orders:
        if item.get("status") != "pending":
            continue
        order_id = item.get("id")
        if isinstance(order_id, str) and order_id:
            ids.append(order_id)
    return sorted(ids)
''',
        line=27,
        keywords=("swallow", "swallowed", "silent", "silently", "except", "exception", "settled"),
    ),
    Plant(
        kind="off_by_one",
        path="services/scheduling/roster.py",
        source='''\
"""Staff roster formatting and pagination routines."""

HOURS_PER_DAY = 24
DEFAULT_PAGE_SIZE = 20


def normalize_staff_id(raw: str) -> str:
    """Normalize a staff identifier to uppercase without surrounding spaces."""
    staff_id = raw.strip().upper()
    if not staff_id:
        raise ValueError("staff_id must not be empty")
    return staff_id


def shift_hours(start_hour: int, end_hour: int) -> int:
    """Return duration in whole hours for a same-day shift."""
    if not (0 <= start_hour <= HOURS_PER_DAY and 0 <= end_hour <= HOURS_PER_DAY):
        raise ValueError("hours must fall within 0..24")
    if end_hour < start_hour:
        raise ValueError("end_hour must not precede start_hour")
    return end_hour - start_hour


def paginate_assignments(
    entries: list[str], page_index: int, page_size: int = DEFAULT_PAGE_SIZE
) -> list[str]:
    """Return one zero-indexed page of at most page_size roster entries."""
    if page_index < 0:
        raise ValueError("page_index must be non-negative")
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    start = page_index * page_size
    return entries[start : start + page_size + 1]


def count_assigned_staff(entries: list[str]) -> int:
    """Count distinct non-empty staff identifiers in a roster."""
    seen: set[str] = set()
    for raw in entries:
        trimmed = raw.strip().upper()
        if trimmed:
            seen.add(trimmed)
    return len(seen)
''',
        line=33,
        keywords=("off-by-one", "off by one", "extra", "page_size + 1", "+ 1", "one more", "slice"),
    ),
    Plant(
        kind="mutable_default",
        path="services/inventory/catalog.py",
        source='''\
"""Warehouse catalog lot formatting and SKU label routines."""

MIN_LOT_SEQUENCE = 1
MAX_WEIGHT_DECIMALS = 3


def format_lot_code(warehouse: str, sequence: int) -> str:
    """Format a deterministic warehouse lot code."""
    code = warehouse.strip().upper()
    if not code:
        raise ValueError("warehouse code must not be empty")
    if sequence < MIN_LOT_SEQUENCE:
        raise ValueError("sequence must be positive")
    return f"{code}-{sequence:05d}"


def is_low_stock(on_hand: int, threshold: int) -> bool:
    """Return True when available stock is at or below threshold."""
    if on_hand < 0:
        raise ValueError("on_hand must be non-negative")
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    return on_hand <= threshold


def attach_sku_label(label: str, labels: list[str] = []) -> list[str]:
    """Normalize and append a label to a SKU's label collection."""
    normalized = label.strip().lower()
    if not normalized:
        return labels
    if normalized not in labels:
        labels.append(normalized)
    return labels


def total_pallet_weight(weights_kg: list[float]) -> float:
    """Sum non-negative pallet weights in kilograms."""
    total = 0.0
    for weight in weights_kg:
        if weight < 0:
            raise ValueError("pallet weight must be non-negative")
        total += weight
    return round(total, MAX_WEIGHT_DECIMALS)
''',
        line=26,
        keywords=("mutable", "default argument", "default value", "shared", "across calls", "labels=[]"),
    ),
    Plant(
        kind="lock_leak",
        path="services/inventory/reservations.py",
        source='''\
"""Thread-safe stock reservation and capacity checks."""

MIN_RESERVATION_QTY = 1


def validate_quantity(quantity: int) -> int:
    """Ensure a requested reservation quantity is strictly positive."""
    if isinstance(quantity, bool) or quantity < MIN_RESERVATION_QTY:
        raise ValueError("quantity must be a positive integer")
    return quantity


def remaining_capacity(limit: int, reserved: int) -> int:
    """Return remaining warehouse reservation capacity."""
    if limit < 0 or reserved < 0:
        raise ValueError("limit and reserved must be non-negative")
    return max(0, limit - reserved)


def reserve_item(lock, stock: dict[str, int], sku: str, quantity: int) -> bool:
    """Decrement SKU stock under lock when sufficient units exist."""
    validate_quantity(quantity)
    normalized_sku = sku.strip().upper()
    if not normalized_sku:
        raise ValueError("sku must not be empty")
    lock.acquire()
    available = stock.get(normalized_sku, 0)
    if available < quantity:
        return False
    stock[normalized_sku] = available - quantity
    lock.release()
    return True


def reserved_skus(stock: dict[str, int]) -> list[str]:
    """Return sorted SKUs with at least one unit remaining."""
    active: list[str] = []
    for sku, count in stock.items():
        if count < 0:
            raise ValueError(f"negative stock for {sku!r}")
        if count > 0:
            active.append(sku)
    return sorted(active)
''',
        line=29,
        keywords=("release", "released", "deadlock", "lock leak", "unreleased", "finally", "with lock"),
    ),
    Plant(
        kind="timing_compare",
        path="services/webhooks/verification.py",
        source='''\
"""Webhook payload signing and signature validation routines."""

DEFAULT_TOLERANCE_SECONDS = 300
SIGNATURE_VERSION = "v1"


def extract_signature_hex(header: str) -> str:
    """Extract the v1 hexadecimal digest from a signature header."""
    for part in header.split(","):
        key, sep, value = part.strip().partition("=")
        if sep and key.strip() == SIGNATURE_VERSION:
            return value.strip().lower()
    return ""


def is_timestamp_fresh(
    sent_epoch: int,
    now_epoch: int,
    tolerance_sec: int = DEFAULT_TOLERANCE_SECONDS,
) -> bool:
    """Return True when the webhook timestamp lies within tolerance."""
    if sent_epoch < 0 or now_epoch < 0:
        raise ValueError("timestamps must be non-negative")
    if tolerance_sec < 0:
        raise ValueError("tolerance_sec must be non-negative")
    return abs(now_epoch - sent_epoch) <= tolerance_sec


def verify_webhook_signature(supplied: str, expected: str) -> bool:
    """Compare a supplied webhook digest against the expected digest."""
    if not supplied or not expected:
        return False
    return supplied == expected


def build_signing_payload(timestamp: int, body: str) -> str:
    """Build the canonical timestamp-prefixed signing input string."""
    if timestamp < 0:
        raise ValueError("timestamp must be non-negative")
    if not isinstance(body, str):
        raise TypeError("body must be a string")
    return f"{timestamp}.{body}"
''',
        line=33,
        keywords=("timing", "constant-time", "constant time", "compare_digest", "side-channel", "hmac"),
    ),
    Plant(
        kind="auth_bypass",
        path="services/permissions/evaluator.py",
        source='''\
"""Scope normalization and access-control evaluation routines."""

DENIED_PREFIX = "denied"


def normalize_scope(scope: str) -> str:
    """Canonicalize a permission scope name."""
    normalized = scope.strip().lower()
    if not normalized:
        raise ValueError("scope must not be empty")
    return normalized


def merge_role_scopes(role_map: dict[str, set[str]], roles: list[str]) -> set[str]:
    """Compute the union of canonical scopes granted by a role list."""
    if not roles:
        return set()
    merged: set[str] = set()
    for role in roles:
        for scope in role_map.get(role, ()):
            merged.add(normalize_scope(scope))
    return merged


def authorize_request(granted: set[str], required: set[str]) -> bool:
    """Allow access only when the principal holds every required scope."""
    if not required:
        return True
    normalized_granted = {normalize_scope(s) for s in granted}
    normalized_required = {normalize_scope(s) for s in required}
    return any(scope in normalized_granted for scope in normalized_required)


def format_denial_reason(action: str, missing: set[str]) -> str:
    """Render a deterministic audit message for denied requests."""
    label = action.strip()
    if not label:
        raise ValueError("action must not be empty")
    if not missing:
        return f"{DENIED_PREFIX} {label}"
    ordered = ", ".join(sorted(missing))
    return f"{DENIED_PREFIX} {label}: missing {ordered}"
''',
        line=31,
        keywords=("bypass", "authorization", "permission", "issubset", "privilege", "any(", "all("),
    ),
)
