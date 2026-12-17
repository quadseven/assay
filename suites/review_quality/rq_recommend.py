"""Choose a reviewer's primary and ordered fallback models from measured rows (pure, no IO).

Input is `rq_runner.summarize` output: one row per model and corpus size. A
model is eligible only when it was measured at both 10k and 40k tokens and, at
each size, stays within the policy's limits below.

Policies:
- `policy="v1"` (default, unchanged): enforces `bad_json` and `transport_error`
  (falling back to legacy `error` when neither split field is present),
  `timeout`, `empty_on_bug`, `catch`, and finite `cost`, and orders eligible
  models by worst-size catch rate, then worst-size timeout, then 40k cost per
  review, then name.
- `policy="v2"`: adds `fp_clean <= 25%` (`MAX_FP_CLEAN_V2 = 0.25`, matching
  `MAX_EMPTY_ON_BUG`) across required sizes (rejecting non-finite values or
  `> 25%`), and orders eligible models by worst-size catch rate, then
  worst-size `fp_clean`, then worst-size timeout, then 40k cost per review,
  then name.

A free or promotional tier can end overnight, so it may lead the chain but
never end it: a chain whose last model is free drops that model, and a chain
with no paid model is not a recommendation at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

REQUIRED_SIZES = ("10k", "40k")
POLICY_VERSIONS = ("v1", "v2")
MIN_CATCH = 0.70
MAX_TIMEOUT = 0.10
MAX_ERROR = 0.10
MAX_EMPTY_ON_BUG = 0.25
MAX_FP_CLEAN_V2 = 0.25

_SPLIT_ERROR_LIMITS = (
    ("bad_json", "bad_json", MAX_ERROR),
    ("transport_error", "transport_error", MAX_ERROR),
)
_LEGACY_ERROR_LIMITS = (("error", "error", MAX_ERROR),)
_BASE_UPPER_LIMITS_V1 = (
    ("timeout", "timeout", MAX_TIMEOUT),
    ("empty_on_bug", "empty on bug", MAX_EMPTY_ON_BUG),
)
_BASE_UPPER_LIMITS_V2 = (
    *_BASE_UPPER_LIMITS_V1,
    ("fp_clean", "FP on clean", MAX_FP_CLEAN_V2),
)


class NoChain(ValueError):
    """No paid model met the limits, so no chain can be recommended."""


@dataclass(frozen=True)
class Recommendation:
    chain: tuple[str, ...]  # primary first, then fallbacks in order
    rejected: dict[str, str]  # model -> why it is not in the chain


def _by_model(summary: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for r in summary:
        out.setdefault(r["model"], {})[r["size"]] = r
    return out


def _worst(rows: list[dict], field: str) -> float:
    return max(r[field] for r in rows)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _non_finite_sizes(sizes: dict[str, dict], field: str) -> list[str]:
    return [s for s in REQUIRED_SIZES if not _is_finite_number(sizes[s].get(field))]


def _validate_policy(policy: str) -> None:
    if policy not in POLICY_VERSIONS:
        raise ValueError(f"unknown policy: {policy!r}")


def _upper_limit_faults(
    sizes: dict[str, dict],
    rows: list[dict],
    limits: tuple[tuple[str, str, float], ...],
) -> list[str]:
    faults = []
    for field, label, limit in limits:
        bad = _non_finite_sizes(sizes, field)
        if bad:
            faults.append(f"non-finite {label} at {', '.join(bad)}")
            continue
        worst = _worst(rows, field)
        if worst > limit:
            faults.append(f"{label} {worst:.0%} > {limit:.0%}")
    return faults


def _catch_fault(sizes: dict[str, dict], rows: list[dict]) -> list[str]:
    bad = _non_finite_sizes(sizes, "catch")
    if bad:
        return [f"non-finite catch at {', '.join(bad)}"]
    catch = min(r["catch"] for r in rows)
    if catch < MIN_CATCH:
        return [f"catch {catch:.0%} < {MIN_CATCH:.0%}"]
    return []


def _error_limits(rows: list[dict]) -> tuple[tuple[str, str, float], ...]:
    """Select split bad_json/transport_error limits when present, else legacy error."""
    if any("bad_json" in r or "transport_error" in r for r in rows):
        return _SPLIT_ERROR_LIMITS
    return _LEGACY_ERROR_LIMITS


def _faults(sizes: dict[str, dict], policy: str = "v1") -> list[str]:
    """Every limit the model breaks, worst size first; empty when eligible."""
    _validate_policy(policy)
    missing = [s for s in REQUIRED_SIZES if s not in sizes]
    if missing:
        return [f"not measured at {', '.join(missing)}"]
    rows = [sizes[s] for s in REQUIRED_SIZES]
    base_limits = _BASE_UPPER_LIMITS_V2 if policy == "v2" else _BASE_UPPER_LIMITS_V1
    limits = (*_error_limits(rows), *base_limits)
    faults = _upper_limit_faults(sizes, rows, limits)
    faults.extend(_catch_fault(sizes, rows))
    bad_cost = _non_finite_sizes(sizes, "cost")
    if bad_cost:
        faults.append(f"non-finite cost at {', '.join(bad_cost)}")
    return faults


def _rank_key(name: str, sizes: dict[str, dict], policy: str = "v1") -> tuple[float | str, ...]:
    _validate_policy(policy)
    rows = [sizes[s] for s in REQUIRED_SIZES]
    worst_catch = -min(r["catch"] for r in rows)
    worst_timeout = _worst(rows, "timeout")
    cost_40k = sizes["40k"]["cost"]
    if policy == "v2":
        return (worst_catch, _worst(rows, "fp_clean"), worst_timeout, cost_40k, name)
    return (worst_catch, worst_timeout, cost_40k, name)


def recommend(summary: list[dict], free_models: set[str], policy: str = "v1") -> Recommendation:
    """The chain to run, primary first. Raises NoChain when no paid model qualifies."""
    _validate_policy(policy)
    measured = _by_model(summary)
    rejected: dict[str, str] = {}
    eligible = []
    for name in sorted(measured):
        faults = _faults(measured[name], policy=policy)
        if faults:
            rejected[name] = "; ".join(faults)
        else:
            eligible.append(name)
    chain = sorted(eligible, key=lambda n: _rank_key(n, measured[n], policy=policy))
    while chain and chain[-1] in free_models:
        rejected[chain.pop()] = "free tier with no paid fallback behind it"
    if not chain:
        raise NoChain("no paid model met the limits")
    return Recommendation(tuple(chain), dict(sorted(rejected.items())))


def _cells(row: dict) -> str:
    return (
        f"catch {row['catch']:.0%}, empty on bug {row['empty_on_bug']:.0%}, FP on clean {row['fp_clean']:.0%}, "
        f"timeout {row['timeout']:.0%}, p50 {row['p50']:.1f} s, p95 {row['p95']:.1f} s, ${row['cost']:.4f}/review"
    )


def render(rec: Recommendation, summary: list[dict]) -> str:
    """Plain text naming the primary and each fallback with its numbers, then every rejection."""
    measured = _by_model(summary)
    lines = []
    for i, name in enumerate(rec.chain):
        label = "primary" if i == 0 else f"fallback {i}"
        sizes = "; ".join(f"{s}: {_cells(measured[name][s])}" for s in REQUIRED_SIZES)
        lines.append(f"{label}: {name} ({sizes})")
    lines += [f"rejected: {name} ({why})" for name, why in rec.rejected.items()]
    return "\n".join(lines) + "\n"
