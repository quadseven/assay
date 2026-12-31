"""Bootstrap for the Elder eval tests moved here from grug (grug#1122).

The suite measures grug's shipped Elder code, so its tests import grug's own
modules (`code_review_prompt`, `ledger`, `llm_client`, `personas`, ...) from a
grug checkout named by GRUG_CHECKOUT, and two of them read grug's committed
review ledger and shipped attester script from it. Nothing here reaches the
network: the fixtures are the part of grug's that these tests need.

The package under test is this suite's `elder_eval`. grug keeps its copy until
assay holds this one on main, and the checkout's `services/webhook` has to be
on sys.path for grug's other modules, so the import is pinned here instead of
being left to path order.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_SUITE = _HERE.parent

if not os.environ.get("GRUG_CHECKOUT"):
    pytest.exit("GRUG_CHECKOUT is not set: it names the grug checkout these tests measure", returncode=4)
sys.path.insert(0, str(_HERE))
from _grug_checkout import GRUG_ROOT  # noqa: E402

if not (GRUG_ROOT / "services" / "_shared" / "code_review_prompt.py").is_file():
    pytest.exit(
        f"GRUG_CHECKOUT={GRUG_ROOT} is not a grug checkout (no services/_shared/code_review_prompt.py)",
        returncode=4,
    )

# The suite first, so `import elder_eval` finds this suite's copy and not the
# one in the checkout; grug's two source roots after it.
sys.path.insert(0, str(_SUITE))
sys.path.insert(1, str(GRUG_ROOT / "services" / "_shared"))
sys.path.insert(2, str(GRUG_ROOT / "services" / "webhook"))

import elder_eval  # noqa: E402

if Path(elder_eval.__file__).resolve().parent != _SUITE / "elder_eval":
    pytest.exit(f"elder_eval resolved to {elder_eval.__file__}, not this suite's copy", returncode=4)

from grug_shared_conftest import (  # noqa: E402,F401
    _cf_auth_bringup_mode,
    _fast_lane_off_by_default,
    _file_reads_offline,
)


@pytest.fixture(autouse=True)
def _no_guard_run_on_the_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """Elder and Guard read a head's Guard runs from GitHub (`secret_wait`).
    A test that is not about them sees none, and never waits between tries."""
    from personas.code_reviewer import secret_wait

    monkeypatch.setattr(secret_wait, "get_app_id", lambda: "1")
    monkeypatch.setattr(secret_wait, "with_install_token_retry", lambda i, fn: fn("tok"))
    monkeypatch.setattr(secret_wait, "list_named_check_runs", lambda *a, **k: [])
    monkeypatch.setattr(secret_wait, "_PAUSES_SECONDS", (0.0, 0.0))


@pytest.fixture(autouse=True)
def _every_poller_pass_is_due(monkeypatch: pytest.MonkeyPatch) -> None:
    """Which run a pass lands on depends on the clock. A test of what a pass
    DOES must not. test_reaction_cadence pins the real schedule."""
    poller = sys.modules.get("poller_handler")
    if poller is not None:
        monkeypatch.setattr(poller, "_DAILY_TICKS", 1)
        monkeypatch.setattr(poller, "_ENFORCEMENT_TICKS", 1)
        monkeypatch.setattr(poller, "get_enforcement_checks", lambda _iid: {})
        monkeypatch.setattr(poller, "put_enforcement_checks", lambda _iid, _c: None)


@pytest.fixture(autouse=True)
def _forget_guideline_files() -> Iterator[None]:
    """The guideline cache outlives a test, and tests reuse one repo and head."""
    lc = sys.modules.get("llm_client")
    if lc is not None:
        lc._guideline_cache.clear()
    yield


@pytest.fixture(autouse=True)
def _forget_outage_streak() -> Iterator[None]:
    """ADR-0027: the Elder outage streak is module state; one test's degraded
    reviews must not age into the next test's advisory."""
    mod = sys.modules.get("personas.code_reviewer.outage_advisory")
    if mod is not None:
        mod._local.clear()  # noqa: SLF001
    yield
    mod = sys.modules.get("personas.code_reviewer.outage_advisory")
    if mod is not None:
        mod._local.clear()  # noqa: SLF001


@pytest.fixture(autouse=True)
def _reset_llm_provider_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    """grug#1225: the LLM provider breaker is module state, and a shell's
    GRUG_DISABLED_BACKENDS must not reach a test. Without the reset, one test
    whose fake backend answers 401 would block that provider for every later
    test in the session."""
    monkeypatch.delenv("GRUG_DISABLED_BACKENDS", raising=False)
    monkeypatch.delenv("GRUG_SHARED_BENCHES", raising=False)
    availability = sys.modules.get("model_availability")
    if availability is not None:
        monkeypatch.setattr(availability, "_provider_blocked_until", {}, raising=False)
        monkeypatch.setattr(availability, "_limit_hold_level", {}, raising=False)
        monkeypatch.setattr(availability, "_subscription_daily_calls", {})
        monkeypatch.setattr(availability, "_left_out_logged", {}, raising=False)
        # Free Go model pacing and the price list are module state too.
        monkeypatch.setattr(availability, "_opencode_go_free_catalog", None, raising=False)
        monkeypatch.setattr(availability, "_opencode_go_free_gate", None, raising=False)
        monkeypatch.delenv("GRUG_OPENCODE_GO_FREE_DISCOVERY", raising=False)
    review_ladder = sys.modules.get("review_ladder")
    if review_ladder is not None:
        # Fixture replies name these models; the list itself has its own tests.
        monkeypatch.setattr(
            review_ladder,
            "_TRUSTED_EMPTY_CAVE_MODELS",
            review_ladder._TRUSTED_EMPTY_CAVE_MODELS | {"test-model-id", "test-model", "served-model"},
            raising=False,
        )
