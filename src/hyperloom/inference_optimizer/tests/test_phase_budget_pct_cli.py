# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Regression: KERNEL phase-budget-pct CLI override must reach KERNEL_AGENT."""

from __future__ import annotations

import pytest

from hyperloom.orchestrator.loop.coordinator import CoordinatorSettings
from hyperloom.orchestrator.phases.machine_state import (
    DEFAULT_PHASE_BUDGET_PCT,
    PHASE_CYCLE_END,
    PHASE_FRAMEWORK_AGENT,
    PHASE_KERNEL_AGENT,
    PHASE_PRELUDE,
    normalize_budget_pct,
    redistribute_budget_pct,
)
from hyperloom.orchestrator.state.shared_state import SharedState

from .conftest import make_coordinator


def test_cycle_end_has_no_budget_share() -> None:
    """CYCLE_END only drains and validates on entry, which the session budget alone gates."""
    assert PHASE_CYCLE_END not in redistribute_budget_pct(normalize_budget_pct({}))


def test_redistribute_disabled_phase_share_goes_to_work_phases() -> None:
    """A disabled phase's pct is zeroed and spread across enabled work phases."""
    base = dict(DEFAULT_PHASE_BUDGET_PCT)
    out = redistribute_budget_pct(base, kernel_enabled=False, optimize_enabled=True)
    assert out[PHASE_KERNEL_AGENT] == 0.0
    assert out["PRELUDE"] == base["PRELUDE"]
    assert out["CLOSE"] == base["CLOSE"]
    # Freed KERNEL share landed on the enabled work phase.
    assert out[PHASE_FRAMEWORK_AGENT] == pytest.approx(base[PHASE_FRAMEWORK_AGENT] + base[PHASE_KERNEL_AGENT])
    assert sum(out.values()) == pytest.approx(sum(base.values()))


def test_redistribute_all_enabled_is_noop_and_idempotent() -> None:
    """No disabled phase → unchanged; re-running never drifts."""
    base = dict(DEFAULT_PHASE_BUDGET_PCT)
    once = redistribute_budget_pct(base, kernel_enabled=True, optimize_enabled=True)
    assert once == base
    twice = redistribute_budget_pct(once, kernel_enabled=True, optimize_enabled=True)
    assert twice == once


# ---------------------------------------------------------------------------
# Resume budget semantics
# ---------------------------------------------------------------------------


def _persisted_session(session_dir, **fields) -> None:
    SharedState(**fields).save(session_dir)


def test_fresh_session_budget_args_override_state(tmp_path) -> None:
    """Fresh session: explicit budget args reach state after renormalise + redistribute."""
    coord = make_coordinator(tmp_path, settings=CoordinatorSettings(phase_budget_pct={PHASE_KERNEL_AGENT: 0.55}))

    budget = coord.shared_state.phase_budget_pct
    assert budget[PHASE_KERNEL_AGENT] == pytest.approx(0.55)
    # And defaults survive for other phases.
    assert PHASE_FRAMEWORK_AGENT in budget


def test_resume_without_explicit_budget_args_preserves_state(tmp_path) -> None:
    """Resume without explicit args: the persisted state budget is unchanged."""
    # A saved budget that differs from the default, so keeping it is observable.
    persisted = {**DEFAULT_PHASE_BUDGET_PCT, PHASE_KERNEL_AGENT: 0.65}
    _persisted_session(tmp_path, phase_budget_pct=persisted, phase=PHASE_PRELUDE)

    # No explicit budget args (None means "operator said nothing").
    coord = make_coordinator(tmp_path)

    assert coord.shared_state.phase_budget_pct[PHASE_KERNEL_AGENT] == pytest.approx(0.65)


def test_resume_with_explicit_budget_args_overwrites_state(tmp_path) -> None:
    """Resume with explicit args: state budget is overwritten by the CLI values."""
    persisted = {**DEFAULT_PHASE_BUDGET_PCT, PHASE_KERNEL_AGENT: 0.65}
    _persisted_session(tmp_path, phase_budget_pct=persisted, phase=PHASE_PRELUDE)

    # Operator explicitly passes a new kernel share.
    coord = make_coordinator(tmp_path, settings=CoordinatorSettings(phase_budget_pct={PHASE_KERNEL_AGENT: 0.30}))

    # The CLI value wins over the persisted share.
    assert coord.shared_state.phase_budget_pct[PHASE_KERNEL_AGENT] == pytest.approx(0.30)
