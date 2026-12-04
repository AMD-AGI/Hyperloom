# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The phase contract the admission gate holds an agent-proposed action to.

An agent may delegate only what its phase lists as proposable; the
phase barrier only sweeps queued work at a transition, so anything admitted here
runs.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.protocol.action_surfaces import COORDINATOR_INTERNAL_ACTIONS
from hyperloom.orchestrator.loop.dispatcher import DispatcherCollaborator
from hyperloom.orchestrator.phases.machine_state import PHASE_NAMES
from hyperloom.orchestrator.policy.denial import PolicyDenied
from hyperloom.orchestrator.state.shared_state import SharedState


# What an action carries past the gates this file is not about: an explore is admitted on a grid to measure.
_PARAMS_BEYOND_THE_PHASE = {"explore": {"grid": [{"name": "v1"}]}}


def _dispatcher(phase: str, *, baseline_tput: float = 800.0) -> DispatcherCollaborator:
    """A dispatcher over the coordinator surface admission reads, with an unbounded budget."""
    state = SharedState(session_id="s")
    state.phase = phase
    state.baseline_tput = baseline_tput
    no_tasks = SimpleNamespace(
        queued_context_sync=list, running_context_sync=list, with_key_prefix_sync=lambda kind, key_prefix: []
    )
    coordinator = SimpleNamespace(shared_state=state, tasks=no_tasks, session_dir=Path("/session"))
    return DispatcherCollaborator(coordinator)


def test_a_baseline_proposed_in_the_optimisation_phase_is_refused():
    denied = _dispatcher("FRAMEWORK_AGENT").admission_denial_for_action("baseline")

    assert isinstance(denied, PolicyDenied)
    assert denied.rule == "phase_incompatible"
    assert "'baseline'" in str(denied) and "'FRAMEWORK_AGENT'" in str(denied)
    assert denied.hint == "FRAMEWORK_AGENT proposes: explore, integrate_patch, specialist"


@pytest.mark.parametrize(
    ("phase", "action"),
    [
        ("PRELUDE", "explore"),
        ("PRELUDE", "specialist"),
        ("ENABLEMENT", "explore"),
        ("ENABLEMENT", "specialist"),
        ("ENABLEMENT", "integrate_patch"),
        ("FRAMEWORK_AGENT", "target_analysis"),
        ("FRAMEWORK_AGENT", "report"),
        ("KERNEL_AGENT", "explore"),
        ("KERNEL_AGENT", "specialist"),
        ("CYCLE_END", "explore"),
        ("CLOSE", "integrate_patch"),
    ],
)
def test_an_action_outside_the_phase_contract_is_refused(phase: str, action: str):
    denied = _dispatcher(phase).admission_denial_for_action(action)

    assert denied is not None and denied.rule == "phase_incompatible"


def test_a_phase_that_proposes_nothing_says_so():
    denied = _dispatcher("CYCLE_END").admission_denial_for_action("explore")

    assert denied is not None and denied.hint == "CYCLE_END proposes: (none)"


@pytest.mark.parametrize(
    ("phase", "action"),
    [
        ("FRAMEWORK_AGENT", "explore"),
        ("FRAMEWORK_AGENT", "integrate_patch"),
        ("FRAMEWORK_AGENT", "specialist"),
        ("ENABLEMENT", "target_analysis"),
        ("KERNEL_AGENT", "integrate"),
        ("CLOSE", "report"),
        ("CLOSE", "session_breakdown"),
    ],
)
def test_an_action_the_phase_proposes_is_admitted(phase: str, action: str):
    admission = _dispatcher(phase).admission_denial_for_action(action, params=_PARAMS_BEYOND_THE_PHASE.get(action))

    assert admission is None


def test_the_prelude_baseline_is_admitted_before_any_measurement():
    assert _dispatcher("PRELUDE", baseline_tput=0.0).admission_denial_for_action("baseline") is None


@pytest.mark.parametrize("phase", ["PRELUDE", "ENABLEMENT"])
@pytest.mark.parametrize("action", ["explore", "integrate", "report"])
def test_work_that_needs_a_baseline_is_refused_in_the_phases_that_have_none_yet(phase: str, action: str):
    """A session with no baseline is still in PRELUDE or ENABLEMENT, and neither offers work that needs one."""
    denied = _dispatcher(phase, baseline_tput=0.0).admission_denial_for_action(action)

    assert denied is not None and denied.rule == "phase_incompatible"


def test_enablement_keeps_its_baseline_for_the_coordinator():
    """ENABLEMENT runs its baseline only as the Coordinator's revalidation of a KEEP."""
    denied = _dispatcher("ENABLEMENT").admission_denial_for_action("baseline")

    assert denied is not None and denied.rule == "phase_incompatible"
    assert denied.hint == "ENABLEMENT proposes: target_analysis"


def test_no_phase_entered_yet_proposes_nothing():
    """A session with no phase has no contract that offers an action."""
    denied = _dispatcher("").admission_denial_for_action("baseline")

    assert denied is not None and denied.rule == "phase_incompatible"


@pytest.mark.parametrize("phase", PHASE_NAMES)
@pytest.mark.parametrize(
    "action",
    [*sorted(COORDINATOR_INTERNAL_ACTIONS), "gemm_tuning", "WebSearch", "mcp__pr_monitor__pr_list"],
)
def test_no_phase_offers_a_coordinator_run_action_or_a_tool_name(phase: str, action: str):
    """The phase table is the one list of what an agent may delegate: a Coordinator-managed action, the
    GEMM tuning lane and a tool name are in none of its rows."""
    denied = _dispatcher(phase).admission_denial_for_action(action)

    assert denied is not None and denied.rule == "phase_incompatible"
