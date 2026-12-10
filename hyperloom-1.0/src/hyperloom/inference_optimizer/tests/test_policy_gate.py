# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the gate keeps closed to an agent, and what the prompt is allowed to offer.

The pure helpers (presence checks, GPU probing, lane ceilings, path allowlists,
free-form descriptions) are exercised in
``test_policy_helpers_coverage_unit.py``; the bring-up round's own lifecycle in
``test_policy_resource_rules.py`` and its two call sites in
``test_dispatched_task_policy.py``; which action names a phase lets an agent
propose in ``loop/tests/test_phase_admission.py``. What is left here is the
agent-facing surface: the request kinds an agent may reach through, and that a
refusal is a denial which leaves no row in the failure ledger.
"""

from __future__ import annotations


import pytest

from hyperloom.inference_optimizer.protocol.action_surfaces import (
    COORDINATOR_INTERNAL_ACTIONS,
    COORDINATOR_OWNED_KERNEL_REQUEST_KINDS,
)
from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.orchestrator.kernel.request_handlers import KERNEL_REQUEST_HANDLERS
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.policy.denial import PolicyDenied
from hyperloom.orchestrator.policy.gate import PolicyGate
from hyperloom.orchestrator.prompts.prompt_builder import _section_phase_semantics

from .conftest import silent_backends


def _llm_gate() -> PolicyGate:
    """A gate an orchestration agent emits into."""
    return PolicyGate()


def _emit(gate: PolicyGate, intent_type: IntentType, payload: dict) -> None:
    """Emit one intent as the orchestration agent.

    Args:
        gate: The gate under test.
        intent_type: The channel the intent arrives on.
        payload: The intent payload.
    """
    gate.validate_intent("orchestration", Intent(type=intent_type, payload=payload))


# -- Coordinator-owned kernel lanes ---------------------------------------
@pytest.mark.parametrize("kind", sorted(COORDINATOR_OWNED_KERNEL_REQUEST_KINDS))
def test_a_coordinator_owned_request_kind_is_refused(kind: str) -> None:
    """A direct request skips the lane's own entry gate and accounting."""
    with pytest.raises(PolicyDenied) as excinfo:
        _emit(_llm_gate(), IntentType.REQUEST, {"target_agent": "kernel_agent", "kind": kind})
    assert excinfo.value.rule == "request_kind"


@pytest.mark.parametrize("kind", sorted(KERNEL_REQUEST_HANDLERS))
def test_a_kind_with_a_handler_passes(kind: str) -> None:
    """The gate admits every kind the router can dispatch."""
    _emit(_llm_gate(), IntentType.REQUEST, {"target_agent": "kernel_agent", "kind": kind})


@pytest.mark.parametrize("kind", ["trace_analyze", "run_optimization", "no_such_kind", " integrate "])
def test_a_kind_with_no_handler_is_refused_with_the_kinds_that_have_one(kind: str) -> None:
    """A retired kind, a typo and a padded kind are all kinds the router has no handler under."""
    with pytest.raises(PolicyDenied) as excinfo:
        _emit(_llm_gate(), IntentType.REQUEST, {"target_agent": "kernel_agent", "kind": kind})
    assert excinfo.value.rule == "request_kind"
    assert repr(kind) in str(excinfo.value)
    assert excinfo.value.hint == "a kernel request's kind is exactly one of: apply_patch, integrate."


# -- A refusal is a denial, never a recorded failure -----------------------
def _denied_rules(coordinator: Coordinator) -> list[str]:
    """The rule of every ``policy_denied`` observation in the orchestration inbox."""
    inbox = coordinator.bus.inbox_context_sync("orchestration")
    return [m.payload["rule"] for m in inbox if m.payload.get("kind") == "policy_denied"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "rule"),
    [
        ("run_fusion", "request_kind"),
        ("gemm_tuning", "phase_incompatible"),
        ("WebSearch", "tool_whitelist_role"),
        ("trace_analyze", "request_kind"),
        ("no_such_kind", "request_kind"),
    ],
)
async def test_a_refused_request_kind_is_denied_and_leaves_no_failure_row(session_dir, kind: str, rule: str) -> None:
    """A failed reply would become a gap and a ``what_failed`` prior, so a refused kind is never answered."""
    coordinator = Coordinator(session_dir, backends=silent_backends())
    try:
        await coordinator.router.handle_intent(
            "orchestration", Intent(type=IntentType.REQUEST, payload={"target_agent": "kernel_agent", "kind": kind})
        )

        assert _denied_rules(coordinator) == [rule]
        assert coordinator.shared_state.last_action_failures == []
        assert await coordinator.bus.tail(topic="request") == []
        assert await coordinator.bus.tail(topic="response") == []
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_an_action_no_phase_offers_is_denied_and_leaves_no_failure_row(session_dir) -> None:
    """Admission refuses the name before a task exists, so nothing reaches the failure ledger."""
    coordinator = Coordinator(session_dir, backends=silent_backends())
    try:
        payload = {"action_name": "profile", "params": {}}
        await coordinator.router.handle_intent("orchestration", Intent(type=IntentType.DELEGATE, payload=payload))

        assert _denied_rules(coordinator) == ["phase_incompatible"]
        assert coordinator.shared_state.last_action_failures == []
        assert await coordinator.tasks.by_state("queued") == []
    finally:
        await coordinator.stop()


# -- Coordinator-managed actions ------------------------------------------
def test_phase_semantics_prompt_names_every_internal_action() -> None:
    """The orchestration prompt must name the actions admission will deny.

    Telling the model that ``framework`` is Coordinator-managed while the
    runtime denies ``framework_agent`` invites a proposal that costs a tick
    and gets rejected as phase_incompatible.
    """
    rendered = "\n".join(_section_phase_semantics(kernel_enabled=True))

    missing = sorted(a for a in COORDINATOR_INTERNAL_ACTIONS if a not in rendered)
    assert not missing, f"Coordinator-internal actions absent from the prompt: {missing}"
