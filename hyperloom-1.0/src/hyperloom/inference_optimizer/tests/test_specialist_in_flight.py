# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which catalogue domain a specialist dispatch works in, and what Orchestration is shown of the queued ones."""

from __future__ import annotations

from typing import Any

import pytest

from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.inference_optimizer.session.paths import make_session_dir
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.tests.mock_backend import MockBackend, ScriptedPlan
from hyperloom.orchestrator.specialists.in_flight import held_domain
from hyperloom.orchestrator.specialists.profile import SCOPE_DOMAIN, resolve_specialist_profile

_SYSTEM = "system_specialist"


@pytest.fixture
async def coord(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    silent = ScriptedPlan(turns=[])
    c = Coordinator(
        make_session_dir(),
        backends={"orchestration": MockBackend(silent, name="o")},
    )
    c.shared_state.phase = "FRAMEWORK_AGENT"
    yield c
    await c.stop()


async def _delegate(c: Coordinator, **params: Any) -> None:
    payload = {"action_name": "specialist", "params": {"mode": "research", **params}}
    await c.router.handle_delegate("orchestration", Intent(type=IntentType.DELEGATE, payload=payload))


async def test_orchestration_sees_which_domains_queued_specialists_hold(coord):
    await _delegate(coord, domain=_SYSTEM, gap_canonical_id="gap.a")
    (holder,) = await coord.tasks.by_state("queued")

    in_flight = coord.conversation._context_running_tasks_reader()

    assert f"queued specialists: {_SYSTEM} task_id={holder.task_id}" in in_flight


@pytest.mark.parametrize(
    "params",
    [
        {"domain": _SYSTEM},
        {"tags": ["systems"]},
        {"scope": "domains", "tags": ["systems"]},
        {"scope": "domain", "tags": ["systems", "compiler"]},
        {"tags": ["systems", "compiler"]},
        {"domain": _SYSTEM, "tags": ["systems", "compiler"]},
        {"scope": "freeform", "domain": _SYSTEM, "task_description": "x"},
    ],
)
def test_a_dispatch_holds_its_domain_exactly_when_its_profile_scope_is_domain(params):
    single_domain = resolve_specialist_profile(params).scope == SCOPE_DOMAIN

    assert held_domain(params) == (_SYSTEM if single_domain else "")


def test_the_coordinator_owned_custom_specialist_holds_no_domain():
    assert held_domain({"domain": "custom_specialist", "scope": "domain"}) == ""
