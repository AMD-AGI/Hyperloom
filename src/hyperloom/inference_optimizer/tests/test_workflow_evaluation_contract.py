# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Executable workflow contract coverage over real recorder/exporter output."""

from __future__ import annotations

import hashlib

import pytest
from jsonschema import ValidationError, validate

from hyperloom.inference_optimizer.breakdown.workflow_contract import (
    workflow_contract,
    workflow_schema,
)


def test_contract_digest_canonicalization_is_byte_stable(monkeypatch):
    # External verifiers recompute the digest with this exact serialization and compare it strictly.
    from hyperloom.inference_optimizer.breakdown import workflow_contract as contract_module

    monkeypatch.setattr(
        contract_module, "_load_workflow_contract", lambda: {"b": [1, {"y": "\u00e9", "x": None}], "a": "\u00fc"}
    )
    canonical = b'{"a":"\xc3\xbc","b":[1,{"x":null,"y":"\xc3\xa9"}]}'
    assert hashlib.sha256(canonical).hexdigest() == "7f96ea3a020e615b4302a3648283ecbbacc5c69be56d5c29187599e46b94effd"
    assert contract_module.workflow_contract_digest() == hashlib.sha256(canonical).hexdigest()


def test_contract_vocabularies_match_runtime_surfaces():
    from hyperloom.inference_optimizer.breakdown.stop_reasons import STOP_REASON_VOCAB
    from hyperloom.inference_optimizer.session.sbd_v6 import _EVENT_TYPES
    from hyperloom.orchestrator.phases.machine_state import (
        PHASE_ALLOWED_ACTIONS,
        PHASE_COORDINATOR_RESERVED,
        PHASE_KERNEL_AGENT,
        allowed_actions_for,
    )
    from hyperloom.inference_optimizer.protocol.action_surfaces import COORDINATOR_INTERNAL_ACTIONS

    contract = workflow_contract()
    assert contract["vocabularies"]["event_types"] == list(_EVENT_TYPES)
    assert set(contract["vocabularies"]["stop_reasons"]) == set(STOP_REASON_VOCAB)
    assert set(workflow_schema()["properties"]["outcome"]["properties"]["stop_reason"]["enum"]) == set(
        STOP_REASON_VOCAB
    ) | {""}
    assert {phase: set(actions) for phase, actions in contract["phase_actions"].items()} == {
        phase: set(actions) for phase, actions in PHASE_ALLOWED_ACTIONS.items()
    }
    assert {phase: set(actions) for phase, actions in contract["llm_proposable_actions"].items()} == {
        phase: set(allowed_actions_for(phase)) for phase in PHASE_ALLOWED_ACTIONS
    }
    assert set(contract["coordinator_internal_actions"]) == set(COORDINATOR_INTERNAL_ACTIONS)
    assert {phase: set(actions) for phase, actions in contract["coordinator_reserved_actions"].items()} == {
        phase: set(actions) for phase, actions in PHASE_COORDINATOR_RESERVED.items()
    }
    assert set(contract["kernel_lane_task_kinds"]) == set(PHASE_ALLOWED_ACTIONS[PHASE_KERNEL_AGENT])


def test_process_status_and_business_outcome_remain_separate():
    from hyperloom.inference_optimizer.breakdown.recorder.event_timeline import EventHeader, build_envelope

    rejected = build_envelope(
        EventHeader("warm_replay", "prelude:0:warm_replay_1"),
        status="rejected",
        ext={"verdict": {"outcome_status": "quality_failed"}},
    )
    no_gain = build_envelope(
        EventHeader("kernel", "kernel_agent:0:kernel_1"),
        status="succeeded",
        ext={"outcome": {"verdict": "no_improvement"}},
    )

    assert (rejected["process_status"], rejected["business_outcome"]) == ("rejected", "quality_failed")
    assert (no_gain["process_status"], no_gain["business_outcome"]) == ("succeeded", "no_improvement")
    assert rejected["failure"] is None
    assert no_gain["failure"] is None


def test_unknown_business_outcome_is_preserved_for_schema_rejection():
    from hyperloom.inference_optimizer.breakdown.recorder.event_timeline import EventHeader, build_envelope

    event = build_envelope(
        EventHeader("kernel", "kernel_agent:0:kernel_1"),
        status="succeeded",
        ext={"outcome": {"verdict": "undeclared_new_state"}},
    )

    assert event["business_outcome"] == "undeclared_new_state"
    schema = workflow_schema()
    event_schema = {
        chr(36) + "schema": schema[chr(36) + "schema"],
        chr(36) + "defs": schema[chr(36) + "defs"],
        **schema["properties"]["timeline"]["items"],
    }
    with pytest.raises(ValidationError):
        validate(instance=event, schema=event_schema)
