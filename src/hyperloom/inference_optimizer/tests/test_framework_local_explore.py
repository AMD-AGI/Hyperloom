# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the FRAMEWORK_AGENT local-exploration arm (direct-dispatch path)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.orchestrator.phases import framework_discovery
from hyperloom.orchestrator.phases import machine_state as _phase_state
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import TaskNotFound

from hyperloom.orchestrator.loop.coordinator import Coordinator
from ._optimize_fixtures import optimize_state
from .conftest import make_coordinator


def test_the_capped_phases_spend_the_session_on_the_work_phases():
    """The split covers the phases that carry a cap, and spends the session."""
    budget = _phase_state.DEFAULT_PHASE_BUDGET_PCT
    # ENABLEMENT is uncapped by design: a combo that cannot run has nothing to
    # optimise, so a share of the optimisation budget is the wrong unit for it.
    # CYCLE_END only drains and validates on entry, which the session budget alone gates.
    uncapped = {_phase_state.PHASE_ENABLEMENT, _phase_state.PHASE_CYCLE_END}
    assert set(budget) == set(_phase_state.PHASE_NAMES) - uncapped
    assert sum(budget.values()) <= 1.0
    # How the two work phases divide their share is a tuning call; that the session is spent on them rather than on
    # setup and wind-down is not.
    work = budget[_phase_state.PHASE_FRAMEWORK_AGENT] + budget[_phase_state.PHASE_KERNEL_AGENT]
    overhead = budget[_phase_state.PHASE_PRELUDE] + budget[_phase_state.PHASE_CLOSE]
    assert work >= 0.8
    assert overhead <= 0.1


# --------------------------------------------------------------------------- # Shared stub for the arm behavior
# --------------------------------------------------------------------------- #
def _state(*, local_explore: bool) -> SharedState:
    """Real ``SharedState`` with both arms' switches set."""
    return optimize_state(
        framework_local_explore_enabled=local_explore,
        framework="sglang",
        gpu_type="MI300X",
        model_class="dense",
        precision="fp8",
        model="test-model",
    )


class _Tasks:
    def __init__(self) -> None:
        self._queued: list[Any] = []
        self._running: list[Any] = []
        self.created: list[dict[str, Any]] = []
        self._by_idem: dict[str, Any] = {}

    async def queued(self) -> list[Any]:
        return list(self._queued)

    async def running(self) -> list[Any]:
        return list(self._running)

    async def create_or_return_existing(self, spec) -> tuple[Any, bool]:
        self.created.append(vars(spec))
        key = str(spec.idempotency_key or "")
        existing = self._by_idem.get(key)
        if existing is not None:
            return existing, True
        task = SimpleNamespace(
            kind=spec.kind,
            task_id=f"t-{len(self.created)}",
            params=spec.params or {},
            state="queued",
        )
        self._queued.append(task)
        self._by_idem[key] = task
        return task, False

    async def with_key_prefix(self, kind: str, key_prefix: str) -> list[Any]:
        return [t for key, t in self._by_idem.items() if t.kind == kind and key.startswith(key_prefix)]

    def settle_queued(self) -> None:
        for task in self._queued:
            task.state = "succeeded"
        self._queued.clear()

    async def get(self, task_id: str) -> Any:
        for task in self._by_idem.values():
            if task.task_id == task_id:
                return task
        raise TaskNotFound(task_id)


class _Bus:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    async def append_and_seq(self, msg: Any) -> Any:
        self.messages.append(msg)
        return msg

    async def tail(self, n: int = 200, **_: Any) -> list[Any]:
        return list(reversed(self.messages[-n:]))


def _stub(tmp_path: Path, *, local_explore: bool = True) -> Coordinator:
    """A real Coordinator over a seeded state with recording task and bus doubles."""
    _state(local_explore=local_explore).save(tmp_path)
    coord = make_coordinator(tmp_path)
    coord.tasks = _Tasks()
    coord.bus = _Bus()
    return coord


# --------------------------------------------------------------------------- # 3.
def test_gap_compose_includes_framework_and_gpu(tmp_path: Path):
    """_compose_framework_local_explore_gap returns a gap string and keywords."""
    stub = _stub(tmp_path, local_explore=True)
    gap, keywords = stub.phase_framework._compose_framework_local_explore_gap()
    assert isinstance(gap, str)
    assert isinstance(keywords, list)
    assert "sglang" in keywords


def test_a_repeatedly_failing_local_explore_specialist_stops(tmp_path: Path):
    """Retrying is bounded: exhausting all attempts stops dispatching."""
    from hyperloom.orchestrator.phases.framework_local_explore import _LOCAL_EXPLORE_MAX_ATTEMPTS

    stub = _stub(tmp_path, local_explore=True)
    stub.shared_state.framework_agent_empty_discoveries = framework_discovery.DISCOVER_FAILURE_RETRY_LIMIT
    for _ in range(_LOCAL_EXPLORE_MAX_ATTEMPTS):
        stub.shared_state.framework_agent_specialist_candidate_map = {}
        asyncio.run(stub.phase_framework._pump_framework_agent_phase())
        task = stub.tasks._queued[-1]
        task.state = "failed"
        stub.tasks._queued.remove(task)

    before = len(stub.tasks._queued)
    stub.shared_state.framework_agent_specialist_candidate_map = {}
    asyncio.run(stub.phase_framework._pump_framework_agent_phase())
    assert len(stub.tasks._queued) == before


def test_pump_pivots_to_local_explore_on_discovery_failure(tmp_path: Path):
    stub = _stub(tmp_path, local_explore=True)
    stub.shared_state.framework_agent_empty_discoveries = framework_discovery.DISCOVER_FAILURE_RETRY_LIMIT
    asyncio.run(stub.phase_framework._pump_framework_agent_phase())
    # The phase did NOT give up; a local-exploration specialist was dispatched.
    assert stub.shared_state.framework_agent_phase_done is False
    assert len(stub.tasks.created) == 1
    assert stub.tasks.created[0]["params"]["framework_local_explore"] is True
    assert stub.tasks.created[0]["params"]["framework_agent_candidate_id"] == "local_explore:0"


def test_local_explore_dispatch_registers_gap_on_real_state(tmp_path: Path):
    """upsert_gap is called during dispatch so find_gap resolves the new id."""
    stub = _stub(tmp_path, local_explore=True)
    # Use the stub's already-wired SharedState with gap support.
    stub.shared_state.framework_agent_specialist_candidate_map = {}
    stub.shared_state.gaps = []

    # Call _enqueue_framework_agent_local_explore_specialist directly with a
    # synthetic candidate dict, bypassing the pump to keep this test focused.
    asyncio.run(
        stub.phase_framework._enqueue_framework_agent_local_explore_specialist(
            {
                "title": "local source exploration (gemm)",
                "repo": "(local source)",
                "framework": "sglang",
                "gap_description": "improve sglang gemm throughput on MI300X",
                "gap_keywords": ["sglang", "gemm"],
            },
            reason="test",
        )
    )

    assert len(stub.tasks.created) == 1
    params = stub.tasks.created[0]["params"]
    gap_cid = params["gap_canonical_id"]
    resolved = stub.shared_state.find_gap(gap_cid)
    assert resolved is not None, f"find_gap({gap_cid!r}) returned None; gap was not registered"
    assert resolved["layer"] == "framework"


def test_a_discovery_proposal_naming_an_unregistered_framework_is_dropped(tmp_path: Path):
    """The candidate's framework picks the specialist's source tree, so it must be one the registry knows."""
    stub = _stub(tmp_path, local_explore=False)
    proposals = [
        {"pr_url": "https://x/pr/1", "verdict": "worth_a_bench", "framework": "tensorrt"},
        {"pr_url": "https://x/pr/2", "verdict": "worth_a_bench", "framework": "SGLang"},
        {"pr_url": "https://x/pr/3", "verdict": "worth_a_bench"},
    ]
    candidates = stub.phase_framework._candidates_from_discovery_proposals(proposals)
    assert [(c["pr_url"], c["framework"]) for c in candidates] == [
        ("https://x/pr/2", "sglang"),
        ("https://x/pr/3", ""),
    ]


def test_a_round_that_ran_clears_the_failure_streak(tmp_path: Path):
    """Whatever it came back with, it proves the lane works."""
    stub = _stub(tmp_path, local_explore=False)
    task = SimpleNamespace(task_id="t1", params={"candidate_discovery": True})

    stub.phase_framework._ingest_candidate_discovery(task=task, done_payload={}, run_error="no runner")
    assert stub.shared_state.framework_agent_discover_failures == 1

    stub.phase_framework._ingest_candidate_discovery(task=task, done_payload={"proposal_set": []})
    assert stub.shared_state.framework_agent_discover_failures == 0
    assert stub.shared_state.framework_agent_empty_discoveries == 1


def test_the_round_after_a_harvest_is_a_new_round(tmp_path: Path):
    """A harvest clears both streaks, and the next round must still queue rather than re-fetch the settled one."""
    _state(local_explore=False).save(tmp_path)
    coord = make_coordinator(tmp_path)
    phase = coord.phase_framework
    harvest = {"proposal_set": [{"pr_url": "https://github.com/sgl-project/sglang/pull/1", "verdict": "worth_a_bench"}]}

    async def _two_rounds() -> list[Any]:
        assert await phase._maybe_enqueue_candidate_discovery(reason="candidate_pool_empty") is True
        (first,) = await coord.tasks.queued()
        assert await phase._maybe_enqueue_candidate_discovery(reason="candidate_pool_empty") is True
        assert [t.task_id for t in await coord.tasks.queued()] == [first.task_id]
        await coord.tasks.transition(first.task_id, "running")
        await coord.tasks.transition(first.task_id, "succeeded")
        phase._ingest_candidate_discovery(task=first, done_payload=harvest)
        assert coord.shared_state.framework_agent_empty_discoveries == 0
        assert coord.shared_state.framework_agent_discover_failures == 0
        assert await phase._maybe_enqueue_candidate_discovery(reason="candidate_pool_empty") is True
        return [first, *await coord.tasks.queued()]

    first, second = asyncio.run(_two_rounds())
    assert second.task_id != first.task_id
    assert second.params["candidate_discovery"] is True


@pytest.mark.asyncio
async def test_a_commit_failure_after_a_keep_does_not_rearm_the_author(tmp_path: Path):
    """The patch applied, benched and was rolled back; only the commit failed.

    Reported as ``apply_failed`` it sent a specialist to rewrite a diff that
    had already passed the bench and the accuracy gate. Reported as the
    rollback it is, the rearm skips it on the status alone -- and the ledger,
    which skips ``apply_failed`` on a perf lane for the retry loop's sake,
    still records the candidate's outcome.
    """
    stub = _stub(tmp_path, local_explore=False)
    res = {
        "status": "reverted",
        "error_class": "keep_commit_failed",
        "lane": "perf_framework",
        "specialist_task_id": "t1",
    }

    await stub.phase_framework._maybe_rearm_authored_lane(res, {})
    assert stub.shared_state.apply_fail_retry_pending == []

    # A genuine apply failure on the same lane still queues a retry.
    await stub.phase_framework._maybe_rearm_authored_lane(
        {**res, "status": "apply_failed", "error_class": "patch_did_not_apply"}, {}
    )
    assert len(stub.shared_state.apply_fail_retry_pending) == 1


@pytest.mark.asyncio
async def test_the_retry_drain_carries_the_batch_the_failure_belonged_to(tmp_path: Path):
    """The candidate row does not always carry the batch the round ran under."""
    stub = _stub(tmp_path, local_explore=True)
    stub.shared_state.apply_fail_retry_pending = [
        {
            "cand_id": "c1",
            "batch_id": "batch-7",
            "lane": "perf_framework",
            "attempt": 2,
            "candidate": {"candidate_id": "c1", "framework": "sglang"},
        }
    ]

    await stub.phase_framework._drain_apply_fail_retry_pending()

    keys = [c["idempotency_key"] for c in stub.tasks.created]
    assert any("batch-7" in k for k in keys), keys


def test_the_arms_deliverable_decides_its_lever():
    """This arm dispatches without a lever_kind, so the row's lever is derived.

    A config proposal and a diff are both valid returns from the same dispatch,
    and a row left with an empty lever is invisible to the dryness judgment.
    """
    from hyperloom.orchestrator.lever import (
        LEVER_CONFIG,
        LEVER_SOURCE_PATCH,
        patch_lever_kind,
    )
    from hyperloom.orchestrator.state.attempt_ledger import AttemptRow, record_attempt_row

    def _lever(**deliverable: Any) -> str:
        state = SharedState()
        evidence = {"framework_agent_candidate_id": "local_explore:0", **deliverable}
        record_attempt_row(
            state,
            AttemptRow(
                lever_kind=patch_lever_kind(evidence),
                task_id="t-1",
                specialist_task_id="spec-1",
                outcome="reverted",
                adopted=False,
                gain_pct=None,
                before_tput=5000.0,
                after_tput=4900.0,
            ),
        )
        return str(state.attempts[0]["lever_kind"])

    assert _lever(patches_applied=["001_fix.patch"]) == LEVER_SOURCE_PATCH
    assert _lever() == LEVER_CONFIG


def test_a_closed_research_lane_declines_discovery(tmp_path: Path):
    """A research lane of capacity 0 can run no specialist, so a discovery task would queue forever."""
    stub = _stub(tmp_path, local_explore=False)
    stub.shared_state.research_lane_capacity = 0

    assert asyncio.run(stub.phase_framework._maybe_enqueue_candidate_discovery(reason="candidate_pool_empty")) is False
    assert stub.tasks.created == []
