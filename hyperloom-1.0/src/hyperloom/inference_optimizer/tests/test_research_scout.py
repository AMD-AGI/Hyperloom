# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Research scout: tag/domain wiring, hint artifacts, and state bookkeeping for the read-only PRELUDE collector."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.inference_optimizer.session import research_hints, session_paths
from hyperloom.orchestrator.specialists import domains as sd
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.prompts import (
    specialist_focus as sf,
)


def test_research_scout_tag_and_domain_registered():
    assert "research_scout" in sd.KNOWLEDGE_DOMAIN_TAGS
    assert "research_scout_specialist" in sd.SPECIALIST_DOMAIN_KEYS


def test_research_scout_has_focus_template():
    assert "research_scout_specialist" in sf._DOMAIN_FOCUS_TEMPLATES


def test_skeleton_always_present(tmp_path: Path):
    research_hints.write_hints_skeleton(tmp_path)
    assert session_paths.research_hints_md(tmp_path).exists()
    assert research_hints.load_hints(tmp_path) == []


def test_append_drops_sourceless_and_dedups(tmp_path: Path):
    added, dropped = research_hints.append_hints(
        tmp_path,
        [
            {"what": "chunked prefill", "source": "ROCm/vllm#1", "domain_tags": ["serving"]},
            {"what": "no source"},
            {"what": "chunked prefill", "source": "ROCm/vllm#1"},
        ],
    )
    assert (added, dropped) == (1, 1)
    hints = research_hints.load_hints(tmp_path)
    assert len(hints) == 1
    assert hints[0]["source"] == "ROCm/vllm#1"


def test_append_is_additive_across_runs(tmp_path: Path):
    research_hints.append_hints(
        tmp_path,
        [
            {"what": "a", "source": "s1"},
        ],
    )
    research_hints.append_hints(
        tmp_path,
        [
            {"what": "b", "source": "s2"},
        ],
    )
    whats = {h["what"] for h in research_hints.load_hints(tmp_path)}
    assert whats == {"a", "b"}


def test_skeleton_does_not_clobber_existing(tmp_path: Path):
    research_hints.append_hints(tmp_path, [{"what": "a", "source": "s1"}])
    research_hints.write_hints_skeleton(tmp_path)
    assert len(research_hints.load_hints(tmp_path)) == 1


@pytest.mark.asyncio
async def test_internal_research_scout_task_is_readonly(tmp_path: Path):
    from hyperloom.orchestrator.tests.mock_backend import MockBackend, MockTurn, ScriptedPlan
    from hyperloom.orchestrator.loop.coordinator import AdvisoryServices, Coordinator

    state = SharedState(session_id="research-scout-readonly")
    state.specialist_rounds = [
        {
            "domain": "research_scout_specialist",
            "residual_questions": ["Does this vLLM version support the backend?"],
        }
    ]
    state.optimization_stack = [
        {"action": "explore", "variant_name": "kept-variant", "fingerprint": "f1"},
        {"action": "integrate_patch", "variant_name": "kept-patch"},
    ]
    state.save(tmp_path)
    idle = ScriptedPlan(turns=[MockTurn(intents=[])])
    backends = {
        "orchestration": MockBackend(idle),
    }
    coord = Coordinator(
        session_dir=tmp_path,
        backends=backends,
        advisory=AdvisoryServices(knowledge_plane=None),
    )

    task = await coord.phase_internal._enqueue_internal_research_scout_task(
        reason="test",
        round_id=0,
    )

    assert task.params["mode"] == "research"
    assert task.params["source_phase"] == "PRELUDE"
    assert "Does this vLLM version support the backend?" in task.params["notes"]
    assert task.params["already_proven"] == [{"name": "kept-variant", "source": ""}]
