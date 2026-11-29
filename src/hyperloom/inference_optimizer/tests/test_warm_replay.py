# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Warm-recipe replay tests (enqueue skip/enqueue paths, promote decision logic, resume safety)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any
from pathlib import Path
import subprocess

import pytest

from hyperloom.orchestrator.knowledge.knowledge_plane import KnowledgePlane
from hyperloom.inference_optimizer.session.optimization_journal import Verdict
from hyperloom.inference_optimizer.breakdown.recorder.phase_event import is_phase_transition_row
from hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches import restore_warm_kernel_snapshots
from hyperloom.orchestrator.delivery.checkout import commit_paths
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.phases import prelude_warm_settle as warm_settle_mod
from hyperloom.orchestrator.phases import prelude_warm_kernel as prelude_warm_kernel_mod
from hyperloom.orchestrator.phases.prelude import PRELUDE_ARM_DROPPED
from hyperloom.orchestrator.state.shared_state import SharedState


@dataclass
class _StubTask:
    task_id: str = "task-warm-1"
    kind: str = "replay_warm_recipe"
    params: dict = field(default_factory=dict)
    state: str = "succeeded"


@dataclass
class _StubSharedState(SharedState):
    """SharedState whose save persists the warm-replay guard so a resume can be tested against disk."""

    framework: str = "sglang"
    model_name: str = "DeepSeek-R1"
    gpu_type: str = "MI300X"
    baseline_tput: float = 600.0
    baseline_config_path: str = "/tmp/baseline.yaml"
    phase: str = "PRELUDE"
    conc: int = 64

    def save(self, session_dir=None, *args, **kwargs):
        """Persist the one-shot guard so a resume can be tested against disk.

        The guard only does its job if it survives a restart, so the stub
        writes it rather than dropping it: a branch that forgets to save is
        then a failing resume test instead of a silent replay.
        """
        if session_dir is None:
            return
        path = Path(session_dir) / "state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "warm_replay_attempted": bool(self.warm_replay_attempted),
                    "warm_replay_outcome": dict(self.warm_replay_outcome or {}),
                    "warm_replay_pending": dict(self.warm_replay_pending or {}),
                }
            ),
            encoding="utf-8",
        )


class _StubTaskRegistry:
    """Captures ``create_or_return_existing`` calls so tests can assert."""

    def __init__(self):
        self.calls: list[dict] = []

    async def find_by_idempotency_key(self, _idempotency_key: str) -> None:
        return None

    async def create_or_return_existing(self, spec):
        self.calls.append(
            {
                "kind": spec.kind,
                "params": dict(spec.params),
                "idempotency_key": spec.idempotency_key,
            }
        )
        task = _StubTask(
            task_id=f"task-{spec.idempotency_key}",
            kind=spec.kind,
            params=dict(spec.params),
        )
        return task, False


def _make_coord(
    tmp_path: Path,
    *,
    warm_start_recipe: dict | None = None,
    warm_start_context: dict | None = None,
    warm_replay_enabled: bool = True,
    warm_replay_min_confidence: float = 0.7,
    warm_replay_attempted: bool = False,
    resume_from_disk: bool = False,
) -> Coordinator:
    if resume_from_disk:
        persisted = json.loads((Path(tmp_path) / "state.json").read_text(encoding="utf-8"))
        warm_replay_attempted = bool(persisted.get("warm_replay_attempted"))
    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.shared_state = _StubSharedState(
        warm_start_recipe=warm_start_recipe or {},
        warm_start_context=warm_start_context or {},
        warm_replay_attempted=warm_replay_attempted,
    )
    coord.shared_state.warm_replay_enabled = warm_replay_enabled
    coord.shared_state.warm_replay_min_confidence = warm_replay_min_confidence
    coord.tasks = _StubTaskRegistry()
    coord.knowledge_plane = None
    coord.knowledge_plane = KnowledgePlane(recipe_kb=None)
    return coord


def _warm_recipe_t1(
    *,
    extra_server_args: str = "--attention-backend AITER",
    extra_envs: dict | None = None,
    expected_gain_pct: float = 25.0,
    confidence: float = 0.85,
    tier: str = "exact",
    sessions: list | None = None,
    what_failed: list | None = None,
) -> dict:
    """Build a fake warm_start_recipe payload; ``expected_gain_pct`` lands in ``attrs.sessions[0].gain_pct``."""
    recipe_sessions = (
        sessions
        if sessions is not None
        else [
            {"session_id": "prior-session-A", "gain_pct": expected_gain_pct, "stack_len": 1},
        ]
    )
    attrs: dict = {
        "model": "DeepSeek-R1",
        "hardware": "MI300X",
        "framework": "sglang",
        "best_config": {
            "extra_server_args": extra_server_args,
            "extra_envs": dict(extra_envs or {}),
        },
        "sessions": recipe_sessions,
    }
    if what_failed is not None:
        attrs["what_failed"] = what_failed
    return {
        "tier": tier,
        "confidence": confidence,
        "recipe": {
            "id": 1,
            "canonical_id": "recipe:deepseek-r1:sglang:mi300x",
            "kind": "recipe",
            "attrs": attrs,
        },
    }


def _warm_recipe_v2_arbor(
    *,
    extra_server_args: str = "--x",
    extra_envs: dict | None = None,
    expected_gain_pct: float = 25.0,
    tier: str = "exact",
    confidence: float = 1.0,
) -> dict:
    """v2 RecipeKB arbor shape: ``best_config`` / ``sessions`` at the TOP LEVEL of ``recipe`` (no ``attrs`` wrapper)."""
    return {
        "tier": tier,
        "confidence": confidence,
        "recipe": {
            "canonical_id": "inference:deepseek-r1:mi300x:sglang:0.4.5:fp8",
            "model": "deepseek-r1",
            "hardware": "mi300x",
            "framework": "sglang",
            "best_config": {
                "extra_server_args": extra_server_args,
                "extra_envs": dict(extra_envs or {}),
            },
            "sessions": [
                {"session_id": "prior-A", "gain_pct": expected_gain_pct, "stack_len": 1},
            ],
        },
    }


@pytest.mark.asyncio
async def test_current_recipe_replay_uses_sdk_sections_and_global_order(
    tmp_path,
    monkeypatch,
):
    warm_dir = tmp_path / "runtime" / "remote_recipe"
    refs = [
        "patch/overlays/000001/00-framework.patch",
        "patch/overlays/000002/00-explore.patch",
    ]
    targets = ["src/framework_fix.py", "src/explore_fix.py"]
    for ref, target in zip(refs, targets, strict=True):
        patch = warm_dir / "files" / ref
        patch.parent.mkdir(parents=True, exist_ok=True)
        patch.write_text(
            f"diff --git a/{target} b/{target}\n--- a/{target}\n+++ b/{target}\n@@ -1 +1 @@\n-old\n+new\n",
            encoding="utf-8",
        )
    table_ref = "kernel/gemm/table.json"
    table = warm_dir / "files" / table_ref
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("{}", encoding="utf-8")
    warm_dir.mkdir(parents=True, exist_ok=True)
    # Every overlay names the checkout it was applied into; replay places it there and refuses the record outright
    # when it cannot.
    recorded_root = tmp_path / "framework"
    (warm_dir / "recipe.json").write_text(
        json.dumps(
            {
                "knowledge_schema_version": 1,
                "record_kind": "hyperloom_recipe",
                "value": {
                    "config": {
                        "extra_server_args": "--explore --shared --framework",
                        "extra_envs": {
                            "EXPLORE": "1",
                            "SHARED": "same",
                            "FRAMEWORK": "1",
                        },
                    },
                    "patch": {
                        "patches": refs,
                        "provenance": [
                            {
                                "stack_index": 1,
                                "realized": True,
                                "complete": True,
                                "host_origin": {"apply_roots": {refs[0]: str(recorded_root)}},
                            },
                            {
                                "stack_index": 2,
                                "realized": False,
                                "complete": False,
                                "artifacts_outside_root": 3,
                                "host_origin": {"apply_roots": {refs[1]: str(recorded_root)}},
                            },
                        ],
                    },
                    "kernel": {
                        "gemm": {
                            "optimizations": [
                                {
                                    "tuned_file": table_ref,
                                    "extra_server_args": "--shared --kernel",
                                    "extra_envs": {
                                        "SHARED": "same",
                                        "KERNEL": "1",
                                    },
                                }
                            ]
                        },
                        "fusion": {},
                        "rewrite": {},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("KNOWLEDGE_STORE_MODE", "remote")
    monkeypatch.setenv("KB_DRAFT_DIR", str(tmp_path / "runtime" / "draft"))
    monkeypatch.setenv("KB_WARM_START_DIR", str(warm_dir))
    framework_root = recorded_root
    framework_root.mkdir()
    for target in targets:
        path = framework_root / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(
        "hyperloom.inference_optimizer.framework_paths.resolve_session_framework_root",
        lambda: str(framework_root),
    )
    coord = _make_coord(
        tmp_path,
        warm_start_recipe={
            "tier": "exact",
            "confidence": 1.0,
            "recipe": {
                "canonical_id": "inference:test",
                "record_kind": "hyperloom_recipe",
                "validated_gain_pct": 12.0,
            },
        },
        warm_start_context={
            "recommended_replay": {
                "extra_server_args": "--must-not-be-read",
                "patches": [{"patch_file": "legacy.patch"}],
            },
        },
    )

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is not None
    assert task.params["extra_server_args"] == "--explore --shared --framework --kernel"
    assert task.params["extra_envs"] == {
        "EXPLORE": "1",
        "SHARED": "same",
        "FRAMEWORK": "1",
        "KERNEL": "1",
    }
    assert [patch["patch_file"] for patch in task.params["patches"]] == refs
    assert task.params["required_patch_timeline"] is True
    # How the overlays were captured travels with the outcome, so a reader can tell a clean replay from one with a
    # known gap.
    assert coord.shared_state.warm_replay_outcome["overlay_provenance"] == {
        "overlays": 2,
        "realized": 1,
        "incomplete": 1,
        "artifacts_outside_root": 3,
    }


def _patch_current_column_readers(
    monkeypatch,
    tmp_path,
    *,
    patch_refs,
    config=None,
    provenance=None,
    gemm=None,
):
    """Stand in for the three column facades a current-Recipe replay reads."""
    from hyperloom.orchestrator.knowledge.agent_kb import (
        ConfigKB,
        KernelAgentKB,
        PatchKB,
    )

    paths = {}
    for index, ref in enumerate(dict.fromkeys(patch_refs)):
        path = tmp_path / f"member-{index}.patch"
        path.write_text("patch", encoding="utf-8")
        paths[ref] = path
    if gemm:
        for row in gemm.get("optimizations") or []:
            ref = str(row.get("tuned_file") or "")
            if ref and ref not in paths:
                path = tmp_path / f"member-{len(paths)}.json"
                path.write_text("{}", encoding="utf-8")
                paths[ref] = path

    class _Config:
        active = True

        def read(self):
            source = config or {}
            return {
                "extra_server_args": str(source.get("extra_server_args") or ""),
                "extra_envs": {str(k): str(v) for k, v in (source.get("extra_envs") or {}).items()},
            }

    class _Patch:
        active = True

        def read_patches(self):
            return list(patch_refs)

        def read_provenance(self):
            return list(provenance or [])

        def prior_file(self, ref):
            return paths.get(ref)

    class _Kernel:
        active = True

        def read_gemm(self):
            return dict(gemm or {})

        def read_fusion(self):
            return {}

        def read_rewrite(self):
            return {}

        def prior_file(self, ref):
            return paths.get(ref)

    monkeypatch.setattr(ConfigKB, "open", classmethod(lambda cls: _Config()))
    monkeypatch.setattr(PatchKB, "open", classmethod(lambda cls: _Patch()))
    monkeypatch.setattr(KernelAgentKB, "open", classmethod(lambda cls: _Kernel()))


@pytest.mark.asyncio
async def test_current_recipe_skips_undersized_context_for_target_workload(
    tmp_path,
    monkeypatch,
):
    _patch_current_column_readers(
        monkeypatch,
        tmp_path,
        patch_refs=[],
        config={"extra_server_args": "--context-length 6144"},
    )
    coord = _make_coord(
        tmp_path,
        warm_start_recipe={
            "tier": "exact",
            "confidence": 1.0,
            "recipe": {
                "canonical_id": "inference:test",
                "record_kind": "hyperloom_recipe",
                "validated_gain_pct": 12.0,
            },
        },
    )
    coord.shared_state.isl = 8192
    coord.shared_state.osl = 1024
    coord.shared_state.max_model_len = 32768

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is None
    assert coord.tasks.calls == []
    assert coord.shared_state.warm_replay_outcome["status"] == "skipped"
    assert "context_length=6144 < isl+osl=9216" in (coord.shared_state.warm_replay_outcome["reason"])


@pytest.mark.asyncio
async def test_legacy_recipe_skips_undersized_context_for_target_workload(
    tmp_path,
):
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(extra_server_args="--context-length 6144 --watchdog-timeout 1800"),
    )
    coord.shared_state.isl = 8192
    coord.shared_state.osl = 1024
    coord.shared_state.max_model_len = 32768

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is None
    assert coord.tasks.calls == []
    assert coord.shared_state.warm_replay_outcome["status"] == "skipped"
    assert "context_length=6144 < isl+osl=9216" in (coord.shared_state.warm_replay_outcome["reason"])


@pytest.mark.asyncio
async def test_warm_replay_does_not_misclassify_preflight_code_bug(
    tmp_path,
    monkeypatch,
):
    from hyperloom.inference_optimizer import grid_server_args

    def _bug(*_args, **_kwargs):
        raise AttributeError("preflight implementation bug")

    monkeypatch.setattr(
        grid_server_args,
        "validate_warm_replay_context_length",
        _bug,
    )
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(),
    )

    with pytest.raises(AttributeError, match="preflight implementation bug"):
        await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert coord.tasks.calls == []
    assert "reason" not in coord.shared_state.warm_replay_outcome


@pytest.mark.asyncio
async def test_current_recipe_patch_skips_when_an_overlay_records_no_root(
    tmp_path,
    monkeypatch,
):
    """A record that cannot name its checkout is skipped whole, never searched for."""
    _patch_current_column_readers(
        monkeypatch,
        tmp_path,
        patch_refs=["patch/overlays/000000/00-p.patch"],
    )
    coord = _make_coord(
        tmp_path,
        warm_start_recipe={
            "tier": "exact",
            "confidence": 1.0,
            "recipe": {
                "canonical_id": "inference:test",
                "record_kind": "hyperloom_recipe",
            },
        },
    )
    prepared = 0

    async def _prepare(*_args, **_kwargs):
        nonlocal prepared
        prepared += 1
        return {"status": "prepared"}

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is None
    assert prepared == 0
    assert coord.shared_state.warm_replay_outcome["status"] == "skipped"
    assert coord.shared_state.warm_replay_outcome["reason"] == "framework_apply_root_missing"


def test_current_recipe_patch_refs_must_be_unique(tmp_path, monkeypatch):
    """One ref applied twice would replay the same overlay twice."""
    ref = "patch/overlays/000000/00-a.patch"
    _patch_current_column_readers(monkeypatch, tmp_path, patch_refs=[ref, ref])
    coord = _make_coord(tmp_path)

    with pytest.raises(ValueError, match="duplicate"):
        coord.phase_prelude._read_current_recipe_replay()


def test_current_recipe_fails_when_a_patch_artifact_is_unavailable(tmp_path, monkeypatch):
    _patch_current_column_readers(monkeypatch, tmp_path, patch_refs=[])
    coord = _make_coord(tmp_path)
    from hyperloom.orchestrator.knowledge.agent_kb import PatchKB

    monkeypatch.setattr(
        PatchKB,
        "open",
        classmethod(
            lambda cls: type(
                "_Missing",
                (),
                {
                    "active": True,
                    "read_patches": lambda self: ["patch/overlays/000000/00-gone.patch"],
                    "read_provenance": lambda self: [],
                    "prior_file": lambda self, ref: None,
                },
            )()
        ),
    )

    with pytest.raises(ValueError, match="artifact is unavailable"):
        coord.phase_prelude._read_current_recipe_replay()


@pytest.mark.asyncio
async def test_current_kernel_conflict_fails_before_preparation(
    tmp_path,
    monkeypatch,
):
    _patch_current_column_readers(
        monkeypatch,
        tmp_path,
        patch_refs=[],
        config={"extra_envs": {"SHARED": "recipe"}},
        gemm={
            "optimizations": [
                {
                    "tuned_file": "kernel/gemm/table.json",
                    "extra_envs": {"SHARED": "kernel"},
                }
            ]
        },
    )
    coord = _make_coord(
        tmp_path,
        warm_start_recipe={
            "tier": "exact",
            "confidence": 1.0,
            "recipe": {
                "canonical_id": "inference:test",
                "record_kind": "hyperloom_recipe",
            },
        },
    )
    prepared = 0

    async def _prepare(*_args, **_kwargs):
        nonlocal prepared
        prepared += 1
        return {"status": "prepared"}

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is None
    assert prepared == 0
    assert "env conflict for SHARED" in coord.shared_state.warm_replay_outcome["reason"]


@pytest.mark.asyncio
async def test_current_history_only_view_never_auto_replays(tmp_path):
    coord = _make_coord(
        tmp_path,
        warm_start_recipe={
            "tier": "exact",
            "confidence": 1.0,
            "recipe": {
                "canonical_id": "inference:test",
                "record_kind": "hyperloom_recipe",
                "replayable": False,
                "replay_disabled_reason": "legacy_history_only",
                "what_worked": [{"description": "old win"}],
            },
        },
    )
    prepared = 0

    async def _prepare(*_args, **_kwargs):
        nonlocal prepared
        prepared += 1
        return {"status": "prepared"}

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is None
    assert prepared == 0
    assert coord.shared_state.warm_replay_outcome == {
        "status": "skipped",
        "reason": "legacy_history_only",
        "view_source": "",
    }


@pytest.mark.asyncio
async def test_warm_replay_skips_when_disabled_by_flag(tmp_path):
    """``--no-warm-replay`` → skip + flip the one-shot guard so a flag-less resume can't trigger replay."""
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(),
        warm_replay_enabled=False,
    )
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is None
    assert coord.shared_state.warm_replay_outcome["status"] == "skipped"
    assert "disabled_by_flag" in coord.shared_state.warm_replay_outcome["reason"]
    assert coord.tasks.calls == []
    assert coord.shared_state.warm_replay_attempted is True


@pytest.mark.asyncio
async def test_warm_replay_resume_with_lost_disable_flag_is_still_blocked(
    tmp_path,
):
    """Resume safety: after a disabled launch flips warm_replay_attempted, a flag-less resume still short-circuits.

    The second coordinator reads the guard back off disk rather than being
    handed it, so a refusal that never persisted fails here.
    """
    coord1 = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(),
        warm_replay_enabled=False,
    )
    await coord1.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert coord1.shared_state.warm_replay_attempted is True
    coord2 = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(),
        warm_replay_enabled=True,
        resume_from_disk=True,
    )
    task = await coord2.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is None
    assert coord2.tasks.calls == []


@pytest.mark.asyncio
async def test_warm_replay_skips_when_already_attempted(tmp_path):
    """Resume safety: a prior boot already ran the replay; no second enqueue."""
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(),
        warm_replay_attempted=True,
    )
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is None
    assert coord.tasks.calls == []


@pytest.mark.asyncio
async def test_warm_replay_skips_when_no_warm_start_recipe(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe={})
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is None
    assert coord.shared_state.warm_replay_attempted is True
    assert coord.shared_state.warm_replay_outcome["status"] == "skipped"
    assert coord.shared_state.warm_replay_outcome["reason"] == "no_warm_start_recipe"


@pytest.mark.asyncio
async def test_warm_replay_skips_when_confidence_below_threshold(tmp_path):
    """Only T1/T2 fire by default; lower-tier hits aren't worth a verify spend."""
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(
            confidence=0.55,
            tier="T3_same_family",
        ),
    )
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is None
    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "skipped"
    assert "below_threshold" in outcome["reason"]
    assert outcome["warm_recipe_tier"] == "T3_same_family"


@pytest.mark.asyncio
async def test_warm_replay_skips_when_best_config_empty(tmp_path):
    """A seed-only recipe (no actual args) isn't worth replaying."""
    recipe = _warm_recipe_t1(extra_server_args="", extra_envs={})
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is None
    assert coord.shared_state.warm_replay_outcome["reason"] == "best_config_empty"


def _vllm_baseline(
    tmp_path: Path, coord: Coordinator, args: str = "--kv-cache-dtype fp8 --enable-prefix-caching --max-num-seqs 64"
) -> None:
    """Point the stub at a real vLLM baseline config launching ``args``, which the replay would be appended to."""
    config = tmp_path / "baseline_config.with_envs.yaml"
    config.write_text(
        json.dumps(
            {
                "benchmark": {
                    "framework": "vllm",
                    "envs": {
                        "VLLM_ROCM_USE_AITER": "1",
                        "EXTRA_VLLM_ARGS": args,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    coord.shared_state.framework = "vllm"
    coord.shared_state.baseline_config_path = str(config)


@pytest.mark.asyncio
async def test_warm_replay_skips_a_recipe_that_restates_the_baseline(tmp_path):
    """A recipe whose every arg and env the baseline already sets would measure the baseline again, for a full round."""
    recipe = _warm_recipe_t1(
        extra_server_args="--kv-cache-dtype fp8 --enable-prefix-caching",
        extra_envs={"VLLM_ROCM_USE_AITER": "1"},
    )
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    _vllm_baseline(tmp_path, coord)

    assert await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0) is None

    assert coord.tasks.calls == []
    outcome = coord.shared_state.warm_replay_outcome
    assert (outcome["status"], outcome["reason"]) == ("skipped", "restates_baseline")
    persisted = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert persisted["warm_replay_attempted"] is True


@pytest.mark.asyncio
async def test_warm_replay_skips_a_recipe_an_agentx_baseline_already_launches_with(tmp_path):
    """AgentX carries the baseline's server args in its launch overrides, not in ``benchmark.envs``."""
    recipe = _warm_recipe_t1(extra_server_args="--kv-cache-dtype fp8", extra_envs={"SGLANG_TEST": "1"})
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    config = tmp_path / "baseline_config.with_envs.yaml"
    launch = {"version": 1, "append_args": ["--kv-cache-dtype", "fp8"], "env": {"SGLANG_TEST": "1"}}
    config.write_text(
        json.dumps(
            {
                "benchmark": {
                    "framework": "sglang",
                    "model": "Qwen/Qwen3-0.6B",
                    "agentx": {"enabled": True, "mode": "canonical", "launch_overrides": launch},
                    "envs": {"TP": "1", "EP_SIZE": "1", "CONC": "8"},
                }
            }
        ),
        encoding="utf-8",
    )
    coord.shared_state.baseline_config_path = str(config)

    assert await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0) is None

    assert coord.tasks.calls == []
    outcome = coord.shared_state.warm_replay_outcome
    assert (outcome["status"], outcome["reason"]) == ("skipped", "restates_baseline")


@pytest.mark.asyncio
async def test_warm_replay_runs_a_recipe_that_changes_the_baseline(tmp_path):
    """One setting the baseline does not hold is enough for the replay to run."""
    recipe = _warm_recipe_t1(extra_server_args="--kv-cache-dtype fp8 --max-num-seqs 128")
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    _vllm_baseline(tmp_path, coord)

    assert await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0) is not None

    assert [call["params"]["extra_server_args"] for call in coord.tasks.calls] == [
        "--kv-cache-dtype fp8 --max-num-seqs 128"
    ]


_NGRAM_GPU_DRAFT = '--speculative-config {"method":"ngram_gpu","num_speculative_tokens":2,"prompt_lookup_max":5}'


@pytest.mark.asyncio
async def test_warm_replay_skips_a_recipe_that_introduces_a_copying_draft(tmp_path):
    """A recipe whose best config adds a context-copying draft would carry it into current_best on a synthetic run."""
    recipe = _warm_recipe_t1(extra_server_args=f"--max-num-seqs 128 {_NGRAM_GPU_DRAFT}")
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    _vllm_baseline(tmp_path, coord)

    assert await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0) is None

    assert coord.tasks.calls == []
    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "skipped"
    assert outcome["reason"].startswith("speculative_context_copy_on_synthetic: ")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("benchmark_mode", "baseline_args"),
    [
        pytest.param("agentx", "--max-num-seqs 64", id="agentx"),
        pytest.param("synthetic", f"--max-num-seqs 64 {_NGRAM_GPU_DRAFT}", id="draft-the-baseline-runs"),
    ],
)
async def test_warm_replay_runs_a_copying_draft_the_rule_does_not_cover(tmp_path, benchmark_mode, baseline_args):
    recipe = _warm_recipe_t1(extra_server_args=f"--max-num-seqs 128 {_NGRAM_GPU_DRAFT}")
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    _vllm_baseline(tmp_path, coord, baseline_args)
    coord.shared_state.benchmark_mode = benchmark_mode

    assert await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0) is not None

    assert len(coord.tasks.calls) == 1


@pytest.mark.asyncio
async def test_warm_replay_runs_restated_args_that_carry_a_code_patch(tmp_path):
    """The patch is the change, and the argv cannot show it."""
    framework_root = tmp_path / "vllm"
    framework_root.mkdir()
    context = {
        "status": "hit",
        "match": {"tier": "exact", "confidence": 0.85, "source": "gbrain"},
        "recommended_replay": {
            "extra_server_args": "--kv-cache-dtype fp8",
            "extra_envs": {},
            "expected_gain_pct": 25.0,
            "patches": [{"patch_file": "p.patch", "framework_root": str(framework_root)}],
        },
    }
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1(), warm_start_context=context)
    _vllm_baseline(tmp_path, coord)

    assert await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0) is not None

    assert [len(call["params"]["patches"]) for call in coord.tasks.calls] == [1]


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"warm_start_recipe": {}}, id="no_warm_start_recipe"),
        pytest.param({"warm_start_recipe": _warm_recipe_t1(), "warm_replay_enabled": False}, id="disabled_by_flag"),
        pytest.param(
            {"warm_start_recipe": _warm_recipe_t1(confidence=0.55, tier="T3_same_family")},
            id="confidence_below_threshold",
        ),
        pytest.param(
            {"warm_start_recipe": _warm_recipe_t1(extra_server_args="", extra_envs={})},
            id="best_config_empty",
        ),
    ],
)
@pytest.mark.asyncio
async def test_every_refusal_persists_the_one_shot_guard(tmp_path, kwargs):
    """A refusal that stays in memory would replay after a restart."""
    coord = _make_coord(tmp_path, **kwargs)

    assert await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0) is None

    persisted = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert persisted["warm_replay_attempted"] is True
    assert persisted["warm_replay_outcome"]["reason"]


@pytest.mark.asyncio
async def test_warm_replay_enqueues_with_warm_best_config_args_envs(tmp_path):
    """Happy path: a high-confidence T1 hit creates a task carrying the warm config in ``params``."""
    recipe = _warm_recipe_t1(
        extra_server_args="--attention-backend AITER --kv-cache-dtype fp8",
        extra_envs={"VLLM_ROCM_USE_AITER": "1"},
        expected_gain_pct=25.0,
    )
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is not None
    assert task.kind == "replay_warm_recipe"
    assert len(coord.tasks.calls) == 1
    call = coord.tasks.calls[0]
    assert call["kind"] == "replay_warm_recipe"
    assert call["idempotency_key"] == "warm-replay-prelude"
    params = call["params"]
    assert params["extra_server_args"] == "--attention-backend AITER --kv-cache-dtype fp8"
    assert params["extra_envs"] == {"VLLM_ROCM_USE_AITER": "1"}
    assert params["config_path"] == "/tmp/baseline.yaml"
    assert params["warm_expected_gain_pct"] == 25.0
    assert params["warm_recipe_tier"] == "exact"
    assert params["warm_recipe_conf"] == 0.85
    assert params["baseline_tput_anchor"] == 600.0
    assert coord.shared_state.warm_replay_attempted is True
    assert coord.shared_state.warm_replay_outcome["status"] == "in_flight"
    assert coord.shared_state.warm_replay_outcome["replay_task_id"] == task.task_id


@pytest.mark.asyncio
async def test_warm_replay_enqueues_with_v2_arbor_top_level_best_config(tmp_path):
    """Regression: warm-replay must read best_config from the v2 arbor TOP LEVEL, else it skips with best_config_empty."""
    recipe = _warm_recipe_v2_arbor(
        extra_server_args="--attention-backend AITER",
        extra_envs={"VLLM_ROCM_USE_AITER": "1"},
        expected_gain_pct=25.0,
    )
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is not None, "v2 arbor top-level best_config not read"
    params = coord.tasks.calls[0]["params"]
    assert params["extra_server_args"] == "--attention-backend AITER"
    assert params["extra_envs"] == {"VLLM_ROCM_USE_AITER": "1"}
    assert params["warm_expected_gain_pct"] == 25.0


@pytest.mark.asyncio
async def test_warm_replay_prefers_warm_start_context_recommended_replay(tmp_path):
    """status=hit WarmStartContext: warm-replay launches from its ``recommended_replay`` champion (args/envs) over the raw recipe row."""
    recipe = _warm_recipe_t1(
        extra_server_args="--from-recipe-row",
        extra_envs={"RECIPE": "1"},
        expected_gain_pct=25.0,
    )
    context = {
        "status": "hit",
        "match": {"tier": "exact", "confidence": 0.85, "source": "gbrain"},
        "recommended_replay": {
            "extra_server_args": "--from-context --cuda-graph-max-bs 256",
            "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
            "expected_gain_pct": 25.0,
            "best_throughput": 5430.9,
            "donor_canonical_id": "inference:donor:h:f:v:p",
            "donor_model": "donor-model",
            "donor_session_id": "donor-session",
            "donor_family_tags": ["moe"],
            "donor_gain_pct": 25.0,
            "donor_breakdown_link": "https://example.test/session/donor-session",
        },
    }
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=recipe,
        warm_start_context=context,
    )
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is not None
    params = coord.tasks.calls[0]["params"]
    assert params["extra_server_args"] == "--from-context --cuda-graph-max-bs 256"
    assert params["extra_envs"] == {"VLLM_ROCM_USE_AITER": "1"}
    assert coord.shared_state.warm_replay_outcome["donor_model"] == "donor-model"
    assert coord.shared_state.warm_replay_outcome["donor_session_id"] == "donor-session"
    assert coord.shared_state.warm_replay_outcome["donor_family_tags"] == ["moe"]


@pytest.mark.asyncio
async def test_warm_replay_falls_back_to_recipe_when_context_not_hit(tmp_path):
    """A non-hit (e.g. seed_only) WarmStartContext must NOT override the recipe-derived champion."""
    recipe = _warm_recipe_t1(
        extra_server_args="--from-recipe-row",
        extra_envs={"RECIPE": "1"},
        expected_gain_pct=25.0,
    )
    context = {"status": "seed_only", "recommended_replay": {}}
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=recipe,
        warm_start_context=context,
    )
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert task is not None
    params = coord.tasks.calls[0]["params"]
    assert params["extra_server_args"] == "--from-recipe-row"
    assert params["extra_envs"] == {"RECIPE": "1"}


def test_promote_warm_replay_reproduced_pushes_stack_and_updates_gain(
    tmp_path,
):
    """When measured gain ≥ expected × min_reproduce, push the warm config onto the stack and bump the validated gain."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "warm_recipe_tier": "exact",
        "warm_recipe_conf": 0.85,
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }
    task = _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
            "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
        }
    )
    # Measured 23% gain (600 -> 738), above the 20% threshold.
    result = {"status": "succeeded", "output_throughput": 738.0}
    coord.phase_prelude.promote_warm_replay(result, task=task)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "reproduced"
    assert outcome["actual_gain_pct"] == 23.0
    assert outcome["throughput_after"] == 738.0
    assert len(coord.shared_state.optimization_stack) == 1
    entry = coord.shared_state.optimization_stack[0]
    assert entry["action"] == "replay_warm_recipe"
    assert entry["extra_server_args"] == "--attention-backend AITER"
    assert entry["extra_envs"] == {"VLLM_ROCM_USE_AITER": "1"}
    assert entry["tput"] == 738.0
    assert coord.shared_state.gain_per_stack_entry == [23.0]
    assert coord.shared_state.cumulative_gain_validated == 23.0
    assert coord.shared_state.cumulative_gain_validated_ts
    assert coord.shared_state.cumulative_gain_validated_stack_len == 1
    assert coord.shared_state.current_best["action"] == "replay_warm_recipe"
    assert coord.shared_state.current_best["tput"] == 738.0


def test_promote_warm_replay_reproduced_with_envs_only_pushes_stack(tmp_path):
    """Envs alone are a configuration to replay: a replay whose params carry no server args is still adopted."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }
    task = _StubTask(params={"extra_envs": {"VLLM_ROCM_USE_AITER": "1"}, "baseline_tput_anchor": 600.0})

    coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": 738.0}, task=task)

    assert coord.shared_state.warm_replay_outcome["status"] == "reproduced"
    assert len(coord.shared_state.optimization_stack) == 1
    entry = coord.shared_state.optimization_stack[0]
    assert entry["extra_server_args"] == ""
    assert entry["extra_envs"] == {"VLLM_ROCM_USE_AITER": "1"}


def test_promote_warm_replay_refused_by_the_lift_is_not_reproduced(tmp_path):
    """A replay that beats the baseline but not the adopted configuration is not adopted.

    Reached when a pre-baseline enablement patch already holds current_best: the
    keep threshold is judged against the baseline, the lift against current_best.
    """
    from hyperloom.inference_optimizer.session.optimization_journal import OUTCOME_KEEP, Verdict

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    prior_best = {"action": "explore", "tput": 800.0, "extra_server_args": "", "extra_envs": {}}
    coord.shared_state.current_best = dict(prior_best)
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "warm_recipe_tier": "exact",
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }
    rollbacks: list[str] = []
    coord.phase_prelude.rollback_combined_warm = (  # type: ignore[method-assign]
        lambda result, task: rollbacks.append(task.task_id) or {"ok": True, "errors": []}
    )
    task = _StubTask(params={"extra_server_args": "--attention-backend AITER"})

    # +23% over the 600 baseline, but under the 800 current_best.
    verdict = coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": 738.0}, task=task)

    outcome = coord.shared_state.warm_replay_outcome
    assert verdict is Verdict.REVERTED
    assert outcome["status"] == "drift"
    assert "current_best refused" in outcome["reason"]
    assert outcome["kernel"]["status"] == "reverted"
    assert rollbacks == [task.task_id]
    assert coord.shared_state.optimization_stack == []
    assert coord.shared_state.current_best == prior_best
    assert coord.shared_state.cumulative_gain_validated == 0.0
    assert coord.shared_state.cumulative_gain_validated_ts == ""
    journal = coord.recipe_journal.ensure_journal()
    assert not [e for e in journal.entries if e.outcome == OUTCOME_KEEP]


def test_promote_warm_replay_reports_its_verdict(tmp_path):
    from hyperloom.inference_optimizer.session.optimization_journal import Verdict

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {"status": "in_flight", "expected_gain_pct": 25.0}
    task = _StubTask(params={"extra_server_args": "--attention-backend AITER"})

    assert coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": 738.0}, task=task) is (
        Verdict.ADOPTED
    )

    failed = _make_coord(tmp_path / "failed", warm_start_recipe=_warm_recipe_t1())
    failed.shared_state.warm_replay_outcome = {"status": "in_flight"}
    assert failed.phase_prelude.promote_warm_replay({"status": "failed", "error": "boom"}, task=task) is Verdict.FAILED


def test_promote_warm_replay_keeps_prebaseline_enablement_as_zero_gain_anchor(
    tmp_path,
):
    """A PRELUDE enablement config stays reproducible but contributes no gain."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.optimization_stack = [
        {
            "action": "integrate_patch",
            "baseline_enablement": True,
            "attribution_eligible": False,
            "tput": 600.0,
        }
    ]
    coord.shared_state.gain_per_stack_entry = [None]
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
    }

    coord.phase_prelude.promote_warm_replay(
        {"status": "succeeded", "output_throughput": 738.0},
        task=_StubTask(params={"extra_server_args": "--attention-backend AITER"}),
    )

    assert [entry["action"] for entry in coord.shared_state.optimization_stack] == [
        "integrate_patch",
        "replay_warm_recipe",
    ]
    assert coord.shared_state.gain_per_stack_entry == [None, 23.0]
    assert coord.shared_state.cumulative_gain_validated == 23.0
    assert coord.shared_state.cumulative_gain_validated_stack_len == 2


def test_promote_warm_replay_rejected_by_failed_quality_gate(tmp_path):
    """A faster warm config that FAILS the image-quality gate vs the baseline reference must NOT be promoted (no stack push, no current_best), even though its throughput beats baseline."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "warm_recipe_tier": "exact",
        "warm_recipe_conf": 0.85,
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }
    task = _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
            "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
        }
    )
    # +23% throughput but the quality gate FAILED (mse above the ceiling).
    result = {
        "status": "succeeded",
        "output_throughput": 738.0,
        "quality_gate": {
            "passed": False,
            "mse": 0.0295,
            "mse_max": 0.002,
            "ssim": 1.0,
            "lpips": 0.0,
        },
    }
    coord.phase_prelude.promote_warm_replay(result, task=task)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "quality_failed"
    assert outcome["quality_gate"]["passed"] is False
    assert coord.shared_state.optimization_stack == []
    assert coord.shared_state.current_best == {}
    assert coord.shared_state.cumulative_gain_validated == 0.0


@pytest.mark.parametrize(
    "result",
    [
        {"status": "failed", "error": "launch failed"},
        {"status": "succeeded", "output_throughput": 0.0},
        {
            "status": "succeeded",
            "output_throughput": 700.0,
            "quality_gate": {"passed": False},
        },
        {"status": "succeeded", "output_throughput": 600.0},
    ],
)
def test_all_revert_branches_retain_pending_on_rollback_failure(
    tmp_path,
    result,
):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_pending = {"task_id": "warm"}
    coord.shared_state.warm_replay_outcome = {"status": "in_flight"}
    coord.phase_prelude.rollback_combined_warm = (  # type: ignore[method-assign]
        lambda *_args: {"ok": False, "errors": ["restore failed"]}
    )
    task = _StubTask(
        params={
            "baseline_tput_anchor": 600.0,
            "extra_server_args": "--warm",
        }
    )

    coord.phase_prelude.promote_warm_replay(result, task=task)

    assert coord.shared_state.warm_replay_outcome["status"] == "rollback_failed"
    assert coord.shared_state.warm_replay_pending == {"task_id": "warm"}
    assert coord.shared_state.stop_reason == "warm_replay_rollback_failed"


def test_promote_warm_replay_passes_quality_gate_is_promoted(tmp_path):
    """A warm config that beats baseline AND clears the quality gate (mse within the ceiling) is promoted normally."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }
    task = _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
            "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
        }
    )
    result = {
        "status": "succeeded",
        "output_throughput": 738.0,
        "quality_gate": {"passed": True, "mse": 0.0005, "mse_max": 0.002},
    }
    coord.phase_prelude.promote_warm_replay(result, task=task)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "reproduced"
    assert len(coord.shared_state.optimization_stack) == 1
    assert coord.shared_state.current_best["action"] == "replay_warm_recipe"


def test_promote_warm_replay_double_run_uses_hot_measure_round(tmp_path):
    """Double-run replay uses the hot measure round for gain/current_best."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "warm_recipe_tier": "exact",
        "warm_recipe_conf": 0.85,
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }
    task = _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
            "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
        }
    )
    result = {
        "status": "succeeded",
        "output_throughput": 738.0,
        "warmup_round_tput": 690.0,
    }
    coord.phase_prelude.promote_warm_replay(result, task=task)

    cb = coord.shared_state.current_best
    assert cb["action"] == "replay_warm_recipe"
    assert cb["tput"] == 738.0
    # The measured rounds are audit metadata on the stack entry, not config.
    assert "hot_tput" not in cb
    assert "cold_tput" not in cb
    entry = coord.shared_state.optimization_stack[0]
    assert entry["tput"] == 738.0
    assert entry["hot_tput"] == 738.0
    assert entry["cold_tput"] == 690.0
    assert entry["gain_pct"] == 23.0
    assert coord.shared_state.cumulative_gain_validated == 23.0


def test_promote_warm_replay_adopts_on_any_positive_gain(tmp_path):
    """Any replay tput above baseline seeds the stack, even below the historical reproduce bar."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
        "warm_recipe_tier": "exact",
    }
    task = _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
            "baseline_tput_anchor": 600.0,
        }
    )
    # +10% vs baseline; below the historical bar but still adopted.
    result = {"status": "succeeded", "output_throughput": 660.0}
    coord.phase_prelude.promote_warm_replay(result, task=task)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "reproduced"
    assert outcome["actual_gain_pct"] == 10.0
    assert len(coord.shared_state.optimization_stack) == 1
    assert coord.shared_state.current_best["action"] == "replay_warm_recipe"


def _settle_replay_measuring(tmp_path, *, tput: float, expected_tput: float | None, expected_gain_pct: float = 25.0):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    outcome = {"status": "in_flight", "expected_gain_pct": expected_gain_pct, "warm_recipe_tier": "exact"}
    if expected_tput is not None:
        outcome["expected_tput"] = expected_tput
    coord.shared_state.warm_replay_outcome = outcome
    task = _StubTask(params={"extra_server_args": "--attention-backend AITER", "baseline_tput_anchor": 600.0})
    coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": tput}, task=task)
    return coord


def test_a_replay_far_below_the_recorded_throughput_is_adopted_and_flagged(tmp_path, caplog):
    """660 tok/s against a recorded 800 still seeds the stack, and the shortfall is on the outcome and in the log."""
    with caplog.at_level("WARNING"):
        coord = _settle_replay_measuring(tmp_path, tput=660.0, expected_tput=800.0)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "reproduced"
    assert outcome["below_expected_throughput"] is True
    assert len(coord.shared_state.optimization_stack) == 1
    assert any("below the recipe's recorded throughput" in record.getMessage() for record in caplog.records)


def test_a_replay_near_the_recorded_throughput_is_not_flagged(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        coord = _settle_replay_measuring(tmp_path, tput=660.0, expected_tput=700.0)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "reproduced"
    assert "below_expected_throughput" not in outcome
    assert not any("below the recipe's recorded throughput" in record.getMessage() for record in caplog.records)


def test_a_replay_that_reaches_the_recorded_throughput_is_not_flagged_when_its_gain_is_small(tmp_path):
    """The session's baseline is higher than the donor's, so +10% is all that is left to gain over it."""
    coord = _settle_replay_measuring(tmp_path, tput=660.0, expected_tput=650.0, expected_gain_pct=42.6)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "reproduced"
    assert "below_expected_throughput" not in outcome


def test_a_replay_without_a_recorded_throughput_is_not_flagged(tmp_path):
    coord = _settle_replay_measuring(tmp_path, tput=660.0, expected_tput=None)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "reproduced"
    assert "below_expected_throughput" not in outcome


@pytest.mark.asyncio
async def test_warm_replay_records_the_recipe_throughput_it_is_judged_against(tmp_path):
    recipe = _warm_recipe_t1()
    recipe["recipe"]["attrs"]["best_throughput"] = 5430.9
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is not None
    assert coord.tasks.calls[0]["params"]["warm_expected_tput"] == 5430.9
    assert coord.shared_state.warm_replay_outcome["expected_tput"] == 5430.9


@pytest.mark.asyncio
async def test_a_recipe_from_a_non_exact_match_has_no_recorded_throughput_to_be_judged_against(tmp_path):
    recipe = _warm_recipe_t1(tier="same_arch_class")
    recipe["recipe"]["attrs"]["best_throughput"] = 5430.9
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is not None
    assert coord.tasks.calls[0]["params"]["warm_expected_tput"] == 0.0
    assert coord.shared_state.warm_replay_outcome["expected_tput"] == 0.0


@pytest.mark.asyncio
async def test_a_recommended_replay_from_a_non_exact_match_has_no_recorded_throughput_to_be_judged_against(tmp_path):
    recipe = _warm_recipe_t1(tier="same_arch_class")
    context = {
        "status": "hit",
        "match": {"tier": "same_arch_class", "confidence": 0.85, "source": "gbrain"},
        "recommended_replay": {
            "extra_server_args": "--from-donor",
            "extra_envs": {},
            "expected_gain_pct": 25.0,
            "best_throughput": 5430.9,
            "config_tier": "self",
            "donor_model": "donor-model",
        },
    }
    coord = _make_coord(tmp_path, warm_start_recipe=recipe, warm_start_context=context)

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is not None
    assert coord.tasks.calls[0]["params"]["warm_expected_tput"] == 0.0


@pytest.mark.asyncio
async def test_an_exact_recommended_replay_records_its_throughput(tmp_path):
    recipe = _warm_recipe_t1()
    context = {
        "status": "hit",
        "match": {"tier": "exact", "confidence": 0.85, "source": "gbrain"},
        "recommended_replay": {
            "extra_server_args": "--from-context",
            "extra_envs": {},
            "expected_gain_pct": 25.0,
            "best_throughput": 5430.9,
            "config_tier": "self",
        },
    }
    coord = _make_coord(tmp_path, warm_start_recipe=recipe, warm_start_context=context)

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is not None
    assert coord.tasks.calls[0]["params"]["warm_expected_tput"] == 5430.9


def test_promote_warm_replay_no_gain_is_drift(tmp_path):
    """Zero or negative measured gain → ``drift``, no stack push."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
        "warm_recipe_tier": "exact",
    }
    task = _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
            "baseline_tput_anchor": 600.0,
        }
    )
    result = {"status": "succeeded", "output_throughput": 600.0}
    coord.phase_prelude.promote_warm_replay(result, task=task)

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "drift"
    assert coord.shared_state.optimization_stack == []
    assert coord.shared_state.cumulative_gain_validated == 0.0


def test_promote_warm_replay_failed_records_outcome(tmp_path):
    """Subprocess failure → tag as ``failed`` with the error_class verbatim."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
    }
    result = {
        "status": "failed",
        "error_class": "crash",
        "error": "GPU OOM during prefill",
    }
    coord.phase_prelude.promote_warm_replay(result, task=_StubTask())

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "failed"
    assert outcome["error_class"] == "crash"
    assert "GPU OOM" in outcome["reason"]
    assert coord.shared_state.optimization_stack == []


def test_a_failed_replay_whose_rollback_fails_reports_only_the_rollback(tmp_path, caplog):
    """The trees did not come back, so the account is the restore errors, not the class the task failed under."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {"status": "in_flight", "expected_gain_pct": 25.0}
    coord.phase_prelude.rollback_combined_warm = (  # type: ignore[method-assign]
        lambda result, task: {"ok": False, "errors": ["could not restore vllm"]}
    )

    with caplog.at_level("INFO"):
        coord.phase_prelude.promote_warm_replay(
            {"status": "failed", "error_class": "crash", "error": "GPU OOM during prefill"},
            task=_StubTask(),
        )

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "rollback_failed"
    assert outcome["reason"] == "combined warm replay rollback failed"
    assert outcome["rollback"]["errors"] == ["could not restore vllm"]
    assert "error_class" not in outcome
    assert coord.shared_state.stop_reason == "warm_replay_rollback_failed"
    assert "warm-replay failed" not in caplog.text


# A FAILED replay_warm_recipe must route to promote_warm_replay (which clears in_flight); otherwise PRELUDE never
# exits.
def test_failed_replay_is_routed_to_promote_not_unpromotable(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    assert (
        coord.writeback.is_promotable_result(
            "replay_warm_recipe",
            {"status": "failed", "error_class": "crash"},
        )
        is True
    ), "failed replay must route to promote_warm_replay so the in_flight flag is cleared; otherwise PRELUDE never exits"
    assert (
        coord.writeback.is_promotable_result(
            "replay_warm_recipe",
            {"status": "succeeded", "output_throughput": 700.0},
        )
        is True
    )


def test_multi_file_kernel_targets_share_one_framework_root(
    tmp_path,
    monkeypatch,
):
    coord = _make_coord(tmp_path)
    framework_root = tmp_path / "framework"
    existing = framework_root / "python/sglang/srt/models/qwen3.py"
    added = framework_root / "python/sglang/srt/models/qwen3_fused_ops.py"
    existing.parent.mkdir(parents=True)
    existing.write_text("original\n", encoding="utf-8")
    patch = tmp_path / "fusion.patch"
    patch.write_text(
        "diff --git a/python/sglang/srt/models/qwen3.py "
        "b/python/sglang/srt/models/qwen3.py\n"
        "--- a/python/sglang/srt/models/qwen3.py\n"
        "+++ b/python/sglang/srt/models/qwen3.py\n"
        "@@ -1 +1 @@\n"
        "-original\n"
        "+patched\n"
        "diff --git a/python/sglang/srt/models/qwen3_fused_ops.py "
        "b/python/sglang/srt/models/qwen3_fused_ops.py\n"
        "--- /dev/null\n"
        "+++ b/python/sglang/srt/models/qwen3_fused_ops.py\n"
        "@@ -0,0 +1 @@\n"
        "+new\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hyperloom.inference_optimizer.framework_paths.resolve_session_framework_root",
        lambda: str(framework_root),
    )

    targets = coord.phase_prelude._resolve_kernel_target_paths(
        {
            "patch_path": str(patch),
            "apply_root": str(framework_root),
        }
    )

    assert targets == [str(existing), str(added)]


_KERNEL_PATCH = (
    "diff --git a/src/kernel.py b/src/kernel.py\n--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-old\n+new\n"
)


def _recorded_kernel(tmp_path, recorded_root):
    """A one-file kernel patch and the file it rewrites under ``recorded_root``."""
    target = recorded_root / "src/kernel.py"
    target.parent.mkdir(parents=True)
    target.write_text("old\n", encoding="utf-8")
    patch = tmp_path / "kernel.patch"
    patch.write_text(_KERNEL_PATCH, encoding="utf-8")
    return patch, target


def _session_framework_root(monkeypatch, root) -> None:
    monkeypatch.setattr(
        "hyperloom.inference_optimizer.framework_paths.resolve_session_framework_root",
        lambda: str(root) if root else "",
    )


def test_kernel_target_is_placed_under_the_recorded_root_not_the_session_one(tmp_path, monkeypatch):
    """The recorded checkout is where the gain was measured: inside the session's tree it decides the file."""
    coord = _make_coord(tmp_path)
    active_root = tmp_path / "active"
    recorded_root = active_root / "third_party/kernels"
    patch, recorded_target = _recorded_kernel(tmp_path, recorded_root)
    (active_root / "src").mkdir()
    (active_root / "src/kernel.py").write_text("old\n", encoding="utf-8")
    _session_framework_root(monkeypatch, active_root)

    entry = {
        "patch_path": str(patch),
        "apply_root": str(recorded_root),
        "resolution_error": "old failure",
        "resolution_reason": "kernel_apply_root_missing",
    }

    assert coord.phase_prelude._resolve_kernel_target_paths(entry) == [str(recorded_target)]
    assert "resolution_error" not in entry
    assert "resolution_reason" not in entry


@pytest.mark.parametrize("session_names_a_root", [True, False], ids=["another-checkout", "no-session-root"])
def test_kernel_target_outside_the_session_framework_root_is_refused(tmp_path, monkeypatch, session_names_a_root):
    """The recorded root is a path another session published; a target outside this session's tree is not taken."""
    coord = _make_coord(tmp_path)
    active_root = tmp_path / "active"
    active_root.mkdir()
    patch, _target = _recorded_kernel(tmp_path, tmp_path / "recorded")
    _session_framework_root(monkeypatch, active_root if session_names_a_root else None)
    # A root that names nothing resolves to the working directory, which here holds the recorded checkout.
    monkeypatch.chdir(tmp_path)

    entry = {"patch_path": str(patch), "apply_root": str(tmp_path / "recorded")}

    assert coord.phase_prelude._resolve_kernel_target_paths(entry) == []
    assert "outside the Session framework root" in entry["resolution_error"]


def test_kernel_target_reached_through_a_symlink_out_of_the_recorded_root_is_refused(tmp_path, monkeypatch):
    """A link inside the checkout does not carry the patch to a file outside it."""
    coord = _make_coord(tmp_path)
    recorded_root = tmp_path / "framework"
    recorded_root.mkdir()
    patch, _escaped_target = _recorded_kernel(tmp_path, tmp_path / "escaped")
    (recorded_root / "src").symlink_to(tmp_path / "escaped/src", target_is_directory=True)
    _session_framework_root(monkeypatch, recorded_root)

    entry = {"patch_path": str(patch), "apply_root": str(recorded_root)}

    assert coord.phase_prelude._resolve_kernel_target_paths(entry) == []
    assert "escapes" in entry["resolution_error"]


def test_a_kernel_item_outside_the_session_framework_root_is_deferred_before_anything_is_patched(tmp_path, monkeypatch):
    """The check runs ahead of the snapshot and the apply, so a refused item leaves its file and the plan clean."""
    coord = _make_coord(tmp_path)
    active_root = tmp_path / "active"
    active_root.mkdir()
    patch, target = _recorded_kernel(tmp_path, tmp_path / "recorded")
    _session_framework_root(monkeypatch, active_root)
    plan = [
        {
            "column": "rewrite",
            "meta": {"kernel_name": "k1"},
            "recipe_row": {},
            "patch_path": str(patch),
            "apply_root": str(tmp_path / "recorded"),
        }
    ]

    outcome = coord.phase_prelude._apply_warm_kernel_plan(plan)

    assert target.read_text(encoding="utf-8") == "old\n"
    assert plan[0]["decision"] == "DEFERRED"
    assert plan[0]["apply_result"]["status"] == "skipped"
    assert "outside the Session framework root" in plan[0]["apply_result"]["reason"]
    assert (outcome["status"], outcome["deferred"]) == ("loaded", 1)
    assert outcome["pending"] == outcome["applied"] == outcome["snapshots"] == []
    assert not (coord.session_dir / "runtime" / "warm_kernel_snapshots").exists()


def test_kernel_item_recording_no_root_is_refused(tmp_path):
    """Nothing is searched for, so an item naming no checkout cannot be placed."""
    coord = _make_coord(tmp_path)
    patch = tmp_path / "create.patch"
    patch.write_text(
        "diff --git a/src/new.py b/src/new.py\n--- /dev/null\n+++ b/src/new.py\n@@ -0,0 +1 @@\n+new\n",
        encoding="utf-8",
    )

    entry = {"patch_path": str(patch)}

    assert coord.phase_prelude._resolve_kernel_target_paths(entry) == []
    assert entry["resolution_reason"] == "kernel_apply_root_missing"


def test_kernel_recorded_root_absent_on_this_host_is_refused(tmp_path):
    """Another image's layout is not this one's, and no other tree stands in."""
    coord = _make_coord(tmp_path)
    patch = tmp_path / "kernel.patch"
    patch.write_text(
        "diff --git a/src/kernel.py b/src/kernel.py\n--- a/src/kernel.py\n+++ b/src/kernel.py\n@@ -1 +1 @@\n-old\n+new\n",
        encoding="utf-8",
    )

    entry = {"patch_path": str(patch), "apply_root": str(tmp_path / "never-checked-out")}

    assert coord.phase_prelude._resolve_kernel_target_paths(entry) == []
    assert entry["resolution_reason"] == "kernel_apply_root_absent"


def test_restored_kernel_plan_rechecks_the_recorded_root(tmp_path):
    """A plan may be resumed on another image, so the root is re-checked here."""
    coord = _make_coord(tmp_path)
    recorded = tmp_path / "restored-framework"
    recorded.mkdir()
    coord.shared_state.warm_kernel_kb_plan = [
        {
            "column": "fusion",
            "patch_path": str(tmp_path / "fusion.patch"),
            "apply_root": str(recorded),
        }
    ]

    assert coord.phase_prelude._warm_replay_kernel_root_block_reason(coord.shared_state) is None


def test_kernel_plan_blocks_when_a_recorded_root_is_gone(tmp_path):
    """One unusable root voids the combined replay rather than part of it."""
    coord = _make_coord(tmp_path)
    coord.shared_state.warm_kernel_kb_plan = [
        {
            "column": "fusion",
            "patch_path": str(tmp_path / "fusion.patch"),
            "apply_root": str(tmp_path / "gone"),
        }
    ]

    outcome = coord.phase_prelude._warm_replay_kernel_root_block_reason(coord.shared_state)

    assert outcome is not None
    assert outcome["reason"] == "kernel_apply_root_absent"
    assert outcome["kernel_patch_recorded_roots"] == [str(tmp_path / "gone")]


def test_kernel_plan_blocks_when_an_item_records_no_root(tmp_path):
    """A record that cannot name its checkout is broken, not something to search for."""
    coord = _make_coord(tmp_path)
    coord.shared_state.warm_kernel_kb_plan = [{"column": "fusion", "patch_path": str(tmp_path / "fusion.patch")}]

    outcome = coord.phase_prelude._warm_replay_kernel_root_block_reason(coord.shared_state)

    assert outcome is not None
    assert outcome["reason"] == "kernel_apply_root_missing"


def test_multi_file_kernel_snapshot_restores_modify_and_create(tmp_path):
    coord = _make_coord(tmp_path)
    existing = tmp_path / "framework/existing.py"
    created = tmp_path / "framework/created.py"
    existing.parent.mkdir(parents=True)
    existing.write_text("original\n", encoding="utf-8")
    snapshots = [
        coord.phase_prelude._snapshot_warm_kernel_target(str(existing), 0),
        coord.phase_prelude._snapshot_warm_kernel_target(str(created), 1),
    ]
    existing.write_text("patched\n", encoding="utf-8")
    created.write_text("new\n", encoding="utf-8")

    result = restore_warm_kernel_snapshots(snapshots)

    assert result == {"ok": True, "errors": []}
    assert existing.read_text(encoding="utf-8") == "original\n"
    assert not created.exists()


@pytest.mark.asyncio
async def test_failed_replay_clears_in_flight_via_full_routing(tmp_path):
    """A failed replay must leave ``warm_replay_in_flight`` False so PRELUDE can exit."""
    from hyperloom.orchestrator.phases.machine_state import (
        warm_replay_in_flight,
    )

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }
    assert warm_replay_in_flight(coord.shared_state) is True

    failed = {"status": "failed", "error_class": "timeout", "error": "killed"}
    task = _StubTask(kind="replay_warm_recipe")
    if coord.writeback.is_promotable_result(task.kind, failed):
        await coord.writeback.promote_to_shared_state(task.kind, failed, task=task)
    else:
        await coord.writeback.handle_unpromotable_result(task, failed)

    assert warm_replay_in_flight(coord.shared_state) is False, (
        "failed replay left warm_replay_in_flight True → PRELUDE would never exit"
    )
    assert coord.shared_state.warm_replay_outcome["status"] == "failed"


@pytest.mark.asyncio
async def test_dispatch_failure_rolls_back_preapplied_warm_kernel(tmp_path):
    """A dispatch-time policy failure must restore the live framework target."""
    from hyperloom.orchestrator.loop.dispatcher import DispatcherCollaborator
    from hyperloom.orchestrator.loop.sub_agent_runner import SubAgentResult
    from hyperloom.orchestrator.phases.machine_state import (
        warm_replay_in_flight,
    )

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    dispatcher = DispatcherCollaborator(coord)

    class _Bus:
        async def append_and_seq(self, _message):
            return 1

    coord.bus = _Bus()
    coord.shared_state.baseline_tput = 600.0
    target = tmp_path / "site-packages/vllm/prefix_prefill.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("patched\n", encoding="utf-8")
    backup = tmp_path / "warm_kernel_snapshots/0000.bin"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text("original\n", encoding="utf-8")
    snapshots = [
        {
            "target": str(target),
            "existed": True,
            "backup": str(backup),
            "mode": 0o644,
        }
    ]
    applied = [{"status": "ok", "target_file": str(target)}]
    coord.shared_state.warm_replay_pending = {
        "status": "in_flight",
        "task_id": "task-warm-1",
        "kernel_apply_results": applied,
        "kernel_snapshots": snapshots,
    }
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-1",
    }
    task = _StubTask(
        task_id="task-warm-1",
        params={
            "warm_kernel_apply_results": applied,
            "warm_kernel_snapshots": snapshots,
        },
    )

    await dispatcher.reap_dispatched_task(
        task,
        SubAgentResult(
            task_id=task.task_id,
            state="failed",
            result={},
            error=("replay_warm_recipe target_file='/usr/local/vllm.py' escapes session_dir"),
        ),
    )

    assert target.read_text(encoding="utf-8") == "original\n"
    assert coord.shared_state.warm_replay_pending == {}
    assert warm_replay_in_flight(coord.shared_state) is False
    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == "failed"
    assert outcome["error_class"] == "dispatch_failed"
    assert "escapes session_dir" in outcome["reason"]


@pytest.mark.asyncio
async def test_prelude_initial_analysis_deferred_while_warm_replay_in_flight(
    tmp_path,
):
    """Initial roofline must not enqueue while KB replay is still running."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert coord.shared_state.warm_replay_outcome["status"] == "in_flight"
    assert len(coord.tasks.calls) == 1

    await coord.phase_prelude.maybe_enqueue_prelude_initial_analysis_after_baseline(
        baseline_tput=600.0,
    )
    assert len(coord.tasks.calls) == 1
    assert not coord.shared_state.auto_roofline_pending_task_id


@pytest.mark.asyncio
async def test_prelude_initial_analysis_enqueued_after_warm_replay_finishes(
    tmp_path,
):
    """Deferred initial roofline enqueues once warm-replay outcome settles."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    coord.phase_prelude.promote_warm_replay(
        {"status": "failed", "error_class": "crash", "error": "killed"},
        task=_StubTask(),
    )
    assert coord.shared_state.warm_replay_outcome["status"] == "failed"

    await coord.phase_prelude.maybe_enqueue_prelude_initial_analysis_after_baseline()
    assert len(coord.tasks.calls) == 2
    assert coord.tasks.calls[1]["idempotency_key"] == ("internal-analysis-prelude_initial")
    assert coord.shared_state.auto_roofline_pending_task_id


@pytest.mark.asyncio
async def test_prelude_initial_analysis_dropped_when_it_would_cost_the_optimization_phases(
    tmp_path,
):
    """A roofline is worth an hour only if the session can still use what it finds."""
    coord = _make_coord(tmp_path)
    state = coord.shared_state
    state.baseline_tput = 600.0
    state.max_minutes = 180
    state.baseline_runtime_sec = 2705.7
    state.phase_elapsed_totals = {"PRELUDE": 3090.0}
    state.session_budget_usable_sec = lambda: 7700.0

    await coord.phase_prelude.maybe_enqueue_prelude_initial_analysis_after_baseline()

    assert coord.tasks.calls == []
    assert not coord.shared_state.auto_roofline_pending_task_id
    # A marker row, which the phase event exports; evidence appended to the
    # entry row after entry would never leave ``state``.
    dropped = state.phase_history[-1]
    assert dropped["reason"] == PRELUDE_ARM_DROPPED
    assert not is_phase_transition_row(dropped)
    assert dropped["evidence"]["arm"] == "initial_analysis"
    assert dropped["evidence"]["expected_cost_sec"] == pytest.approx(2705.7)


@pytest.mark.asyncio
async def test_prelude_initial_analysis_runs_when_the_budget_covers_it(tmp_path):
    """Same wiring, ordinary session: the arm is not dropped just because the guard exists."""
    coord = _make_coord(tmp_path)
    state = coord.shared_state
    state.baseline_tput = 600.0
    state.max_minutes = 180
    state.baseline_runtime_sec = 300.0
    state.phase_elapsed_totals = {"PRELUDE": 320.0}
    state.phase_history = [{"to_phase": "PRELUDE", "evidence": {}}]
    state.session_budget_usable_sec = lambda: 10_300.0

    await coord.phase_prelude.maybe_enqueue_prelude_initial_analysis_after_baseline()

    assert len(coord.tasks.calls) == 1
    assert coord.shared_state.auto_roofline_pending_task_id


def test_prelude_bootstrap_runs_after_a_promoted_baseline(tmp_path):
    coord = _make_coord(tmp_path)
    assert coord.writeback._should_run_prelude_bootstrap() is True


@pytest.mark.parametrize(
    "state",
    [
        pytest.param({"auto_roofline_pending_task_id": "task-roofline"}, id="roofline-pending"),
        pytest.param({"stop_reason": "baseline_accuracy_failed"}, id="stop-pending"),
    ],
)
def test_prelude_bootstrap_skipped(tmp_path, state):
    """No bootstrap while a roofline is pending, or once a stop is pending.

    A baseline that halted the run must not enqueue/dispatch any post-baseline bootstrap work before the halt fires.
    """
    coord = _make_coord(tmp_path)
    for name, value in state.items():
        setattr(coord.shared_state, name, value)
    assert coord.writeback._should_run_prelude_bootstrap() is False


@pytest.mark.asyncio
async def test_warm_replay_pulls_expected_gain_from_sessions_max(tmp_path):
    """The historical gain anchor is the MAX of ``attrs.sessions[].gain_pct``."""
    recipe = _warm_recipe_t1(
        sessions=[
            {"session_id": "older", "gain_pct": 12.0, "stack_len": 1},
            {"session_id": "best", "gain_pct": 28.0, "stack_len": 4},
            {"session_id": "newer", "gain_pct": 20.0, "stack_len": 2},
        ],
    )
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert coord.tasks.calls[0]["params"]["warm_expected_gain_pct"] == 28.0


@pytest.mark.asyncio
async def test_warm_replay_zero_expected_when_no_sessions(tmp_path):
    """Recipes without sessions[] → expected_gain falls to 0 (``_promote`` accepts any positive measurement)."""
    recipe = _warm_recipe_t1(sessions=[])
    coord = _make_coord(tmp_path, warm_start_recipe=recipe)
    await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert coord.tasks.calls[0]["params"]["warm_expected_gain_pct"] == 0.0


@pytest.mark.asyncio
async def test_warm_replay_falls_back_to_flat_gain_pct_for_arbor_seed(tmp_path):
    """Arbor seeds with a flat ``gain_pct`` attr (no sessions[]) are still read as the expected anchor."""
    coord = _make_coord(tmp_path)
    coord.shared_state.warm_start_recipe = {
        "tier": "relative",
        "confidence": 0.75,
        "recipe": {
            "attrs": {
                "best_config": {"extra_server_args": "--foo", "extra_envs": {}},
                "gain_pct": 18.0,  # flat, no sessions[]
            },
        },
    }
    await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)
    assert coord.tasks.calls[0]["params"]["warm_expected_gain_pct"] == 18.0


def test_promote_warm_replay_cumulative_gain_uses_tput_ratio(tmp_path):
    """Cumulative gain after warm-replay = (tput / baseline_tput - 1) × 100, the authoritative formula."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
        "warm_recipe_tier": "exact",
    }
    task = _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
        }
    )
    # baseline 600, measured 738 -> gain = 23% via tput ratio.
    result = {"status": "succeeded", "output_throughput": 738.0}
    coord.phase_prelude.promote_warm_replay(result, task=task)
    assert coord.shared_state.cumulative_gain_validated == 23.0


def test_promote_warm_replay_zero_baseline_tput_is_failure(tmp_path):
    """Defense in depth: an invalid baseline_tput must not divide-by-zero — tag as failed."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 0.0
    coord.shared_state.warm_replay_outcome = {
        "status": "in_flight",
        "expected_gain_pct": 25.0,
    }
    result = {"status": "succeeded", "output_throughput": 600.0}
    coord.phase_prelude.promote_warm_replay(result, task=_StubTask())
    assert coord.shared_state.warm_replay_outcome["status"] == "failed"
    assert "invalid_tput" in coord.shared_state.warm_replay_outcome["reason"]


@pytest.mark.asyncio
async def test_combined_replay_prepares_kernel_without_separate_validation(
    tmp_path,
):
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(
            extra_server_args="--recipe",
            extra_envs={"RECIPE": "1"},
        ),
    )
    prepared_calls = 0

    async def _prepare():
        nonlocal prepared_calls
        prepared_calls += 1
        return {
            "status": "prepared",
            "pending": [{"column": "gemm", "decision": "PENDING"}],
            "applied": [{"status": "ok", "manifest_path": "/tmp/m"}],
            "extra_envs": {"KERNEL": "1"},
            "extra_server_args": "--kernel",
        }

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare  # type: ignore[method-assign]

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert prepared_calls == 1
    assert len(coord.tasks.calls) == 1
    assert task.params["extra_envs"] == {"RECIPE": "1", "KERNEL": "1"}
    assert "--recipe" in task.params["extra_server_args"]
    assert "--kernel" in task.params["extra_server_args"]
    assert len(task.params["warm_kernel_plan"]) == 1


@pytest.mark.asyncio
async def test_dirty_kernel_preparation_stops_recipe_enqueue(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_pending = {"kernel_snapshots": [{"target": "/tmp/kernel.py"}]}

    async def _prepare():
        return {
            "status": "rollback_failed",
            "dirty": True,
            "reason": "restore failed",
            "rollback": {"ok": False, "errors": ["restore failed"]},
        }

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare  # type: ignore[method-assign]

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is None
    assert coord.tasks.calls == []
    assert coord.shared_state.warm_replay_outcome["status"] == "rollback_failed"
    assert coord.shared_state.warm_replay_pending["status"] == "rollback_failed"


@pytest.mark.asyncio
async def test_enqueue_failure_rolls_back_prepared_kernel(tmp_path, monkeypatch):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    applied = [{"manifest_path": "/tmp/m"}]
    snapshots = [{"target": "/tmp/kernel.py"}]
    coord.shared_state.warm_replay_pending = {
        "kernel_apply_results": applied,
        "kernel_snapshots": snapshots,
    }

    async def _prepare():
        return {
            "status": "prepared",
            "pending": [{"column": "rewrite"}],
            "applied": applied,
            "snapshots": snapshots,
        }

    async def _raise(_spec):
        raise RuntimeError("registry unavailable")

    rollbacks: list[tuple[list[dict], list[dict]]] = []
    coord.phase_prelude._prepare_warm_kernel_kb = _prepare  # type: ignore[method-assign]
    monkeypatch.setattr(
        prelude_warm_kernel_mod,
        "revert_warm_kernel_patches",
        lambda got_applied, got_snapshots=None: (
            rollbacks.append((got_applied, got_snapshots or [])) or {"ok": True, "errors": []}
        ),
    )
    coord.tasks.create_or_return_existing = _raise  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="registry unavailable"):
        await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert rollbacks == [(applied, snapshots)]
    assert coord.shared_state.warm_replay_pending == {}
    assert coord.shared_state.warm_replay_outcome["status"] == "enqueue_failed"


@pytest.mark.asyncio
async def test_enqueue_failure_retains_pending_when_kernel_restore_fails(
    tmp_path,
    monkeypatch,
):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_pending = {
        "kernel_apply_results": [{"manifest_path": "/tmp/m"}],
        "kernel_snapshots": [{"target": "/tmp/kernel.py"}],
    }

    async def _prepare():
        return {
            "status": "prepared",
            "pending": [{"column": "rewrite"}],
            "applied": [{"manifest_path": "/tmp/m"}],
            "snapshots": [{"target": "/tmp/kernel.py"}],
        }

    async def _raise(_spec):
        raise RuntimeError("registry unavailable")

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare  # type: ignore[method-assign]
    monkeypatch.setattr(
        prelude_warm_kernel_mod,
        "revert_warm_kernel_patches",
        lambda *_args: {"ok": False, "errors": ["restore failed"]},
    )
    coord.tasks.create_or_return_existing = _raise  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="registry unavailable"):
        await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert coord.shared_state.warm_replay_pending["status"] == "rollback_failed"
    assert coord.shared_state.warm_replay_outcome["status"] == "rollback_failed"


def test_combined_replay_revert_rolls_back_recipe_and_kernel(tmp_path, monkeypatch):
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(),
    )
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 5.0}
    recipe_rollbacks: list[tuple[str, str]] = []
    kernel_rollbacks: list[list[dict]] = []

    import hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches as warm_patches_module

    monkeypatch.setattr(
        warm_patches_module,
        "_revert_patches",
        lambda target, sha, manifest=None: recipe_rollbacks.append((target, sha)) or {"ok": True, "errors": []},
    )
    monkeypatch.setattr(
        warm_settle_mod,
        "revert_warm_kernel_patches",
        lambda applied, snapshots=None: kernel_rollbacks.append(applied) or {"ok": True, "errors": []},
    )
    coord.shared_state.warm_replay_pending = {
        "recipe_patch_target": "/repo",
        "recipe_patch_pre_sha": "abc",
        "recipe_patch_snapshot_manifest": {"manifest_path": "/repo.json"},
    }
    task = _StubTask(
        task_id="combined",
        params={
            "baseline_tput_anchor": 600.0,
            "extra_server_args": "--recipe --kernel",
            "extra_envs": {"RECIPE": "1", "KERNEL": "1"},
            "warm_kernel_plan": [{"column": "rewrite"}],
            "warm_kernel_apply_results": [{"manifest_path": "/tmp/m"}],
        },
    )

    coord.phase_prelude.promote_warm_replay(
        {
            "status": "succeeded",
            "output_throughput": 500.0,
        },
        task=task,
    )

    assert recipe_rollbacks == [("/repo", "abc")]
    assert kernel_rollbacks == [[{"manifest_path": "/tmp/m"}]]
    assert coord.shared_state.warm_replay_outcome["kernel"]["status"] == "reverted"


@pytest.mark.asyncio
async def test_kernel_only_replay_enqueues_without_recipe(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe={})

    async def _prepare():
        return {
            "status": "prepared",
            "pending": [{"column": "gemm"}],
            "applied": [],
            "extra_envs": {"KERNEL_ONLY": "1"},
            "extra_server_args": "",
        }

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare  # type: ignore[method-assign]
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is not None
    assert task.params["recipe_extra_envs"] == {}
    assert task.params["extra_envs"] == {"KERNEL_ONLY": "1"}


@pytest.mark.asyncio
async def test_no_recipe_after_loaded_kernel_clears_stale_pending(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe={})
    coord.shared_state.warm_replay_pending = {"status": "preparing_kernel"}

    async def _prepare():
        return {
            "status": "loaded",
            "pending": [],
            "applied": [],
            "snapshots": [],
        }

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare  # type: ignore[method-assign]

    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is None
    assert coord.shared_state.warm_replay_pending == {}


def _settle_replay(coord: Coordinator, tput: float, **result: Any) -> dict:
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = _in_flight_outcome()
    task = _StubTask(params={"baseline_tput_anchor": 600.0, "extra_server_args": "--attention-backend AITER"})
    coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": tput, **result}, task=task)
    return coord.shared_state.warm_replay_outcome


def test_the_keep_threshold_is_the_current_cycle_threshold(tmp_path):
    early = _make_coord(tmp_path / "early", warm_start_recipe=_warm_recipe_t1())
    late = _make_coord(tmp_path / "late", warm_start_recipe=_warm_recipe_t1())
    late.shared_state.macro_cycle = 9

    # +0.5% clears the cycle-9 threshold (0.19%), not the cycle-0 one (1.0%).
    assert _settle_replay(early, 603.0)["status"] == "drift"
    assert _settle_replay(late, 603.0)["status"] == "reproduced"
    assert _settle_replay(late, 603.0)["keep_threshold_pct"] == pytest.approx(0.19)


def test_an_interactivity_session_judges_the_replay_on_interactivity(tmp_path):
    """A throughput gain that moved no interactivity is not a KEEP under AgentX."""
    baseline = {
        "output_throughput": 600.0,
        "total_throughput": 600.0,
        "e2e_norm_intvty_p90": 20.0,
        "e2e_norm_intvty_p50": 50.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
    }
    flat = _make_coord(tmp_path / "flat", warm_start_recipe=_warm_recipe_t1())
    faster = _make_coord(tmp_path / "faster", warm_start_recipe=_warm_recipe_t1())
    for coord in (flat, faster):
        coord.shared_state.grading = {"objective": "e2e_norm_intvty_p90", "noise_pct": 3.0}
        coord.shared_state.baseline_perf = dict(baseline)

    measured = {**baseline, "output_throughput": 612.0, "total_throughput": 612.0}
    improved = {**measured, "e2e_norm_intvty_p90": 23.0, "e2e_norm_intvty_p50": 57.5}

    assert _settle_replay(flat, 612.0, **measured)["status"] == "drift"
    assert _settle_replay(faster, 612.0, **improved)["status"] == "reproduced"


@pytest.mark.asyncio
async def test_low_confidence_recipe_does_not_suppress_kernel(tmp_path):
    coord = _make_coord(
        tmp_path,
        warm_start_recipe=_warm_recipe_t1(
            confidence=0.1,
            extra_server_args="--untrusted-recipe",
            extra_envs={"UNTRUSTED": "1"},
        ),
    )

    async def _prepare():
        return {
            "status": "prepared",
            "pending": [{"column": "fusion"}],
            "applied": [{"manifest_path": "/tmp/m"}],
            "extra_envs": {"KERNEL": "1"},
            "extra_server_args": "--kernel",
        }

    coord.phase_prelude._prepare_warm_kernel_kb = _prepare  # type: ignore[method-assign]
    task = await coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)

    assert task is not None
    assert task.params["recipe_extra_server_args"] == ""
    assert task.params["recipe_extra_envs"] == {}
    assert task.params["extra_server_args"] == "--kernel"
    assert coord.shared_state.warm_replay_outcome["recipe_suppressed"] is True
    coord.phase_prelude.promote_warm_replay(
        {"status": "succeeded", "output_throughput": 612.0},
        task=task,
    )
    assert coord.shared_state.optimization_stack[-1]["recipe_delta"] == {
        "extra_server_args": "",
        "extra_envs": {},
        "remove_args": [],
        "unset_envs": [],
        "args_mode": "replace",
    }
    assert coord.shared_state.current_best["extra_server_args"] == "--kernel"


def _git_repo_for_required_patch(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "canonical-ix"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    target = repo / "vllm" / "fp8.py"
    target.parent.mkdir()
    target.write_text("# fp8 module\noriginal = True\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "base"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    patch = (
        "diff --git a/vllm/fp8.py b/vllm/fp8.py\n"
        "--- a/vllm/fp8.py\n"
        "+++ b/vllm/fp8.py\n"
        "@@ -1,2 +1,3 @@\n"
        " # fp8 module\n"
        " original = True\n"
        "+persisted = True\n"
    )
    return repo, patch


def test_combined_keep_retains_validated_framework_root_without_reapply(
    tmp_path,
):
    checkout, patch_content = _git_repo_for_required_patch(tmp_path)
    subprocess.run(
        ["git", "apply", "-"],
        cwd=checkout,
        input=patch_content.encode(),
        check=True,
        capture_output=True,
    )
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    task = _StubTask(
        params={
            "baseline_tput_anchor": 600.0,
            "required_patch_timeline": True,
            "patches": [
                {
                    "patch_file": "patch/overlays/000000/00-p.patch",
                    "patch_content": patch_content,
                }
            ],
            "extra_server_args": "--recipe --kernel",
            "extra_envs": {"VLLM_RECIPE": "1", "KERNEL_ONLY": "1"},
            "recipe_extra_server_args": "--recipe",
            "recipe_extra_envs": {"VLLM_RECIPE": "1"},
            "warm_kernel_plan": [],
            "warm_kernel_apply_results": [],
        }
    )

    coord.phase_prelude.promote_warm_replay(
        {
            "status": "succeeded",
            "output_throughput": 612.0,
            "warm_patch_target": str(checkout),
            "warm_patch_pre_sha": "base-sha",
            "warm_patch_snapshot_manifest": {
                "repo_path": str(checkout),
                "manifest_path": str(tmp_path / "manifest.json"),
            },
            "warm_patches_applied": [
                {
                    "patch_file": "patch/overlays/000000/00-p.patch",
                    "status": "applied",
                }
            ],
        },
        task=task,
    )

    assert "persisted = True" in (checkout / "vllm" / "fp8.py").read_text()
    assert coord.shared_state.warm_replay_outcome["status"] == "reproduced"
    assert coord.shared_state.warm_replay_outcome["active_framework_root"] == str(checkout.resolve())
    assert coord.shared_state.optimization_stack[-1]["framework_source_root"] == str(checkout.resolve())
    entry = coord.shared_state.optimization_stack[-1]
    assert entry["recipe_delta"] == {
        "extra_server_args": "--recipe",
        "extra_envs": {"VLLM_RECIPE": "1"},
        "remove_args": [],
        "unset_envs": [],
        "args_mode": "replace",
    }
    assert entry["candidate_extra_server_args"] == "--recipe --kernel"
    assert entry["candidate_extra_envs"] == {
        "VLLM_RECIPE": "1",
        "KERNEL_ONLY": "1",
    }
    assert coord.shared_state.current_best["extra_envs"]["KERNEL_ONLY"] == "1"
    assert coord.shared_state.warm_replay_pending == {}


def test_checkout_promotion_failure_rejects_keep_and_rolls_kernel(tmp_path, monkeypatch):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    kernel_rollbacks: list[list[dict]] = []
    monkeypatch.setattr(
        warm_settle_mod,
        "revert_warm_kernel_patches",
        lambda applied, snapshots=None: kernel_rollbacks.append(applied) or {"ok": True, "errors": []},
    )
    import hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches as warm_patches_module

    monkeypatch.setattr(
        warm_patches_module,
        "_revert_patches",
        lambda *_args: {"ok": True, "errors": []},
    )
    task = _StubTask(
        params={
            "baseline_tput_anchor": 600.0,
            "required_patch_timeline": True,
            "patches": [{"patch_file": "p.patch", "patch_content": "diff"}],
            "extra_server_args": "--recipe",
            "extra_envs": {},
            "warm_kernel_plan": [{"column": "rewrite"}],
            "warm_kernel_apply_results": [{"manifest_path": "/tmp/m"}],
        }
    )
    mirror = tmp_path / "mirror"
    other = tmp_path / "other"
    mirror.mkdir()
    other.mkdir()

    coord.phase_prelude.promote_warm_replay(
        {
            "status": "succeeded",
            "output_throughput": 612.0,
            "warm_patch_target": str(mirror),
            "warm_patch_pre_sha": "abc",
            "warm_patch_snapshot_manifest": {
                "repo_path": str(other),
                "manifest_path": str(tmp_path / "manifest.json"),
            },
        },
        task=task,
    )

    assert coord.shared_state.warm_replay_outcome["status"] == "promotion_failed"
    assert coord.shared_state.optimization_stack == []
    assert kernel_rollbacks == [[{"manifest_path": "/tmp/m"}]]


def _promote_sglang_and_tuning_trees(tmp_path, *, tuning_snapshot_of: str):
    """Resolve the promoted checkout of a replay that patched ``sglang`` and ``tuning`` under ``tmp_path``.

    The tuning tree's snapshot manifest names the tree ``tuning_snapshot_of``.
    """
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    sglang = tmp_path / "sglang"
    tuning = tmp_path / "tuning"
    sglang.mkdir()
    tuning.mkdir()
    task = _StubTask(
        params={
            "required_patch_timeline": True,
            "patches": [{"patch_file": "p.patch", "framework_root": str(sglang)}],
        }
    )
    tuning_snapshot = {"repo_path": str(tmp_path / tuning_snapshot_of)}
    return coord.phase_prelude._resolve_promoted_recipe_checkout(
        {
            "warm_patch_trees": [
                {"root": str(sglang), "pre_sha": "abc", "snapshot_manifest": {"repo_path": str(sglang)}},
                {"root": str(tuning), "pre_sha": "def", "snapshot_manifest": tuning_snapshot},
            ],
        },
        task,
    )


def test_every_patched_tree_is_promoted(tmp_path):
    """A replay spanning two checkouts has to promote both, not just the first."""
    ok, promotion = _promote_sglang_and_tuning_trees(tmp_path, tuning_snapshot_of="tuning")

    assert ok is True
    assert promotion["target_repos"] == [str(tmp_path / "sglang"), str(tmp_path / "tuning")]


def test_a_nogit_apply_counts_as_a_replayed_overlay(tmp_path):
    """On a pip-installed framework it is the only status an overlay can land under."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    coord.shared_state.warm_replay_pending = {"task_id": "warm"}
    coord.phase_prelude._resolve_promoted_recipe_checkout = (  # type: ignore[method-assign]
        lambda *_args: (True, {"status": "promoted", "target_repo": "/install", "target_repos": ["/install"]})
    )
    task = _StubTask(
        params={
            "baseline_tput_anchor": 600.0,
            "required_patch_timeline": True,
            # The whole recipe is the timeline: nothing else can carry the replay.
            "patches": [{"patch_file": "p.patch", "patch_content": "diff"}],
        }
    )

    coord.phase_prelude.promote_warm_replay(
        {
            "status": "succeeded",
            "output_throughput": 750.0,
            "warm_patches_applied": [{"patch_file": "p.patch", "status": "applied_nogit"}],
        },
        task=task,
    )

    # The recipe's only content is the timeline, so a filtered-out status leaves the replay
    # with nothing to carry and it is dropped as "reproduced but no params".
    assert coord.shared_state.warm_replay_outcome.get("reason") != "reproduced_but_no_params"
    assert coord.shared_state.optimization_stack, "the reproduced overlay has to reach the stack"


def test_a_nogit_tree_promotes_on_the_backups_that_restore_it(tmp_path):
    """A pip-installed framework has no sha; its backups are the restore channel."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    install_root = tmp_path / "dist-packages"
    install_root.mkdir()
    task = _StubTask(
        params={
            "required_patch_timeline": True,
            "patches": [{"patch_file": "p.patch", "framework_root": str(install_root)}],
        }
    )

    ok, promotion = coord.phase_prelude._resolve_promoted_recipe_checkout(
        {
            "warm_patch_trees": [
                {
                    "root": str(install_root),
                    "pre_sha": "",
                    "snapshot_manifest": None,
                    "nogit_backups": [{"path": "vllm/fp8.py", "backup": str(tmp_path / "b.bin")}],
                },
            ],
        },
        task,
    )

    assert ok is True
    assert promotion["target_repos"] == [str(install_root)]


def test_a_tree_that_names_no_checkout_is_still_refused(tmp_path):
    """A record that cannot say which tree it patched is not promotable."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    task = _StubTask(
        params={
            "required_patch_timeline": True,
            "patches": [{"patch_file": "p.patch", "framework_root": "/sglang"}],
        }
    )

    ok, promotion = coord.phase_prelude._resolve_promoted_recipe_checkout(
        {"warm_patch_trees": [{"root": "", "pre_sha": "", "snapshot_manifest": None, "nogit_backups": []}]},
        task,
    )

    assert ok is False
    assert promotion["failure"] == "validated_recipe_checkout_incomplete"


def test_one_tree_failing_validation_rejects_the_whole_promotion(tmp_path):
    """The gain came from the whole set, so a half-promoted replay is not a win."""
    # Snapshot taken against a different tree than the one patched.
    ok, promotion = _promote_sglang_and_tuning_trees(tmp_path, tuning_snapshot_of="sglang")

    assert ok is False
    assert promotion["failure"] == "validated_recipe_checkout_manifest_mismatch"


def test_rollback_restores_a_nogit_tree_from_its_backups(tmp_path, monkeypatch):
    """A pip-installed framework has no manifest; its backups are the way back."""
    from hyperloom.orchestrator.phases import warm_replay_stack

    restored: list[list] = []
    monkeypatch.setattr(
        warm_replay_stack,
        "_revert_warm_patch_state",
        lambda root, *, pre_sha="", snapshot_manifest=None, nogit_backups=None: (
            restored.append(nogit_backups) or {"ok": True, "errors": []}
        ),
    )
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    monkeypatch.setattr(
        warm_settle_mod,
        "revert_warm_kernel_patches",
        lambda applied, snapshots=None: {"ok": True, "errors": []},
    )
    backups = [{"target": "vllm/fp8.py", "backup": "/tmp/0000.bin"}]

    outcome = coord.phase_prelude.rollback_combined_warm(
        {
            "warm_patch_trees": [
                {
                    "root": "/usr/local/lib/python3.12/dist-packages",
                    "pre_sha": "",
                    "snapshot_manifest": None,
                    "nogit_backups": backups,
                    "mutated": True,
                },
            ],
        },
        _StubTask(params={}),
    )

    assert outcome["ok"] is True
    assert restored == [backups]


def test_rollback_of_an_unmutated_tree_is_a_no_op(tmp_path, monkeypatch):
    """An overlay already present is applied as a no-op, so there is nothing to undo."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    monkeypatch.setattr(
        warm_settle_mod,
        "revert_warm_kernel_patches",
        lambda applied, snapshots=None: {"ok": True, "errors": []},
    )

    outcome = coord.phase_prelude.rollback_combined_warm(
        {
            "warm_patch_trees": [
                {
                    "root": "/usr/local/lib/python3.12/dist-packages",
                    "pre_sha": "",
                    "snapshot_manifest": None,
                    "nogit_backups": [],
                    "mutated": False,
                },
            ],
        },
        _StubTask(params={}),
    )

    assert outcome["ok"] is True
    assert outcome.get("errors") in (None, [])


def test_an_unmutated_tree_promotes_because_it_already_carries_the_overlay(tmp_path):
    """Reaching promotion means every required overlay applied, no-op included."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    install_root = tmp_path / "dist-packages"
    install_root.mkdir()
    task = _StubTask(
        params={
            "required_patch_timeline": True,
            "patches": [{"patch_file": "p.patch", "framework_root": str(install_root)}],
        }
    )

    ok, promotion = coord.phase_prelude._resolve_promoted_recipe_checkout(
        {
            "warm_patch_trees": [
                {
                    "root": str(install_root),
                    "pre_sha": "",
                    "snapshot_manifest": None,
                    "nogit_backups": [],
                    "mutated": False,
                },
            ],
        },
        task,
    )

    assert ok is True
    assert promotion["target_repos"] == [str(install_root)]


def test_rollback_restores_every_tree_the_replay_patched(tmp_path, monkeypatch):
    """Leaving one tree patched would bank a mutation from a rejected replay."""
    import hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches as warm_patches_module

    reverted: list[str] = []
    monkeypatch.setattr(
        warm_patches_module,
        "_revert_patches",
        lambda root, *_args: reverted.append(root) or {"ok": True, "errors": []},
    )
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    monkeypatch.setattr(
        warm_settle_mod,
        "revert_warm_kernel_patches",
        lambda applied, snapshots=None: {"ok": True, "errors": []},
    )

    outcome = coord.phase_prelude.rollback_combined_warm(
        {
            "warm_patch_trees": [
                {"root": "/sglang", "pre_sha": "abc", "snapshot_manifest": {"repo_path": "/sglang"}},
                {
                    "root": "/workspace/tuning",
                    "pre_sha": "def",
                    "snapshot_manifest": {"repo_path": "/workspace/tuning"},
                },
            ],
        },
        _StubTask(params={}),
    )

    assert reverted == ["/sglang", "/workspace/tuning"]
    assert outcome["ok"] is True


def test_checkout_promotion_failure_retains_pending_when_rollback_fails(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    coord.shared_state.warm_replay_pending = {"task_id": "warm"}
    coord.phase_prelude._resolve_promoted_recipe_checkout = (  # type: ignore[method-assign]
        lambda *_args: (False, {"failure": "persist failed"})
    )
    coord.phase_prelude.rollback_combined_warm = (  # type: ignore[method-assign]
        lambda *_args: {"ok": False, "errors": ["restore failed"]}
    )
    task = _StubTask(
        params={
            "baseline_tput_anchor": 600.0,
            "required_patch_timeline": True,
            "patches": [{"patch_file": "p.patch", "patch_content": "diff"}],
            "extra_server_args": "--recipe",
        }
    )

    coord.phase_prelude.promote_warm_replay(
        {"status": "succeeded", "output_throughput": 612.0},
        task=task,
    )

    assert coord.shared_state.warm_replay_outcome["status"] == "rollback_failed"
    assert coord.shared_state.warm_replay_pending == {"task_id": "warm"}


def test_already_present_required_patch_is_not_republished(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    task = _StubTask(
        params={
            "baseline_tput_anchor": 600.0,
            "extra_server_args": "--recipe",
            "required_patch_timeline": True,
            "patches": [],
        }
    )
    coord.phase_prelude.promote_warm_replay(
        {
            "status": "succeeded",
            "output_throughput": 612.0,
            "warm_patches_applied": [{"patch_file": "old.patch", "status": "already_present"}],
        },
        task=task,
    )

    assert "replayed_patch_refs" not in coord.shared_state.warm_replay_outcome
    assert "replayed_patch_refs" not in coord.shared_state.optimization_stack[-1]


def test_dirty_worktree_required_patch_is_republished(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    task = _StubTask(
        params={
            "baseline_tput_anchor": 600.0,
            "extra_server_args": "--recipe",
            "required_patch_timeline": True,
            "patches": [],
        }
    )
    coord.phase_prelude.promote_warm_replay(
        {
            "status": "succeeded",
            "output_throughput": 612.0,
            "warm_patches_applied": [
                {
                    "patch_file": "old.patch",
                    "status": "present_in_dirty_worktree",
                }
            ],
        },
        task=task,
    )

    assert coord.shared_state.warm_replay_outcome["replayed_patch_refs"] == ["old.patch"]
    assert coord.shared_state.optimization_stack[-1]["replayed_patch_refs"] == ["old.patch"]


# ---- each overlay is placed against the checkout it was taken from ---------
def test_each_overlay_carries_the_checkout_it_was_applied_into(tmp_path, monkeypatch):
    """Two KEEPs from two trees must each replay against their own tree."""
    refs = [
        "patch/overlays/000001/00-sglang.patch",
        "patch/overlays/000001/01-sglang.patch",
        "patch/overlays/000004/00-tuned-csv.patch",
    ]
    _patch_current_column_readers(
        monkeypatch,
        tmp_path,
        patch_refs=refs,
        provenance=[
            {
                "stack_index": 1,
                "host_origin": {"apply_roots": {refs[0]: "/sglang", refs[1]: "/sglang/python/sglang"}},
            },
            {"stack_index": 4, "host_origin": {"apply_roots": {refs[2]: "/workspace/tuning"}}},
        ],
    )
    coord = _make_coord(tmp_path)

    replay = coord.phase_prelude._read_current_recipe_replay()

    assert [patch["framework_root"] for patch in replay["patches"]] == [
        "/sglang",
        "/sglang/python/sglang",
        "/workspace/tuning",
    ]


def test_an_overlay_with_no_recorded_root_is_left_for_local_resolution(tmp_path, monkeypatch):
    """A legacy record carries no root, so the field stays absent rather than guessed."""
    _patch_current_column_readers(
        monkeypatch,
        tmp_path,
        patch_refs=["patch/overlays/000000/00-p.patch"],
    )
    coord = _make_coord(tmp_path)

    replay = coord.phase_prelude._read_current_recipe_replay()

    assert all("framework_root" not in patch for patch in replay["patches"])


def test_overlay_provenance_summary_counts_known_gaps():
    """A capture that missed paths, or landed gain outside the root, is a gap."""
    from hyperloom.orchestrator.phases.prelude import _overlay_provenance_summary

    summary = _overlay_provenance_summary(
        {
            "patches": [{"patch_file": "patch/overlays/000000/00-a.patch"}],
            "provenance": [
                {"stack_index": 0, "realized": True, "complete": True, "artifacts_outside_root": 0},
                {"stack_index": 1, "realized": False, "complete": False, "artifacts_outside_root": 2},
            ],
        }
    )

    assert summary == {
        "overlays": 1,
        "realized": 1,
        "incomplete": 1,
        "artifacts_outside_root": 2,
    }


def test_overlay_provenance_summary_is_absent_for_a_config_only_replay():
    from hyperloom.orchestrator.phases.prelude import _overlay_provenance_summary

    assert _overlay_provenance_summary({"patches": [], "provenance": []}) == {}


def test_overlay_provenance_summary_tolerates_unusable_counts():
    from hyperloom.orchestrator.phases.prelude import _overlay_provenance_summary

    summary = _overlay_provenance_summary(
        {"patches": [], "provenance": [{"stack_index": 0, "artifacts_outside_root": "nope"}]}
    )

    assert summary["artifacts_outside_root"] == 0


# ---- the replay's own timeline event, recorded as the arc runs -------------
#
# These drive the real settling seams rather than the recorder directly, so
# they pin the wiring: that each gate writes its verdict where it rules, and
# that a refusal before dispatch closes an event of its own instead of leaving
# the timeline silent about a replay the session considered and declined.


def _replay_events(session_dir: Path) -> list[dict]:
    from hyperloom.inference_optimizer.session.sbd_v6 import read_timeline_events

    return [event for event in read_timeline_events(session_dir) if event.get("type") == "warm_replay"]


def _replay_ext(session_dir: Path) -> dict:
    events = _replay_events(session_dir)
    assert len(events) == 1, f"expected one warm_replay event, got {len(events)}"
    return events[0]["ext"]


def _in_flight_outcome() -> dict:
    return {
        "status": "in_flight",
        "warm_recipe_tier": "exact",
        "warm_recipe_conf": 0.85,
        "config_source": "recipe-abc",
        "config_donor_tier": "self",
        "expected_gain_pct": 25.0,
        "replay_task_id": "task-warm-replay-prelude",
    }


def _replay_task() -> "_StubTask":
    return _StubTask(
        params={
            "extra_server_args": "--attention-backend AITER",
            "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
        }
    )


def test_a_reproduced_replay_records_the_arc_it_actually_ran(tmp_path):
    """Every gate that ruled is on record, in the order it ruled."""
    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = _in_flight_outcome()
    with session_scope(tmp_path):
        coord.phase_prelude.promote_warm_replay(
            {"status": "succeeded", "output_throughput": 738.0}, task=_replay_task()
        )
        ext = _replay_ext(tmp_path)

    assert [row["gate"] for row in ext["gates"]] == [
        "tput_valid",
        "accuracy",
        "keep_threshold",
        "promotion",
        "params_present",
    ]
    # The eval found no round directory to read, so accuracy ran and could not
    # rule. That admits the replay rather than rejecting it, which is why the
    # arc still succeeded and nothing is named as having blocked it.
    assert [row["passed"] for row in ext["gates"]] == [True, None, True, True, True]
    assert ext["blocked_by"] is None
    assert ext["verdict"]["outcome_status"] == "reproduced"


def test_the_anchor_the_replay_was_judged_against_is_recorded_not_back_solved(tmp_path):
    """The enqueue anchor is written where it is used, so a re-baseline cannot rewrite it."""
    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = _in_flight_outcome()
    task = _replay_task()
    task.params["baseline_tput_anchor"] = 600.0
    with session_scope(tmp_path):
        coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": 738.0}, task=task)
        measurement = _replay_ext(tmp_path)["measurement"]

    assert measurement["before_tput"] == 600.0
    assert measurement["after_tput"] == 738.0
    assert measurement["gain_pct"] == pytest.approx(23.0)


def test_a_replay_that_measured_and_lost_is_rejected_rather_than_failed(tmp_path):
    """Drift is a judged rejection: the number was real and it lost."""
    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = _in_flight_outcome()
    task = _replay_task()
    with session_scope(tmp_path):
        # 600 -> 603 is +0.5%, under the cycle-0 keep threshold.
        coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": 603.0}, task=task)
        events = _replay_events(tmp_path)

    assert coord.shared_state.warm_replay_outcome["status"] == "drift"
    assert events[0]["status"] == "rejected"
    assert events[0]["ext"]["blocked_by"] == "keep_threshold"


def test_a_replay_that_lost_still_records_the_config_that_lost(tmp_path):
    """The config is recorded when it is measured, not when it is promoted."""
    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = _in_flight_outcome()
    task = _replay_task()
    with session_scope(tmp_path):
        coord.phase_prelude.promote_warm_replay({"status": "succeeded", "output_throughput": 603.0}, task=task)
        applied = _replay_ext(tmp_path)["applied"]

    assert applied["extra_server_args"] == "--attention-backend AITER"
    assert applied["extra_envs"] == {"VLLM_ROCM_USE_AITER": "1"}


def test_a_replay_that_lost_states_which_of_its_patches_landed(tmp_path):
    """One measurement covers every apply the replay made, so a replay that
    lost has to say whether what lost was the recipe or a patch that never
    went into the server that was measured."""
    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = _in_flight_outcome()
    task = _replay_task()
    result = {
        "status": "succeeded",
        "output_throughput": 603.0,
        "warm_patch_result": {
            "patches": [
                {
                    "patch_ref": "fix-attn.patch",
                    "timeline_index": 0,
                    "status": "git_apply",
                    "target_repo": "/opt/sglang",
                },
                {"patch_ref": "fix-moe.patch", "timeline_index": 1, "status": "failed", "reason": "git_apply_failed"},
            ]
        },
    }
    with session_scope(tmp_path):
        coord.phase_prelude.promote_warm_replay(result, task=task)
        items = _replay_ext(tmp_path)["applied"]["items"]

    assert [(row["ref"], row["applied"]) for row in items] == [
        ("fix-attn.patch", True),
        ("fix-moe.patch", False),
    ]
    assert items[1]["reason"] == "git_apply_failed"


def test_the_kernel_plan_is_on_the_event_before_the_ruling_prunes_it(tmp_path):
    """The keep ruling replaces the plan with the subset it kept, so an item
    that never applied is recoverable only if the dispatch recorded it. Read
    back through the recovery a killed replay gets, which is the case that
    cannot be reconstructed from state afterwards."""
    from hyperloom.inference_optimizer.breakdown.recorder.event_finalize import finalize_events
    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = _in_flight_outcome()
    coord.shared_state.warm_kernel_kb_plan = [
        {"column": "fusion", "patch_path": "/kb/fusion.patch", "apply_root": "/opt/sglang", "decision": "PENDING"},
        {
            "column": "rewrite",
            "patch_path": "/kb/rewrite.patch",
            "decision": "DEFERRED",
            "apply_result": {"status": "skipped", "reason": "no patch target under the active root"},
        },
        # Behind the one that stopped the sequence: never attempted, so it
        # holds no decision and must leave no row.
        {"column": "rewrite", "patch_path": "/kb/never-reached.patch"},
    ]
    with session_scope(tmp_path):
        coord.phase_prelude._open_warm_replay_timeline(task=_replay_task(), session_baseline_tput=600.0)
        finalize_events(tmp_path)
        items = _replay_ext(tmp_path)["applied"]["items"]

    assert [(row["ref"], row["applied"]) for row in items] == [
        ("/kb/fusion.patch", True),
        ("/kb/rewrite.patch", False),
    ]
    assert items[1]["reason"] == "no patch target under the active root"


def test_a_replay_the_session_declined_is_on_the_timeline_with_a_stable_code(tmp_path):
    """A skip is a decision, and its code is recorded rather than parsed back out of prose."""
    import asyncio

    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path, warm_replay_enabled=False)
    with session_scope(tmp_path):
        assert asyncio.run(coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)) is None
        events = _replay_events(tmp_path)

    assert len(events) == 1
    assert events[0]["status"] == "skipped"
    assert events[0]["ext"]["skip"]["code"] == "disabled_by_flag"


def test_a_skip_that_resolved_no_recipe_states_an_empty_request_not_an_invented_one(tmp_path):
    """The earliest refusals happen before the identity is read, and say so."""
    import asyncio

    from hyperloom.inference_optimizer.session.session_binding import session_scope

    coord = _make_coord(tmp_path)
    with session_scope(tmp_path):
        assert asyncio.run(coord.phase_prelude.maybe_enqueue_warm_replay(baseline_tput=600.0)) is None
        ext = _replay_ext(tmp_path)

    assert ext["skip"]["code"] == "no_warm_start_recipe"
    assert ext["request"]["tier"] == ""
    assert ext["request"]["donor"] is None


@pytest.mark.parametrize(
    ("e2el_ms", "expected_status", "stack_len"),
    [
        pytest.param(1211.0, "drift", 0, id="over-budget-rolls-back"),
        pytest.param(183.0, "reproduced", 1, id="in-budget-adopts"),
    ],
)
def test_promote_warm_replay_honours_the_latency_budget(tmp_path, e2el_ms, expected_status, stack_len):
    """The replay decides its own KEEP; an over-budget one must drift here, not be refused later by the lift."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.latency_budget_ms = 250.0
    coord.shared_state.warm_replay_outcome = {"status": "in_flight", "expected_gain_pct": 25.0}
    task = _StubTask(params={"extra_server_args": "--split 8", "baseline_tput_anchor": 600.0})
    coord.phase_prelude.promote_warm_replay(
        {"status": "succeeded", "output_throughput": 738.0, "e2el_mean_ms": e2el_ms},
        task=task,
    )

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == expected_status
    assert len(coord.shared_state.optimization_stack) == stack_len
    if expected_status == "drift":
        assert outcome["reason"] == "latency_budget_exceeded"


@pytest.mark.parametrize(
    ("power_w", "expected_status", "stack_len"),
    [
        pytest.param(812.0, "drift", 0, id="over-power-budget-rolls-back"),
        pytest.param(650.0, "reproduced", 1, id="in-power-budget-adopts"),
    ],
)
def test_promote_warm_replay_honours_the_power_budget(tmp_path, power_w, expected_status, stack_len):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.power_budget_w = 700.0
    coord.shared_state.warm_replay_outcome = {"status": "in_flight", "expected_gain_pct": 25.0}
    task = _StubTask(params={"extra_server_args": "--split 8", "baseline_tput_anchor": 600.0})
    coord.phase_prelude.promote_warm_replay(
        {"status": "succeeded", "output_throughput": 738.0, "gpu_power_by_gpu_w": {"4": power_w}}, task=task
    )

    outcome = coord.shared_state.warm_replay_outcome
    assert outcome["status"] == expected_status
    assert len(coord.shared_state.optimization_stack) == stack_len
    if expected_status == "drift":
        assert outcome["reason"] == "power_budget_exceeded"


_PREPARED_KERNEL = {
    "status": "prepared",
    "pending": [{"column": "attention"}],
    "extra_envs": {"FROM": "preparation"},
    "extra_server_args": "--from-preparation",
}


def test_a_current_remote_recipe_takes_its_kernel_overlay_from_the_replay_payload(tmp_path):
    """The replay payload, not the preparation result, carries a remote recipe's launch overlay."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())

    overlay = coord.phase_prelude._warm_kernel_overlay(
        _PREPARED_KERNEL,
        {"kernel_config": {"extra_envs": {"FROM": "replay"}, "extra_server_args": "--from-replay"}},
        True,
    )

    assert overlay["extra_envs"] == {"FROM": "replay"}
    assert overlay["extra_server_args"] == "--from-replay"


def test_a_local_recipe_takes_its_kernel_overlay_from_the_preparation(tmp_path):
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())

    overlay = coord.phase_prelude._warm_kernel_overlay(_PREPARED_KERNEL, {}, False)

    assert overlay["extra_envs"] == {"FROM": "preparation"}
    assert overlay["extra_server_args"] == "--from-preparation"


def test_a_preparation_that_prepared_nothing_carries_no_overlay(tmp_path):
    """Without pending kernels there is nothing to launch under, whatever the result says."""
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())

    overlay = coord.phase_prelude._warm_kernel_overlay({**_PREPARED_KERNEL, "pending": []}, {}, False)

    assert overlay["extra_envs"] == {}
    assert overlay["extra_server_args"] == ""


def test_a_clean_kernel_preparation_failure_is_not_refused_as_dirty(tmp_path):
    """Nothing was applied, so there is nothing to unwind and no reason to stop."""
    coord = _make_coord(tmp_path)

    refused = coord.phase_prelude._refused_dirty_warm_kernel({"status": "error", "reason": "geak said no"})

    assert refused is False
    assert coord.shared_state.stop_reason in (None, "")


def test_a_kernel_rollback_that_fails_stops_the_run(tmp_path, monkeypatch):
    """A tree that is neither the recipe's nor the baseline's cannot be measured on."""
    coord = _make_coord(tmp_path)
    coord.shared_state.warm_replay_pending = {
        "kernel_apply_results": [{"patch": "a"}],
        "kernel_snapshots": [{"path": "b"}],
    }
    monkeypatch.setattr(
        prelude_warm_kernel_mod,
        "revert_warm_kernel_patches",
        lambda *_args, **_kwargs: {"ok": False, "errors": ["could not restore kernel.py"]},
    )

    refused = coord.phase_prelude._refused_dirty_warm_kernel(
        {"status": "rollback_failed", "reason": "apply left a patched tree"}
    )

    assert refused is True
    assert coord.shared_state.stop_reason == "warm_replay_rollback_failed"
    pending = coord.shared_state.warm_replay_pending
    assert pending["status"] == "rollback_failed"
    assert pending["rollback_errors"] == ["could not restore kernel.py"]


def test_a_kernel_rollback_that_succeeds_refuses_without_stopping_the_run(tmp_path, monkeypatch):
    """The tree is whole again, so the next round may still run; this replay may not."""
    coord = _make_coord(tmp_path)
    coord.shared_state.warm_replay_pending = {
        "kernel_apply_results": [{"patch": "a"}],
        "kernel_snapshots": [{"path": "b"}],
    }
    monkeypatch.setattr(
        prelude_warm_kernel_mod, "revert_warm_kernel_patches", lambda *_a, **_k: {"ok": True, "errors": []}
    )

    refused = coord.phase_prelude._refused_dirty_warm_kernel({"status": "error", "reason": "apply left a patched tree"})

    assert refused is True
    assert coord.shared_state.stop_reason in (None, "")
    assert coord.shared_state.warm_replay_pending == {}


_STOCK_ENVIRON = "# sglang environ\nSGLANG_X = 0\n"
_PPE_OVERLAY = """\
diff --git a/python/sglang/srt/environ.py b/python/sglang/srt/environ.py
--- a/python/sglang/srt/environ.py
+++ b/python/sglang/srt/environ.py
@@ -1,2 +1,3 @@
 # sglang environ
 SGLANG_X = 0
+SGLANG_PARALLEL_PROMPT_ENCODE = 1
diff --git a/python/sglang/srt/ppe.py b/python/sglang/srt/ppe.py
new file mode 100644
--- /dev/null
+++ b/python/sglang/srt/ppe.py
@@ -0,0 +1 @@
+ENABLED = True
"""


def _stock_sglang_tree(root: Path) -> Path:
    (root / "python" / "sglang" / "srt").mkdir(parents=True)
    (root / "python" / "sglang" / "srt" / "environ.py").write_text(_STOCK_ENVIRON, encoding="utf-8")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "stock"]):
        subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True)
    return root


def _replayed_on_a_git_tree(tmp_path: Path) -> tuple[Coordinator, Path, dict, dict]:
    """A warm replay that applied the PPE overlay to a real SGLang checkout, measured and ready to promote."""
    from hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches import (
        _apply_warm_patches,
        _stamp_warm_patch_outcome,
    )

    tree = _stock_sglang_tree(tmp_path / "sglang")
    params = {
        "baseline_tput_anchor": 600.0,
        "required_patch_timeline": True,
        "patches": [
            {
                "patch_file": "patch/overlays/000001/00-realized.patch",
                "patch_content": _PPE_OVERLAY,
                "framework_root": str(tree),
            }
        ],
        "extra_server_args": "--recipe",
        "extra_envs": {},
    }
    workspace = tmp_path / "runs" / "replay_warm_recipe" / "warm"
    workspace.mkdir(parents=True)
    result = {"status": "succeeded", "output_throughput": 612.0, "workspace": str(workspace)}
    _stamp_warm_patch_outcome(result, _apply_warm_patches(params, workspace), params)
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    return coord, tree, result, params


def _tree_git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True).stdout


def test_a_promoted_warm_replay_patch_is_reinstalled_on_a_fresh_tree(tmp_path):
    """The overlay a warm replay applied is part of current_best, so a resume onto a stock tree has to put it back."""
    import shutil

    from hyperloom.orchestrator.source_snapshot import install_source_layers

    coord, tree, result, params = _replayed_on_a_git_tree(tmp_path)

    coord.phase_prelude.promote_warm_replay(result, task=_StubTask(params=params))
    shutil.rmtree(tree)
    _stock_sglang_tree(tree)
    installed = install_source_layers(coord.shared_state.optimization_stack)

    assert installed.failed == []
    assert installed.unreproducible == []
    assert (tree / "python" / "sglang" / "srt" / "environ.py").read_text(encoding="utf-8") == (
        _STOCK_ENVIRON + "SGLANG_PARALLEL_PROMPT_ENCODE = 1\n"
    )
    assert (tree / "python" / "sglang" / "srt" / "ppe.py").read_text(encoding="utf-8") == "ENABLED = True\n"


def test_a_candidate_after_a_promoted_warm_replay_still_benches_its_overlays(tmp_path):
    """Every integrate_patch candidate sets uncommitted work aside first, so the adopted overlays have to be committed."""
    coord, tree, result, params = _replayed_on_a_git_tree(tmp_path)
    stock_head = _tree_git(tree, "rev-parse", "HEAD").strip()

    coord.phase_prelude.promote_warm_replay(result, task=_StubTask(params=params))

    assert _tree_git(tree, "rev-parse", "HEAD~1").strip() == stock_head
    assert _tree_git(tree, "status", "--porcelain") == ""
    assert "SGLANG_PARALLEL_PROMPT_ENCODE = 1" in _tree_git(tree, "show", "HEAD:python/sglang/srt/environ.py")
    assert _tree_git(tree, "show", "HEAD:python/sglang/srt/ppe.py") == "ENABLED = True\n"


def test_a_warm_replay_the_lift_refuses_leaves_the_tree_stock(tmp_path):
    coord, tree, result, params = _replayed_on_a_git_tree(tmp_path)
    stock_head = _tree_git(tree, "rev-parse", "HEAD").strip()
    coord.shared_state.current_best = {"action": "explore", "tput": 800.0, "extra_server_args": "", "extra_envs": {}}

    verdict = coord.phase_prelude.promote_warm_replay(result, task=_StubTask(params=params))

    assert verdict is Verdict.REVERTED
    assert _tree_git(tree, "rev-parse", "HEAD").strip() == stock_head
    assert _tree_git(tree, "status", "--porcelain") == ""
    assert (tree / "python" / "sglang" / "srt" / "environ.py").read_text(encoding="utf-8") == _STOCK_ENVIRON


def _refuse_the_commit_on(monkeypatch, tree):
    """Make the commit of the kept files fail on ``tree`` as git failing would, and run as it does elsewhere."""
    from hyperloom.orchestrator.phases import warm_replay_stack

    def _commit(checkout, files, message):
        if checkout.top == tree:
            raise OSError(f"git update-ref: cannot lock ref 'HEAD': {tree}")
        return commit_paths(checkout, files, message)

    monkeypatch.setattr(warm_replay_stack, "commit_paths", _commit)


def test_a_warm_replay_whose_overlays_cannot_be_committed_is_not_adopted(tmp_path, monkeypatch):
    coord, tree, result, params = _replayed_on_a_git_tree(tmp_path)
    _refuse_the_commit_on(monkeypatch, tree)

    verdict = coord.phase_prelude.promote_warm_replay(result, task=_StubTask(params=params))

    assert verdict is not Verdict.ADOPTED
    assert coord.shared_state.optimization_stack == []
    assert coord.shared_state.warm_replay_outcome["status"] == "promotion_failed"
    assert "cannot be committed" in coord.shared_state.warm_replay_outcome["reason"]
    assert _tree_git(tree, "status", "--porcelain") == ""
    assert (tree / "python" / "sglang" / "srt" / "environ.py").read_text(encoding="utf-8") == _STOCK_ENVIRON


def test_a_commit_failing_on_one_tree_leaves_every_tree_stock(tmp_path, monkeypatch):
    from hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches import (
        _apply_warm_patches,
        _stamp_warm_patch_outcome,
    )

    trees = [_stock_sglang_tree(tmp_path / name) for name in ("sglang", "tuning")]
    stock_heads = [_tree_git(tree, "rev-parse", "HEAD").strip() for tree in trees]
    params = {
        "baseline_tput_anchor": 600.0,
        "required_patch_timeline": True,
        "patches": [
            {"patch_file": f"patch/overlays/000001/0{i}.patch", "patch_content": _PPE_OVERLAY, "framework_root": str(t)}
            for i, t in enumerate(trees)
        ],
        "extra_server_args": "--recipe",
        "extra_envs": {},
    }
    workspace = tmp_path / "runs" / "replay_warm_recipe" / "warm"
    workspace.mkdir(parents=True)
    result = {"status": "succeeded", "output_throughput": 612.0, "workspace": str(workspace)}
    _stamp_warm_patch_outcome(result, _apply_warm_patches(params, workspace), params)
    _refuse_the_commit_on(monkeypatch, trees[1])
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}

    coord.phase_prelude.promote_warm_replay(result, task=_StubTask(params=params))

    assert coord.shared_state.warm_replay_outcome["status"] == "promotion_failed"
    for tree, stock_head in zip(trees, stock_heads):
        assert _tree_git(tree, "rev-parse", "HEAD").strip() == stock_head
        assert (tree / "python" / "sglang" / "srt" / "environ.py").read_text(encoding="utf-8") == _STOCK_ENVIRON


def test_a_resume_rolls_back_a_replay_that_died_after_committing_its_overlays(tmp_path):
    coord, tree, result, params = _replayed_on_a_git_tree(tmp_path)
    stock_head = _tree_git(tree, "rev-parse", "HEAD").strip()
    coord.shared_state.warm_replay_pending = {"task_id": "warm", "recipe_patch_trees": result["warm_patch_trees"]}
    promoted, _ = coord.phase_prelude._resolve_promoted_recipe_checkout(result, _StubTask(params=params))
    assert promoted

    persisted = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    coord.shared_state.warm_replay_pending = persisted["warm_replay_pending"]
    rollback = coord.phase_prelude.rollback_combined_warm({}, None)

    assert rollback["errors"] == []
    assert _tree_git(tree, "rev-parse", "HEAD").strip() == stock_head
    assert (tree / "python" / "sglang" / "srt" / "environ.py").read_text(encoding="utf-8") == _STOCK_ENVIRON


_STALE_OVERLAY = """\
diff --git a/python/sglang/srt/environ.py b/python/sglang/srt/environ.py
--- a/python/sglang/srt/environ.py
+++ b/python/sglang/srt/environ.py
@@ -1,2 +1,2 @@
 # sglang environ
-SGLANG_Y = 0
+SGLANG_Y = 1
"""
_KERNEL_PATCH = """\
diff --git a/pkg/kernel.py b/pkg/kernel.py
--- a/pkg/kernel.py
+++ b/pkg/kernel.py
@@ -1 +1 @@
-stock-kernel
+replayed-kernel
"""


def _combined_replay_whose_overlay_fails(tmp_path: Path) -> tuple[Coordinator, Path, Path, _StubTask, dict]:
    """A combined replay: the kernel half landed, and the second required overlay does not apply.

    Returns the Coordinator, the framework checkout, the kernel file, the replay task and the round's result.
    """
    from hyperloom.orchestrator.actions.executors._kernel_agent_tool import _maybe_apply_kernel_patch
    from hyperloom.orchestrator.actions.executors.baseline import BaselineExecutor

    tree = _stock_sglang_tree(tmp_path / "sglang")
    kernel_root, materialized = tmp_path / "kernels", tmp_path / "materialized"
    for root, text in ((kernel_root, "stock-kernel\n"), (materialized, "replayed-kernel\n")):
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "kernel.py").write_text(text, encoding="utf-8")
    kernel_patch = tmp_path / "kernel.patch"
    kernel_patch.write_text(_KERNEL_PATCH, encoding="utf-8")
    kernel_file = kernel_root / "pkg" / "kernel.py"
    applied = _maybe_apply_kernel_patch(
        {
            "patch_path": str(kernel_patch),
            "target_file": str(kernel_file),
            "snapshot_dir": str(materialized),
            "kernel_repo": str(kernel_root),
        },
        session_dir=tmp_path,
        kernel_id="replayed",
    )
    assert applied["status"] == "ok"
    assert kernel_file.read_text(encoding="utf-8") == "replayed-kernel\n"

    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 5.0}
    coord.shared_state.warm_replay_pending = {
        "task_id": "warm",
        "status": "enqueued",
        "kernel_apply_results": [applied],
        "kernel_snapshots": [],
    }
    params = {
        "baseline_tput_anchor": 600.0,
        "required_patch_timeline": True,
        "patches": [
            {"patch_file": f"patch/overlays/000001/0{idx}.patch", "patch_content": text, "framework_root": str(tree)}
            for idx, text in enumerate((_PPE_OVERLAY, _STALE_OVERLAY))
        ],
        "warm_kernel_apply_results": [applied],
        "warm_kernel_snapshots": [],
    }
    workspace = tmp_path / "runs" / "replay_warm_recipe" / "warm"
    workspace.mkdir(parents=True)
    executor = BaselineExecutor(session_dir=tmp_path)
    application = executor._prepare_round_patches(params, workspace, coord.shared_state)
    assert application["status"] == "failed"
    result = executor._roll_back_failed_patches(application, workspace, coord.shared_state)
    return coord, tree, kernel_file, _StubTask(task_id="warm", params=params, state="failed"), result


def test_a_failed_required_overlay_leaves_the_kernel_half_to_the_settle(tmp_path):
    coord, tree, kernel_file, task, result = _combined_replay_whose_overlay_fails(tmp_path)

    assert result["status"] == result["error_class"] == "required_patch_failed"
    assert "warm_kernel_rolled_back" not in result
    assert _tree_git(tree, "status", "--porcelain", "--ignored") == ""
    assert kernel_file.read_text(encoding="utf-8") == "replayed-kernel\n"
    pending = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["warm_replay_pending"]
    assert pending["kernel_apply_results"] == task.params["warm_kernel_apply_results"]
    assert not [key for key in pending if key.startswith("recipe_patch_")]

    verdict = coord.phase_prelude.promote_warm_replay(result, task=task)

    assert verdict is Verdict.FAILED
    assert kernel_file.read_text(encoding="utf-8") == "stock-kernel\n"
    assert _tree_git(tree, "status", "--porcelain", "--ignored") == ""
    outcome = coord.shared_state.warm_replay_outcome
    assert (outcome["status"], outcome["error_class"]) == ("failed", "required_patch_failed")
    assert coord.shared_state.stop_reason in (None, "")
    assert coord.shared_state.warm_replay_pending == {}


def test_a_resume_after_the_kernel_half_was_reverted_but_not_saved_rolls_back_cleanly(tmp_path):
    coord, tree, kernel_file, task, result = _combined_replay_whose_overlay_fails(tmp_path)
    before_the_settle = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["warm_replay_pending"]
    assert coord.phase_prelude.rollback_combined_warm(result, task) == {"ok": True, "errors": []}

    coord.shared_state.warm_replay_pending = before_the_settle
    rollback = coord.phase_prelude.rollback_combined_warm({}, None)

    assert rollback == {"ok": True, "errors": []}
    assert kernel_file.read_text(encoding="utf-8") == "stock-kernel\n"
    assert _tree_git(tree, "status", "--porcelain", "--ignored") == ""
    assert coord.shared_state.stop_reason in (None, "")
    assert coord.shared_state.warm_replay_pending == {}


def test_a_refused_replay_leaves_an_overlay_the_tree_already_held_uncommitted(tmp_path):
    from hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches import (
        _apply_warm_patches,
        _stamp_warm_patch_outcome,
    )

    tree = _stock_sglang_tree(tmp_path / "sglang")
    stock_head = _tree_git(tree, "rev-parse", "HEAD").strip()
    overlay = tmp_path / "ppe.patch"
    overlay.write_text(_PPE_OVERLAY, encoding="utf-8")
    _tree_git(tree, "apply", str(overlay))
    held = _tree_git(tree, "status", "--porcelain")
    params = {
        "baseline_tput_anchor": 600.0,
        "required_patch_timeline": True,
        "patches": [
            {"patch_file": "patch/overlays/000001/00.patch", "patch_content": _PPE_OVERLAY, "framework_root": str(tree)}
        ],
        "extra_server_args": "--recipe",
        "extra_envs": {},
    }
    workspace = tmp_path / "runs" / "replay_warm_recipe" / "warm"
    workspace.mkdir(parents=True)
    result = {"status": "succeeded", "output_throughput": 612.0, "workspace": str(workspace)}
    _stamp_warm_patch_outcome(result, _apply_warm_patches(params, workspace), params)
    assert [p["status"] for p in result["warm_patch_result"]["patches"]] == ["present_in_dirty_worktree"]
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    coord.shared_state.current_best = {"action": "explore", "tput": 800.0, "extra_server_args": "", "extra_envs": {}}

    verdict = coord.phase_prelude.promote_warm_replay(result, task=_StubTask(params=params))

    assert verdict is Verdict.REVERTED
    assert _tree_git(tree, "rev-parse", "HEAD").strip() == stock_head
    assert _tree_git(tree, "status", "--porcelain") == held


def test_a_promotion_commit_that_cannot_be_undone_fails_the_rollback(tmp_path, monkeypatch):
    """A tree the replay did not write to skips the restore, so a failed undo has nothing else to catch it."""
    from hyperloom.orchestrator.actions.executors.benchmark_run.warm_patches import (
        _apply_warm_patches,
        _stamp_warm_patch_outcome,
    )
    from hyperloom.orchestrator.phases import warm_replay_stack

    tree = _stock_sglang_tree(tmp_path / "sglang")
    overlay = tmp_path / "ppe.patch"
    overlay.write_text(_PPE_OVERLAY, encoding="utf-8")
    _tree_git(tree, "apply", str(overlay))
    params = {
        "baseline_tput_anchor": 600.0,
        "required_patch_timeline": True,
        "patches": [
            {"patch_file": "patch/overlays/000001/00.patch", "patch_content": _PPE_OVERLAY, "framework_root": str(tree)}
        ],
        "extra_server_args": "--recipe",
        "extra_envs": {},
    }
    workspace = tmp_path / "runs" / "replay_warm_recipe" / "warm"
    workspace.mkdir(parents=True)
    result = {"status": "succeeded", "output_throughput": 612.0, "workspace": str(workspace)}
    _stamp_warm_patch_outcome(result, _apply_warm_patches(params, workspace), params)
    coord = _make_coord(tmp_path, warm_start_recipe=_warm_recipe_t1())
    coord.shared_state.baseline_tput = 600.0
    coord.shared_state.warm_replay_outcome = {"expected_gain_pct": 0.0}
    coord.shared_state.current_best = {"action": "explore", "tput": 800.0, "extra_server_args": "", "extra_envs": {}}
    run_git = warm_replay_stack._run_git_cp

    def _index_locked(args, **kwargs):
        if "reset" in args:
            (tree / ".git" / "index.lock").write_text("", encoding="utf-8")
        return run_git(args, **kwargs)

    monkeypatch.setattr(warm_replay_stack, "_run_git_cp", _index_locked)

    verdict = coord.phase_prelude.promote_warm_replay(result, task=_StubTask(params=params))

    assert verdict is Verdict.FAILED
    assert coord.shared_state.warm_replay_outcome["status"] == "rollback_failed"


@pytest.mark.parametrize("failure", ["head", "parent"])
def test_an_unreadable_promotion_commit_fails_the_rollback(tmp_path, monkeypatch, failure):
    from hyperloom.orchestrator.phases import warm_replay_stack

    tree = _stock_sglang_tree(tmp_path / "sglang")
    pre_sha = _tree_git(tree, "rev-parse", "HEAD").strip()
    _tree_git(
        tree,
        "-c",
        "user.name=Hyperloom Tests",
        "-c",
        "user.email=tests@hyperloom.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "promote overlays",
    )
    pending = {"recipe_overlays_committed": True}

    if failure == "head":
        monkeypatch.setattr(warm_replay_stack, "_git_head_sha", lambda _root: "")
    else:
        monkeypatch.setattr(warm_replay_stack, "_run_git_cp", lambda *_args, **_kwargs: None)

    error = warm_replay_stack.uncommit_promoted_overlays(pending, str(tree), pre_sha)

    assert "promotion_commit_state_unreadable" in error
