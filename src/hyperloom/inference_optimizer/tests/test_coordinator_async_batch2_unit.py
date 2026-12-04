# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Batch 2 coverage for Coordinator: synchronous context readers, resume
replay, specialist result recording, and lifecycle teardown (stop / Recipe
KB T4 safety net)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.orchestrator.knowledge.knowledge_plane import KnowledgePlane
from hyperloom.orchestrator.roles import Backend
from hyperloom.orchestrator.roles.mcp_context_tools import ContextProvider, _make_handler
from hyperloom.orchestrator.tests.mock_backend import MockBackend, ScriptedPlan
from hyperloom.inference_optimizer.session.optimization_journal import Verdict
from hyperloom.orchestrator.actions.executors.explore import STACK_REVALIDATE_SOURCE
from hyperloom.orchestrator.delivery.change import (
    ChangeWindow,
    Phase,
    Undone,
    Written,
    open_window,
    reopen_window,
    window_record,
)
from hyperloom.orchestrator.delivery.checkout import checkout_of
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.loop.reactor_turn import trace_mcp_setup
from hyperloom.inference_optimizer.breakdown.stop_reasons import PATCH_RECOVERY_INCOMPLETE_STOP_REASON
from hyperloom.orchestrator.loop._promote_outcome import IntegrateRecoveryIncomplete
from hyperloom.orchestrator.state.task_registry import Task, TaskSpec
from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.orchestrator.actions.executors.patching import _patch_artifacts as patch_artifacts
from hyperloom.orchestrator.actions.executors.patching import _patch_sources as patch_sources
from hyperloom.orchestrator.phases import phase_transitions
from hyperloom.orchestrator.phases.machine_state import resolve_keep_threshold

from ._booked_results import book_result, record_outcome
from ._dispatch_helpers import wait_for_running_action


def _idle_intent() -> Intent:
    return Intent(type=IntentType.SEND_MESSAGE, payload={"topic": "observation", "body_md": "ok"})


def _silent_plan() -> ScriptedPlan:
    return ScriptedPlan(turns=[], default_intent=_idle_intent())


def _build_backends() -> dict[str, Backend]:
    return {"orchestration": MockBackend(_silent_plan(), name="orchestration")}


_OVERLAY = "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1 +1 @@\n-stock\n+replayed\n"


def _pending_replay_window(coord: Coordinator, tmp_path: Path) -> tuple[Path, str]:
    """An install tree a replay's overlay was landed in before the process died; the patched file and the window id."""
    from hyperloom.orchestrator.delivery.change import Written, open_window

    target = tmp_path / "dist-packages" / "pkg" / "mod.py"
    target.parent.mkdir(parents=True)
    target.write_text("stock\n", encoding="utf-8")
    window = open_window(coord.session_dir, "replay_warm_recipe", "warm")
    assert isinstance(window.land(tmp_path / "dist-packages", _OVERLAY, "000_overlay.diff"), Written)
    assert target.read_text(encoding="utf-8") == "replayed\n"
    return target, window.id


@pytest.mark.asyncio
async def test_resume_rolls_back_recipe_checkout_and_kernel(
    coord: Coordinator,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    kernel_restores: list[dict] = []
    import hyperloom.orchestrator.actions.executors._kernel_agent_tool as kernel_agent_tool
    from hyperloom.orchestrator.delivery.change import Phase, window_record

    monkeypatch.setattr(
        kernel_agent_tool,
        "_maybe_revert_kernel_patch",
        lambda result: kernel_restores.append(result) or {"status": "ok"},
    )
    task, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(
            kind="replay_warm_recipe",
            params={},
            idempotency_key="resume-warm",
        ),
    )
    target, window_id = _pending_replay_window(coord, tmp_path)
    coord.shared_state.warm_replay_pending = {
        "task_id": task.task_id,
        "recipe_window": window_id,
        "kernel_apply_results": [{"manifest_path": "/tmp/m"}],
    }
    report = {"fixes": [], "warnings": []}

    assert coord.writeback._resume_undo_open_change_windows(report) is True
    assert report["fixes"] == [], "the replay's window is its own recovery's to settle"
    await coord.writeback._resume_recover_pending_warm_replay(report)

    assert target.read_text(encoding="utf-8") == "stock\n"
    assert window_record(coord.session_dir, window_id).phase is Phase.RESTORED
    assert kernel_restores == [{"manifest_path": "/tmp/m"}]
    assert coord.shared_state.warm_replay_pending == {}
    assert report["fixes"][0]["kind"] == "recovered_pending_warm_replay"
    assert report["fixes"][0]["task_state"] == "cancelled"
    assert (await coord.tasks.get(task.task_id)).state == "cancelled"


@pytest.mark.asyncio
async def test_resume_retains_a_pending_replay_whose_window_cannot_be_read(
    coord: Coordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel_restores: list[dict] = []
    import hyperloom.orchestrator.actions.executors._kernel_agent_tool as kernel_agent_tool

    monkeypatch.setattr(
        kernel_agent_tool,
        "_maybe_revert_kernel_patch",
        lambda result: kernel_restores.append(result) or {"status": "ok"},
    )
    coord.shared_state.warm_replay_pending = {
        "task_id": "warm-recipe-unarmed",
        "recipe_window": "replay_warm_recipe-gone-00000000",
        "kernel_apply_results": [{"manifest_path": "/tmp/kernel"}],
    }
    report = {"fixes": [], "warnings": []}

    await coord.writeback._resume_recover_pending_warm_replay(report)

    assert coord.shared_state.warm_replay_pending["status"] == "rollback_failed"
    [error] = coord.shared_state.warm_replay_pending["rollback_errors"]
    assert error.startswith("recipe:replay_warm_recipe-gone-00000000:")
    assert report["warnings"][0]["kind"] == "resume_warm_rollback_failed"
    assert report["fixes"] == []
    assert kernel_restores == [{"manifest_path": "/tmp/kernel"}]
    assert coord.shared_state.stop_reason == "warm_replay_rollback_failed"


@pytest.mark.asyncio
async def test_resume_retains_pending_when_any_restore_fails(
    coord: Coordinator,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from hyperloom.orchestrator.delivery import change

    target, window_id = _pending_replay_window(coord, tmp_path)

    def _refuse(*_args: object) -> bool:
        raise OSError("restore failed")

    monkeypatch.setattr(change, "restore_file", _refuse)
    coord.shared_state.warm_replay_pending = {
        "task_id": "warm-failed",
        "recipe_window": window_id,
        "kernel_apply_results": [],
    }
    report = {"fixes": [], "warnings": []}

    await coord.writeback._resume_recover_pending_warm_replay(report)

    assert coord.shared_state.warm_replay_pending["status"] == "rollback_failed"
    assert coord.shared_state.warm_replay_pending["rollback_errors"] == [f"recipe:{target}: restore failed"]
    assert target.read_text(encoding="utf-8") == "replayed\n"
    assert report["warnings"][0]["kind"] == "resume_warm_rollback_failed"
    assert report["fixes"] == []


@pytest.fixture
def coord(session_dir) -> Coordinator:
    return Coordinator(session_dir, backends=_build_backends())


# -- _context_inbox_reader --------------------------------------------------
def test_trace_mcp_setup_persists_diagnostics(coord: Coordinator) -> None:
    backend = SimpleNamespace(
        model="claude-test",
        get_mcp_setup_diagnostic=lambda: {
            "sdk_name": "claude_agent_sdk",
            "emit_intent": {"offered": True},
        },
    )

    trace_mcp_setup(coord.session_dir, backend)

    setup = json.loads((coord.session_dir / "agents" / "orchestration" / "mcp_setup.json").read_text())
    assert setup["emit_intent"]["offered"] is True


@pytest.mark.asyncio
async def test_context_inbox_reader_survives_scalar_specialist_findings(coord: Coordinator) -> None:
    """``new_findings`` / ``residual_questions`` reach the row from the specialist's own JSON.

    The schema asks for a list, but a model writes it, so a bare scalar can arrive
    there. The inbox is rendered on every orchestration round, so a scalar that
    raises costs the whole session, not one row, and one counted by ``len`` reports
    the character count of a string as a finding count.
    """
    for findings, questions in ((5, 3), ("one finding", "is the tokenizer the bound?")):
        done = {"summary": "fp8 kv cache holds", "new_findings": findings, "residual_questions": questions}
        await book_result(coord, "specialist", {"specialist_done": done})
        out = coord.conversation._context_inbox_reader()
        assert "fp8 kv cache holds" in out
        assert "findings=1" in out
        assert "questions=1" in out

    done = {"new_findings": ["a", "b"], "residual_questions": ["q"]}
    await book_result(coord, "specialist", {"specialist_done": done})
    out = coord.conversation._context_inbox_reader()
    assert "findings=2" in out
    assert "questions=1" in out


# -- context reader failure surface -----------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "source", "tool"),
    [
        ("bus", "inbox_context_sync", "get_inbox"),
        ("bus", "recent_outcomes_context_sync", "get_recent_outcomes"),
        ("tasks", "running_context_sync", "get_running_tasks"),
    ],
)
async def test_context_reader_failure_carries_traceback_to_the_log(
    coord: Coordinator,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    owner: str,
    source: str,
    tool: str,
) -> None:
    def _boom(*_args, **_kwargs):
        raise RuntimeError("projection read exploded")

    monkeypatch.setattr(getattr(coord, owner), source, _boom)
    provider = ContextProvider(
        shared_state=coord.shared_state,
        session_dir=coord.session_dir,
        inbox_reader=coord.conversation._context_inbox_reader,
        recent_outcomes_reader=coord.conversation._context_recent_outcomes_reader,
        running_tasks_reader=coord.conversation._context_running_tasks_reader,
        reference_reader=coord.conversation._context_reference_reader,
    )

    with caplog.at_level(logging.ERROR, logger="hyperloom.orchestrator.roles.mcp_context_tools"):
        out = await _make_handler(provider, tool)({})

    assert out["is_error"] is True
    assert "projection read exploded" in out["content"][0]["text"]
    assert "Traceback (most recent call last)" in caplog.text


@pytest.mark.asyncio
async def test_resume_consistency_marks_unvalidated_keeps(coord: Coordinator) -> None:
    coord.writeback._resumed_from["is_resume"] = True
    coord.shared_state.optimization_stack = [
        {
            "action": "explore",
            "variant_name": "v1",
            "candidate_extra_server_args": "--a 1",
            "extra_envs": {"A": "1"},
            "tput": 110.0,
        },
        {
            "action": "integrate_patch",
            "variant_name": "p1",
            "candidate_extra_server_args": "--b 2",
            "extra_envs": {"B": "2"},
            "tput": 120.0,
        },
    ]
    coord.shared_state.cumulative_gain_validated_stack_len = 1
    coord.shared_state.current_best = {"extra_server_args": "--a 1 --b 2", "extra_envs": {"A": "1", "B": "2"}}

    report = await coord.writeback._resume_consistency_pass()

    warning_kinds = {w["kind"] for w in report["warnings"]}
    assert "resume_unvalidated_keeps" in warning_kinds
    assert coord.shared_state.optimization_stack_has_unvalidated_keeps()


@pytest.mark.asyncio
async def test_resume_consistency_leaves_current_best_alone(coord: Coordinator) -> None:
    """Resume must not rewrite the config; a stack replay loses ablated envs."""
    coord.writeback._resumed_from["is_resume"] = True
    coord.shared_state.optimization_stack = [
        {
            "action": "explore",
            "variant_name": "v1",
            "candidate_extra_server_args": "--a 1",
            "extra_envs": {"OLD": "1"},
            "tput": 110.0,
        },
        {
            "action": "explore",
            "variant_name": "v2",
            "candidate_extra_server_args": "--b 2",
            "extra_envs": {"NEW": "1"},
            "unset_envs": ["OLD"],
            "tput": 120.0,
        },
    ]
    coord.shared_state.cumulative_gain_validated_stack_len = 2
    coord.shared_state.current_best = {"extra_server_args": "--b 2", "extra_envs": {"NEW": "1"}}

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.current_best["extra_envs"] == {"NEW": "1"}
    assert coord.shared_state.current_best["extra_server_args"] == "--b 2"
    assert not any(
        isinstance(w, dict) and w.get("kind") == "resume_inconsistent_current_best" for w in report["warnings"]
    )
    assert "rebuilt_current_best_config_from_stack" not in report["fixes"]


@pytest.mark.asyncio
async def test_resume_leaves_the_inferencex_path_of_a_state_that_recorded_an_active_checkout(
    coord: Coordinator,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """A state written before the switch names an InferenceX tree; the pinned client is inference_suite's, not that."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    active = tmp_path / "active-inferencex"
    (active / "benchmarks").mkdir(parents=True)
    (active / "benchmarks" / "benchmark_lib.sh").write_text("#!/bin/bash\n")
    pinned = tmp_path / "InferenceX@pin"
    state = {**coord.shared_state.to_dict(), "active_inferencex_path": str(active)}
    (coord.session_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    coord.shared_state = SharedState.load_or_init(coord.session_dir)
    coord.writeback._resumed_from["is_resume"] = True
    monkeypatch.setenv("INFERENCEX_PATH", str(pinned))

    report = await coord.writeback._resume_consistency_pass()

    assert os.environ["INFERENCEX_PATH"] == str(pinned)
    assert "active_inferencex_path" not in coord.shared_state.to_dict()
    assert not any(isinstance(w, dict) and "inferencex" in str(w.get("kind")) for w in report["warnings"])


def _source_layer_entry(
    tmp_path: Path, name: str, framework_root: Path, files: dict[str, str | None], *, complete: bool = True
) -> dict:
    """A kept ``source_patch`` stack entry whose durable snapshot holds ``files``; ``None`` marks a deletion."""
    snapshot = tmp_path / "optimization_stack" / "src" / name
    rows = []
    for rel, text in files.items():
        if text is None:
            rows.append({"rel": rel, "op": "delete"})
            continue
        target = snapshot / "files" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        rows.append({"rel": rel, "op": "upsert"})
    (snapshot / "manifest.json").write_text(
        json.dumps({"schema_version": 2, "complete": complete, "files": rows}), encoding="utf-8"
    )
    return {
        "action": "integrate_patch",
        "scope": "source_patch",
        "variant_name": name,
        "framework_root": str(framework_root),
        "source_snapshot": str(snapshot),
        "source_snapshot_complete": complete,
        "tput": 120.0,
    }


def _resume_with_stack(coord: Coordinator, stack: list[dict]) -> None:
    coord.writeback._resumed_from["is_resume"] = True
    coord.shared_state.optimization_stack = stack
    coord.shared_state.cumulative_gain_validated_stack_len = len(stack)


@pytest.mark.asyncio
async def test_resume_reinstalls_the_kept_source_layer_on_a_fresh_tree(coord: Coordinator, tmp_path: Path) -> None:
    """A resumed session on a pristine framework tree gets its kept patches back before any bench measures it."""
    tree = tmp_path / "vllm"
    (tree / "v1").mkdir(parents=True)
    (tree / "envs.py").write_text("stock envs\n", encoding="utf-8")
    entry = _source_layer_entry(
        tmp_path, "kv_window", tree, {"envs.py": "patched envs\n", "v1/rocm_aiter_mla.py": "patched mla\n"}
    )
    _resume_with_stack(coord, [entry])

    report = await coord.writeback._resume_consistency_pass()

    assert (tree / "envs.py").read_text(encoding="utf-8") == "patched envs\n"
    assert (tree / "v1" / "rocm_aiter_mla.py").read_text(encoding="utf-8") == "patched mla\n"
    restored = [
        fix for fix in report["fixes"] if isinstance(fix, dict) and fix.get("kind") == "reinstalled_source_layer"
    ]
    assert [sorted(fix["files"]) for fix in restored] == [
        [str(tree / "envs.py"), str(tree / "v1" / "rocm_aiter_mla.py")]
    ]


@pytest.mark.asyncio
async def test_resume_leaves_a_tree_that_already_carries_the_source_layer_alone(
    coord: Coordinator, tmp_path: Path
) -> None:
    tree = tmp_path / "vllm"
    tree.mkdir()
    (tree / "envs.py").write_text("patched envs\n", encoding="utf-8")
    _resume_with_stack(coord, [_source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n"})])

    report = await coord.writeback._resume_consistency_pass()

    assert not any(isinstance(fix, dict) and fix.get("kind") == "reinstalled_source_layer" for fix in report["fixes"])


@pytest.mark.asyncio
async def test_resume_installs_the_last_kept_state_of_a_file_two_patches_touch(
    coord: Coordinator, tmp_path: Path
) -> None:
    tree = tmp_path / "vllm"
    tree.mkdir()
    (tree / "envs.py").write_text("stock envs\n", encoding="utf-8")
    _resume_with_stack(
        coord,
        [
            _source_layer_entry(tmp_path, "first", tree, {"envs.py": "first\n", "gone.py": None}),
            _source_layer_entry(tmp_path, "second", tree, {"envs.py": "second\n"}),
        ],
    )
    (tree / "gone.py").write_text("stock\n", encoding="utf-8")

    await coord.writeback._resume_consistency_pass()

    assert (tree / "envs.py").read_text(encoding="utf-8") == "second\n"
    assert not (tree / "gone.py").exists()


@pytest.mark.asyncio
async def test_resume_halts_when_a_kept_snapshot_cannot_be_installed(coord: Coordinator, tmp_path: Path) -> None:
    tree = tmp_path / "vllm"
    tree.mkdir()
    entry = _source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n"})
    (Path(entry["source_snapshot"]) / "files" / "envs.py").unlink()
    _resume_with_stack(coord, [entry])

    with pytest.raises(IntegrateRecoveryIncomplete):
        await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.stop_reason == PATCH_RECOVERY_INCOMPLETE_STOP_REASON


@pytest.mark.asyncio
async def test_resume_halts_instead_of_building_a_tree_where_the_framework_root_is_gone(
    coord: Coordinator, tmp_path: Path
) -> None:
    tree = tmp_path / "vllm"
    _resume_with_stack(coord, [_source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n"})])

    with pytest.raises(IntegrateRecoveryIncomplete):
        await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.stop_reason == PATCH_RECOVERY_INCOMPLETE_STOP_REASON
    assert not tree.exists()


def _git(tree: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(tree), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def _git_framework_tree(tmp_path: Path) -> Path:
    """A real git checkout holding stock ``envs.py`` and ``v1/mla.py``, all committed."""
    tree = tmp_path / "vllm"
    (tree / "v1").mkdir(parents=True)
    (tree / "envs.py").write_text("stock envs\n", encoding="utf-8")
    (tree / "v1" / "mla.py").write_text("stock mla\n", encoding="utf-8")
    _git(tree, "init", "-q")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "stock")
    return tree


@pytest.mark.asyncio
async def test_resume_commits_the_reinstalled_source_layer_on_a_git_tree(coord: Coordinator, tmp_path: Path) -> None:
    tree = _git_framework_tree(tmp_path)
    stock_head = _git(tree, "rev-parse", "HEAD").strip()
    entry = _source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n", "v1/mla.py": None})
    _resume_with_stack(coord, [entry])

    await coord.writeback._resume_consistency_pass()

    assert _git(tree, "status", "--porcelain") == ""
    assert _git(tree, "rev-parse", "HEAD~1").strip() == stock_head
    assert _git(tree, "show", "HEAD:envs.py") == "patched envs\n"
    assert "v1/mla.py" not in _git(tree, "ls-tree", "-r", "--name-only", "HEAD")


@pytest.mark.asyncio
async def test_a_candidate_after_resume_still_sees_the_kept_source_layer(coord: Coordinator, tmp_path: Path) -> None:
    tree = _git_framework_tree(tmp_path)
    _resume_with_stack(coord, [_source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n"})])

    await coord.writeback._resume_consistency_pass()
    window = open_window(coord.session_dir, "integrate_patch", "after-resume")
    aside = window.set_aside_uncommitted(checkout_of(tree))
    candidate = "--- a/v1/mla.py\n+++ b/v1/mla.py\n@@ -1 +1 @@\n-stock mla\n+candidate mla\n"
    assert isinstance(window.land(tree, candidate, "candidate"), Written)
    assert (tree / "envs.py").read_text(encoding="utf-8") == "patched envs\n"
    window.undo()

    assert aside.files == ()
    assert _git(tree, "status", "--porcelain") == ""
    assert (tree / "envs.py").read_text(encoding="utf-8") == "patched envs\n"
    assert (tree / "v1" / "mla.py").read_text(encoding="utf-8") == "stock mla\n"


@pytest.mark.asyncio
async def test_resume_commits_a_source_layer_the_tree_holds_uncommitted(coord: Coordinator, tmp_path: Path) -> None:
    tree = _git_framework_tree(tmp_path)
    (tree / "envs.py").write_text("patched envs\n", encoding="utf-8")
    _resume_with_stack(coord, [_source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n"})])

    await coord.writeback._resume_consistency_pass()

    assert _git(tree, "status", "--porcelain") == ""
    assert _git(tree, "show", "HEAD:envs.py") == "patched envs\n"


@pytest.mark.asyncio
async def test_resume_adds_no_commit_when_the_git_tree_already_carries_the_source_layer(
    coord: Coordinator, tmp_path: Path
) -> None:
    tree = _git_framework_tree(tmp_path)
    _resume_with_stack(coord, [_source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "stock envs\n"})])
    head = _git(tree, "rev-parse", "HEAD")

    await coord.writeback._resume_consistency_pass()

    assert _git(tree, "rev-parse", "HEAD") == head


@pytest.mark.asyncio
async def test_resume_does_not_halt_on_a_kept_delete_the_git_tree_already_committed(
    coord: Coordinator, tmp_path: Path
) -> None:
    tree = _git_framework_tree(tmp_path)
    _git(tree, "rm", "-q", "v1/mla.py")
    _git(tree, "commit", "-q", "-m", "kept delete")
    head = _git(tree, "rev-parse", "HEAD")
    entry = _source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "stock envs\n", "v1/mla.py": None})
    _resume_with_stack(coord, [entry])

    await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.stop_reason != PATCH_RECOVERY_INCOMPLETE_STOP_REASON
    assert _git(tree, "rev-parse", "HEAD") == head


def _captured_keep(tmp_path: Path, tree: Path, name: str, rels: list[str], deleted: tuple[str, ...] = ()) -> dict:
    """Commit the tree's current edits as a KEEP and snapshot them the way integrate_patch does."""
    from hyperloom.orchestrator.source_snapshot import SourceLayer, snapshot_source_layer

    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", f"hyperloom KEEP {name}")
    snap = snapshot_source_layer(
        SourceLayer(
            framework_root=tree,
            base_sha=_git(tree, "rev-parse", "HEAD").strip(),
            rel_paths=rels,
            declared_ops=dict.fromkeys(deleted, "delete"),
        ),
        dest_dir=tmp_path / "optimization_stack" / "src" / name,
    )
    assert snap is not None
    return {
        "action": "integrate_patch",
        "scope": "source_patch",
        "variant_name": name,
        "framework_root": str(tree),
        "source_snapshot": snap["snapshot_dir"],
        "source_snapshot_complete": snap["complete"],
    }


@pytest.mark.asyncio
async def test_resume_keeps_committed_work_newer_than_the_kept_snapshot(coord: Coordinator, tmp_path: Path) -> None:
    tree = _git_framework_tree(tmp_path)
    (tree / "envs.py").write_text("stock envs\nA_KV_WINDOW = 1\n", encoding="utf-8")
    entry = _captured_keep(tmp_path, tree, "kv_window", ["envs.py"])
    (tree / "envs.py").write_text("stock envs\nA_KV_WINDOW = 1\nB_FUSED_MOE_REWRITE = 0\n", encoding="utf-8")
    _git(tree, "commit", "-q", "-am", "hyperloom KEEP_INERT fused_moe")
    head = _git(tree, "rev-parse", "HEAD")
    _resume_with_stack(coord, [entry])

    report = await coord.writeback._resume_consistency_pass()

    assert (tree / "envs.py").read_text(encoding="utf-8") == "stock envs\nA_KV_WINDOW = 1\nB_FUSED_MOE_REWRITE = 0\n"
    assert _git(tree, "rev-parse", "HEAD") == head
    assert not any(isinstance(fix, dict) and fix.get("kind") == "reinstalled_source_layer" for fix in report["fixes"])
    assert {"kind": "source_layer_superseded", "files": [str(tree / "envs.py")]} in report["warnings"]


@pytest.mark.asyncio
async def test_resume_keeps_a_file_committed_work_restored_after_a_kept_delete(
    coord: Coordinator, tmp_path: Path
) -> None:
    tree = _git_framework_tree(tmp_path)
    (tree / "v1" / "mla.py").unlink()
    entry = _captured_keep(tmp_path, tree, "drop_mla", ["v1/mla.py"], deleted=("v1/mla.py",))
    (tree / "v1" / "mla.py").write_text("rewritten mla\n", encoding="utf-8")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "hyperloom KEEP_INERT mla_rewrite")
    _resume_with_stack(coord, [entry])

    await coord.writeback._resume_consistency_pass()

    assert (tree / "v1" / "mla.py").read_text(encoding="utf-8") == "rewritten mla\n"
    assert _git(tree, "status", "--porcelain") == ""


@pytest.mark.asyncio
async def test_resume_halts_when_the_reinstalled_source_layer_cannot_be_committed(
    coord: Coordinator, tmp_path: Path
) -> None:
    tree = _git_framework_tree(tmp_path)
    (tree / ".git" / "index.lock").write_text("", encoding="utf-8")
    _resume_with_stack(coord, [_source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n"})])

    with pytest.raises(IntegrateRecoveryIncomplete, match="cannot be committed"):
        await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.stop_reason == PATCH_RECOVERY_INCOMPLETE_STOP_REASON


@pytest.mark.asyncio
async def test_resume_reinstalls_on_a_root_that_is_not_a_git_tree_and_commits_nothing(
    coord: Coordinator, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hyperloom.orchestrator.loop.resume_source_layers as resume_layers

    tree = tmp_path / "vllm"
    tree.mkdir()
    (tree / "envs.py").write_text("stock envs\n", encoding="utf-8")
    monkeypatch.setattr(
        resume_layers, "commit_paths", lambda *args, **kwargs: pytest.fail("a plain root has nothing to commit")
    )
    _resume_with_stack(coord, [_source_layer_entry(tmp_path, "kv_window", tree, {"envs.py": "patched envs\n"})])

    await coord.writeback._resume_consistency_pass()

    assert (tree / "envs.py").read_text(encoding="utf-8") == "patched envs\n"
    assert not (tree / ".git").exists()


@pytest.mark.asyncio
async def test_resume_warns_about_a_kept_patch_with_no_snapshot_to_install(coord: Coordinator, tmp_path: Path) -> None:
    tree = tmp_path / "vllm"
    tree.mkdir()
    legacy = {
        "action": "integrate_patch",
        "scope": "source_patch",
        "variant_name": "legacy",
        "framework_root": str(tree),
    }
    _resume_with_stack(coord, [legacy])

    report = await coord.writeback._resume_consistency_pass()

    assert {"kind": "source_layer_not_reproducible", "variant": "legacy"} in report["warnings"]
    assert coord.shared_state.stop_reason != PATCH_RECOVERY_INCOMPLETE_STOP_REASON


class _Killed(BaseException):
    """The coordinator process dying under an integrate attempt: nothing after the raise runs."""


async def _integrate_killed_at_the_bench(executor, ctx, monkeypatch):
    """Run ``executor`` up to its bench and stop it dead there; the attempt as the kill found it."""
    attempts = []

    async def killed(attempt, _params):
        attempts.append(attempt)
        raise _Killed

    monkeypatch.setattr(executor, "_stage_gate", killed)
    # A killed process runs no handler, so the attempt's own restore does not run either.
    monkeypatch.setattr(executor, "_finish_attempt", lambda _attempt, result: result)
    with pytest.raises(_Killed):
        await executor(ctx)
    (attempt,) = attempts
    return attempt


@pytest.fixture
def pending_candidate(coord: Coordinator, tmp_path: Path, monkeypatch):
    """Apply real local files, kill the attempt at its bench, then discard the live state before resume."""
    from hyperloom.inference_optimizer.session.session_paths import runs_dir
    from hyperloom.orchestrator.actions.executors import integrate_patch as ip
    from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
    from hyperloom.orchestrator.state.shared_state import SharedState
    from hyperloom.orchestrator.tests._helpers import init_git_repo

    root = tmp_path / "candidate-framework"
    init_git_repo(root, seed_file="cfg.json", seed_text="A\n")
    for module in (patch_sources, patch_artifacts):
        monkeypatch.setattr(module, "resolve_kernel_search_roots", lambda: (str(root),))
    monkeypatch.setattr(patch_sources, "resolve_session_framework_root", lambda: str(root))
    workspace = runs_dir(coord.session_dir, "specialist", "spec-restore")
    workspace.mkdir(parents=True)
    output = tmp_path / "candidate-output"

    async def apply(*, patches=False, two_artifacts=False):
        params = {
            "specialist_task_id": "spec-restore",
            "framework_source_root": str(root),
            "output_dir": str(output),
        }
        if patches:
            params["patches"] = []
            for index, (before, after) in enumerate((("A", "B"), ("B", "C")), 1):
                patch = workspace / f"p{index}.diff"
                patch.write_text(
                    "diff --git a/cfg.json b/cfg.json\n--- a/cfg.json\n+++ b/cfg.json\n"
                    f"@@ -1 +1 @@\n-{before}\n+{after}\n",
                    encoding="utf-8",
                )
                params["patches"].append(str(patch))
        else:
            source = workspace / "replacement.json"
            source.write_text("B\n", encoding="utf-8")
            params["artifacts"] = [{"source": str(source), "target": str(root / "cfg.json")}]
            if two_artifacts:
                params["artifacts"].append({"source": str(source), "target": str(root / "created.json")})
        task, _ = await coord.tasks.create_or_return_existing(
            TaskSpec(kind="integrate_patch", params=params, idempotency_key="pending-restore")
        )
        attempt = await _integrate_killed_at_the_bench(
            ip.IntegratePatchExecutor(session_dir=coord.session_dir),
            RunnerContext(task=task, lease=None, extra={"shared_state": coord.shared_state}),
            monkeypatch,
        )
        assert (root / "cfg.json").read_text(encoding="utf-8") == ("C\n" if patches else "B\n")
        coord.shared_state = SharedState.load_or_init(coord.session_dir)
        assert coord.shared_state.pending_integrate["task_id"] == task.task_id
        return SimpleNamespace(
            root=root,
            output=output,
            task=task,
            patches_applied=[str(patch) for patch in attempt.applied],
            artifacts_applied=attempt.applied_artifacts,
        )

    return apply


@pytest.mark.asyncio
async def test_pending_restore_unwinds_dependent_patches_to_original(coord: Coordinator, pending_candidate):
    candidate = await pending_candidate(patches=True)
    report = {"fixes": [], "warnings": []}

    await coord.writeback._resume_recover_pending_integrate(report)

    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
    assert coord.shared_state.pending_integrate == {}
    assert report["warnings"] == []


@pytest.mark.asyncio
async def test_pending_restore_artifact_only_survives_lost_memory_and_repeats(coord: Coordinator, pending_candidate):
    candidate = await pending_candidate(two_artifacts=True)
    report = {"fixes": [], "warnings": []}
    candidate.artifacts_applied.clear()

    await coord.writeback._resume_recover_pending_integrate(report)

    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
    assert not (candidate.root / "created.json").exists()
    assert coord.shared_state.pending_integrate == {}
    repeated = {"fixes": [], "warnings": []}
    await coord.writeback._resume_recover_pending_integrate(repeated)
    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
    assert not (candidate.root / "created.json").exists()
    assert repeated == {"fixes": [], "warnings": []}


@pytest.mark.asyncio
async def test_pending_restore_failure_keeps_sentinel_backup_and_runtime(coord: Coordinator, pending_candidate):
    candidate = await pending_candidate(two_artifacts=True)
    backup = Path(candidate.artifacts_applied[0]["backup"])
    backup_content = backup.read_bytes()
    evidence = backup.parent / "retained-evidence.bak"
    evidence.write_bytes(backup_content)
    runtime = candidate.output / "attempt-runtime" / "venv"
    runtime.mkdir(parents=True)
    runtime_marker = runtime / "installed-package"
    runtime_marker.write_bytes(b"runtime evidence")
    coord.shared_state.pending_integrate["attempt_venv_root"] = str(runtime)
    sentinel_task = coord.shared_state.pending_integrate["task_id"]
    backup.unlink()
    report = {"fixes": [], "warnings": []}

    await coord.writeback._resume_recover_pending_integrate(report)

    assert coord.shared_state.pending_integrate.get("task_id") == sentinel_task
    assert evidence.read_bytes() == backup_content
    assert runtime_marker.read_bytes() == b"runtime evidence"
    assert report["warnings"], report
    backup.write_bytes(backup_content)
    retry_report = {"fixes": [], "warnings": []}
    await coord.writeback._resume_recover_pending_integrate(retry_report)
    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
    assert not (candidate.root / "created.json").exists()
    assert coord.shared_state.pending_integrate == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("evidence", ["task", "stack", "neither", "failed_with_keep_result"])
async def test_pending_restore_never_treats_a_keep_whose_records_are_missing_as_rejection(
    coord, pending_candidate, evidence
):
    """No KEEP event was published, and the task row says nothing of the verdict or is absent."""
    candidate = await pending_candidate(patches=True)
    await coord.tasks.transition(candidate.task.task_id, "running")
    if evidence == "failed_with_keep_result":
        await coord.tasks.transition(candidate.task.task_id, "failed")
        await coord.tasks.append_completion_evidence(
            candidate.task.task_id, {"outcome": {"result": {"status": "kept"}}}
        )
    else:
        await coord.tasks.transition(candidate.task.task_id, "succeeded", evidence={"result_keys": ["status"]})
    if evidence not in ("task", "failed_with_keep_result"):
        async with coord.db.transaction() as cur:
            cur.execute("DELETE FROM tasks WHERE task_id = ?", (candidate.task.task_id,))
    if evidence == "stack":
        coord.shared_state.optimization_stack = [{"task_id": candidate.task.task_id}]
    report = {"fixes": [], "warnings": []}
    await coord.writeback._resume_recover_pending_integrate(report)
    assert (candidate.root / "cfg.json").read_text() == "C\n"
    if evidence == "stack":
        assert coord.shared_state.pending_integrate == {}
    else:
        assert coord.shared_state.pending_integrate["task_id"] == candidate.task.task_id
        assert report["warnings"]


@pytest.mark.asyncio
async def test_reused_output_directory_never_reuses_prior_attempt_preimages(coord, tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.session.session_paths import runs_dir
    from hyperloom.orchestrator.actions.executors import integrate_patch as ip
    from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext

    root = tmp_path / "plain-framework"
    root.mkdir()
    output = tmp_path / "reused-output"
    target = root / "cfg.json"
    for module in (patch_sources, patch_artifacts):
        monkeypatch.setattr(module, "resolve_kernel_search_roots", lambda: (str(root),))
    monkeypatch.setattr(patch_sources, "resolve_session_framework_root", lambda: str(root))
    executor = ip.IntegratePatchExecutor(session_dir=coord.session_dir)

    async def kept(_attempt, _params):
        return {"status": "kept"}

    for index, content in enumerate(("KEPT", "CANDIDATE")):
        sid = f"reuse-{index}"
        workspace = runs_dir(coord.session_dir, "specialist", sid)
        workspace.mkdir(parents=True)
        source = workspace / "cfg.json"
        source.write_text(content)
        task, _ = await coord.tasks.create_or_return_existing(
            TaskSpec(
                kind="integrate_patch",
                idempotency_key=sid,
                params={
                    "specialist_task_id": sid,
                    "framework_source_root": str(root),
                    "output_dir": str(output),
                    "artifacts": [{"source": str(source), "target": str(target)}],
                },
            ),
        )
        ctx = RunnerContext(task=task, lease=None, extra={"shared_state": coord.shared_state})
        if index == 0:
            monkeypatch.setattr(executor, "_stage_gate", kept)
            result = await executor(ctx)
            assert result["status"] == "kept", result
            coord.shared_state.pending_integrate = {}
        else:
            await _integrate_killed_at_the_bench(executor, ctx, monkeypatch)
    assert target.read_text() == "CANDIDATE"
    report = {"fixes": [], "warnings": []}
    await coord.writeback._resume_recover_pending_integrate(report)
    assert report["warnings"] == []
    assert target.read_text() == "KEPT"


@pytest.mark.asyncio
async def test_failed_pending_restore_blocks_resume_before_followup_actions(coord, pending_candidate, monkeypatch):
    candidate = await pending_candidate(two_artifacts=True)
    Path(candidate.artifacts_applied[0]["backup"]).unlink()
    coord.writeback._resumed_from["is_resume"] = True

    async def forbidden(*_args, **_kwargs):
        pytest.fail("resume continued after an incomplete restore")

    monkeypatch.setattr(coord.writeback, "_resume_recover_pending_targeted_build", forbidden)
    with pytest.raises(RuntimeError, match="refusing resume before measurement"):
        await coord.writeback._resume_consistency_pass()
    assert coord.shared_state.pending_integrate["task_id"] == candidate.task.task_id


def _pending_window(coord: Coordinator) -> ChangeWindow:
    """The change window the session's pending integration names, as a process that did not open it holds it."""
    return reopen_window(coord.session_dir, coord.shared_state.pending_integrate["recovery"]["window"])


def _pending_naming_a_window(coord: Coordinator, phase: str) -> dict:
    """The ``recovery`` of a pending integration whose change window stands at ``phase``."""
    window = open_window(coord.session_dir, "integrate_patch", "marker")
    if phase == "accepted":
        window.accept()
    elif phase == "restored":
        assert isinstance(window.undo(), Undone)
    elif phase == "committing":
        record = window.directory / "record.json"
        record.write_text(record.read_text(encoding="utf-8").replace('"open"', '"committing"'), encoding="utf-8")
    assert window_record(coord.session_dir, window.id).phase.value == phase
    return {"window": window.id}


@pytest.fixture
def crashed_integrate_window(coord: Coordinator, pending_candidate):
    """Crash a real integration at a chosen point between verdict and publish.

    Drives a genuinely applied candidate to the durable phase the executor
    would have written, then lays down exactly the task-row evidence the runner
    writes before the bus sees anything. ``outcome_status=None`` is the crash
    that happened first: the phase is on disk, the runner never finished.
    """
    from hyperloom.orchestrator.state.shared_state import SharedState

    async def crash(*, keep: bool, outcome_status: str | None = None, cleanup_confirmed: bool = True):
        candidate = await pending_candidate(patches=True)
        window = _pending_window(coord)
        if keep:
            window.accept()
        else:
            assert isinstance(window.undo(), Undone)
        assert window.record.phase is (Phase.ACCEPTED if keep else Phase.RESTORED)
        await coord.tasks.transition(candidate.task.task_id, "running")
        if outcome_status is not None:
            await coord.tasks.transition(
                candidate.task.task_id,
                "succeeded",
                evidence={
                    "outcome": {
                        "task_id": candidate.task.task_id,
                        "state": "succeeded",
                        "result": {
                            "kind": "integrate_patch",
                            "status": outcome_status,
                            "specialist_task_id": "spec-restore",
                            "output_throughput": 130.0,
                        },
                        "error": None,
                        "error_class": "",
                    },
                    "cleanup_confirmed": cleanup_confirmed,
                },
            )
        coord.shared_state = SharedState.load_or_init(coord.session_dir)
        coord.writeback._resumed_from["is_resume"] = True
        return candidate

    return crash


@pytest.mark.asyncio
async def test_resume_refuses_an_accepted_integrate_whose_outcome_was_lost(coord, crashed_integrate_window):
    """An accepted phase with no trustworthy verdict keeps its obligation."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    candidate = await crashed_integrate_window(keep=True)

    with pytest.raises(RuntimeError, match="refusing resume before measurement"):
        await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate["task_id"] == candidate.task.task_id
    assert coord.shared_state.optimization_stack == []
    assert coord.shared_state.current_best == {}
    # The candidate was retained on purpose, so recovery must not revert it.
    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "C\n"
    reloaded = SharedState.load_or_init(coord.session_dir)
    assert reloaded.stop_reason == PATCH_RECOVERY_INCOMPLETE_STOP_REASON
    assert reloaded.pending_integrate["task_id"] == candidate.task.task_id


@pytest.mark.asyncio
async def test_resume_replays_an_accepted_integrate_from_its_task_row(coord, crashed_integrate_window):
    """A KEEP that never reached the bus is still durable on the task row."""
    from copy import deepcopy

    candidate = await crashed_integrate_window(keep=True, outcome_status="kept")
    coord.shared_state.baseline_tput = 100.0
    marker = deepcopy(coord.shared_state.pending_integrate)

    report = await coord.writeback._resume_consistency_pass()

    assert any(
        isinstance(f, dict) and f.get("kind") == "replayed_pending_integrate" and f["appended"] is True
        for f in report["fixes"]
    )
    assert coord.shared_state.pending_integrate == {}
    assert [row["variant_name"] for row in coord.shared_state.optimization_stack] == ["spec-restore"]
    assert coord.shared_state.current_best["tput"] == 130.0
    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "C\n"
    assert not coord.shared_state.stop_reason

    coord.shared_state.pending_integrate = marker
    repeated = {"fixes": [], "warnings": []}
    await coord.writeback._resume_recover_pending_integrate(repeated)

    assert [row["variant_name"] for row in coord.shared_state.optimization_stack] == ["spec-restore"]
    assert coord.shared_state.pending_integrate == {}
    assert repeated["warnings"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["reverted", "failed"])
async def test_resume_settles_a_complete_non_keep_integrate(coord, crashed_integrate_window, status):
    """A restored tree plus a confirmed non-KEEP verdict is a finished window."""
    candidate = await crashed_integrate_window(keep=False, outcome_status=status)

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate == {}
    assert coord.shared_state.optimization_stack == []
    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
    assert not coord.shared_state.stop_reason
    assert any(
        isinstance(f, dict) and f.get("kind") == "settled_pending_integrate" and f["status"] == status
        for f in report["fixes"]
    )


@pytest.mark.asyncio
async def test_resume_refuses_an_integrate_outcome_whose_cleanup_is_unconfirmed(coord, crashed_integrate_window):
    """An unconfirmed cleanup makes the recorded verdict diagnostic only."""
    candidate = await crashed_integrate_window(keep=False, outcome_status="reverted", cleanup_confirmed=False)

    with pytest.raises(RuntimeError, match="refusing resume before measurement"):
        await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate["task_id"] == candidate.task.task_id
    assert coord.shared_state.optimization_stack == []


@pytest.mark.asyncio
async def test_resume_clears_a_restored_marker_whose_runner_never_finished(coord, crashed_integrate_window):
    """The phase alone discharges the window when the runner never got to write."""
    candidate = await crashed_integrate_window(keep=False)

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate == {}
    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
    assert not coord.shared_state.stop_reason
    assert any(isinstance(f, dict) and f.get("kind") == "cleared_stale_pending_integrate" for f in report["fixes"])


class _CoordinatorDied(BaseException):
    """Stands for the process ending inside the dispatcher's booking."""


def _resumed_state(coord, candidate, report) -> dict:
    """What a resume pass leaves: the tree, the sentinel, the stack, the current best and what the pass reported."""
    return {
        "tree": (candidate.root / "cfg.json").read_text(encoding="utf-8"),
        "pending_integrate": coord.shared_state.pending_integrate,
        "stack": [(row["action"], row["variant_name"], row["tput"]) for row in coord.shared_state.optimization_stack],
        "current_best_tput": (coord.shared_state.current_best or {}).get("tput"),
        "stop_reason": coord.shared_state.stop_reason,
        "fixes": sorted(
            (fix["kind"], fix.get("appended")) for fix in report["fixes"] if "pending_integrate" in fix["kind"]
        ),
        "warnings": sorted(warning["kind"] for warning in report["warnings"]),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("booked", [False, True], ids=["before_the_result_was_booked", "after_it_was_booked"])
async def test_resume_adopts_a_keep_whose_promotion_the_crash_cut_off(
    coord, crashed_integrate_window, monkeypatch, booked
):
    """The KEEP is on the task row before the dispatcher books it, so resume adopts it from there either way."""
    from hyperloom.orchestrator.loop.sub_agent_runner import SubAgentResult

    candidate = await crashed_integrate_window(keep=True, outcome_status="kept")
    coord.shared_state.baseline_tput = 100.0
    if booked:
        row = await coord.tasks.get(candidate.task.task_id)
        kept = row.history[-1]["evidence"]["outcome"]

        async def _dies(*_args, **_kwargs):
            raise _CoordinatorDied

        monkeypatch.setattr(coord.dispatcher, "_promote_settled_result", _dies)
        with pytest.raises(_CoordinatorDied):
            await coord.dispatcher.reap_dispatched_task(
                row, SubAgentResult(task_id=row.task_id, state="succeeded", result=kept["result"])
            )
        assert [m.payload["task_id"] for m in await coord.bus.tail(topic="delegated_result")] == [row.task_id]

    report = await coord.writeback._resume_consistency_pass()

    assert _resumed_state(coord, candidate, report) == {
        "tree": "C\n",
        "pending_integrate": {},
        "stack": [("integrate_patch", "spec-restore", 130.0)],
        "current_best_tput": 130.0,
        "stop_reason": "",
        "fixes": [("replayed_pending_integrate", True)],
        "warnings": ["resume_unvalidated_keeps", "source_layer_not_reproducible"],
    }


@pytest.mark.asyncio
async def test_resume_rolls_back_an_integrate_that_died_between_apply_and_bench(coord, pending_candidate):
    """The candidate is on the tree, the row reads running and nothing was measured: resume takes the candidate out."""
    candidate = await pending_candidate(patches=True)
    await coord.tasks.transition(candidate.task.task_id, "running")
    coord.writeback._resumed_from["is_resume"] = True

    report = await coord.writeback._resume_consistency_pass()

    assert _resumed_state(coord, candidate, report) == {
        "tree": "A\n",
        "pending_integrate": {},
        "stack": [],
        "current_best_tput": None,
        "stop_reason": "",
        "fixes": [("rolled_back_pending_integrate", None)],
        "warnings": [],
    }


@pytest.fixture
def lost_execution_integrate(coord: Coordinator, pending_candidate, tmp_path: Path):
    """An integrate whose execution environment died with the candidate applied and the operator's work set aside.

    The executor runs for real up to its bench and is then stopped dead: no restore, no result. The operator then
    confirms the task stopped, recorded the way ``hyperloom recover`` records it. ``new_tree`` stands in for the
    new execution environment cloning the source again, at the version it names.
    """
    import shutil

    from hyperloom.orchestrator.state.shared_state import SharedState
    from hyperloom.orchestrator.tests._helpers import init_git_repo

    root = tmp_path / "candidate-framework"

    async def lose(*, owner_scope: str, new_tree: str | None):
        (root / "operator-notes.txt").write_text("uncommitted operator work\n", encoding="utf-8")
        candidate = await pending_candidate(patches=True)
        assert _pending_window(coord).record.phase is Phase.OPEN
        assert not (root / "operator-notes.txt").exists()
        await coord.tasks.transition(candidate.task.task_id, "running")
        # The evidence ``hyperloom recover`` records when an operator confirms the task (or its whole
        # owner scope) stopped; older releases write the same shape without ``confirmed_scope_gone``.
        evidence = {
            "reason": "operator_confirmed_stopped",
            "cleanup_confirmed": True,
            "operator": "operator",
            "confirmation_reason": "the node was lost",
            "released_leases": [],
            "released_gpu_leases": [],
            **({"confirmed_scope_gone": owner_scope} if owner_scope else {}),
            "outcome": {
                "task_id": candidate.task.task_id,
                "state": "cancelled",
                "result": {},
                "error": "Operator confirmed the entire task process tree and remote workers stopped.",
                "error_class": "operator_confirmed_stopped",
            },
        }
        await coord.tasks.transition(candidate.task.task_id, "cancelled", evidence=evidence)
        if new_tree is not None:
            shutil.rmtree(root)
            init_git_repo(root, seed_file="cfg.json", seed_text=new_tree)
        coord.shared_state = SharedState.load_or_init(coord.session_dir)
        coord.writeback._resumed_from["is_resume"] = True
        return SimpleNamespace(root=root, task=candidate.task, window=_pending_window(coord))

    return lose


def _git_status(root: Path) -> str:
    import subprocess

    return subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"], check=True, capture_output=True, text=True
    ).stdout


def _rolled_back(report: dict) -> dict:
    return next(f for f in report["fixes"] if isinstance(f, dict) and f.get("kind") == "rolled_back_pending_integrate")


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_scope", ["lost-container", ""])
async def test_resume_leaves_alone_a_tree_that_replaced_the_one_the_integrate_wrote(
    coord, lost_execution_integrate, owner_scope
):
    """The source was cloned again at another version: nothing of the candidate is in it, so nothing is taken out
    of it, and the operator's uncommitted work, set aside in the tree that is gone, is not written into this one.
    It stays under the session and the resume says where."""
    lost = await lost_execution_integrate(owner_scope=owner_scope, new_tree="another version\n")

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate == {}
    assert not coord.shared_state.stop_reason
    assert coord.shared_state.optimization_stack == []
    fix = _rolled_back(report)
    assert fix["task_id"] == lost.task.task_id
    assert fix["tree_replaced"] == [str(lost.root)]
    assert fix["unrestored_operator_files"] == {
        "window": str(lost.window.directory),
        "files": [str(lost.root / "operator-notes.txt")],
    }
    assert (fix["reversed"], fix["restored"]) == ([], [])
    kept = min(lost.window.directory.glob("pre/*"))
    assert kept.read_text(encoding="utf-8") == "uncommitted operator work\n"
    assert (lost.root / "cfg.json").read_text(encoding="utf-8") == "another version\n"
    assert _git_status(lost.root) == ""


@pytest.mark.asyncio
async def test_resume_gives_the_operators_work_back_to_a_tree_that_holds_what_the_integrate_found(
    coord, lost_execution_integrate
):
    """A tree whose every candidate file holds what the attempt found is not told apart from the tree itself with
    the candidate already out, so it is not reported replaced and the work set aside goes back into it."""
    lost = await lost_execution_integrate(owner_scope="lost-container", new_tree="A\n")

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate == {}
    assert not coord.shared_state.stop_reason
    fix = _rolled_back(report)
    assert "tree_replaced" not in fix and "unrestored_operator_files" not in fix
    assert (fix["reversed"], fix["restored"]) == ([], [str(lost.root / "operator-notes.txt")])
    assert (lost.root / "operator-notes.txt").read_text(encoding="utf-8") == "uncommitted operator work\n"
    assert _git_status(lost.root) == "?? operator-notes.txt\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_scope", ["lost-container", ""])
async def test_resume_rolls_back_the_tree_the_integrate_wrote_when_it_is_still_there(
    coord, lost_execution_integrate, owner_scope
):
    """Whatever the operator confirmed gone, a tree that still holds the candidate is the tree to take it out of."""
    lost = await lost_execution_integrate(owner_scope=owner_scope, new_tree=None)

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate == {}
    assert not coord.shared_state.stop_reason
    fix = _rolled_back(report)
    assert "tree_replaced" not in fix
    assert [Path(patch).name for patch in fix["reversed"]] == ["p2.diff", "p1.diff"]
    assert (lost.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
    assert (lost.root / "operator-notes.txt").read_text(encoding="utf-8") == "uncommitted operator work\n"
    assert _git_status(lost.root) == "?? operator-notes.txt\n"


@pytest.mark.asyncio
async def test_resume_leaves_a_candidate_edited_over_by_hand_as_it_is(coord, lost_execution_integrate):
    """A candidate file that holds neither what the attempt found nor what it wrote, in a tree the candidate's
    patches no longer reverse in, is not this attempt's to restore: the edit stays, and the resume reports the tree
    and the operator's work it kept aside."""
    lost = await lost_execution_integrate(owner_scope="", new_tree=None)
    (lost.root / "cfg.json").write_text("C-edited\n", encoding="utf-8")

    report = await coord.writeback._resume_consistency_pass()

    fix = _rolled_back(report)
    assert fix["tree_replaced"] == [str(lost.root)]
    assert fix["unrestored_operator_files"]["files"] == [str(lost.root / "operator-notes.txt")]
    assert coord.shared_state.pending_integrate == {}
    assert (lost.root / "cfg.json").read_text(encoding="utf-8") == "C-edited\n"
    assert not (lost.root / "operator-notes.txt").exists()


@pytest.fixture
def ordinary_integrate_completion(coord: Coordinator, tmp_path: Path):
    """Seed the durable marker and backup a completed executor hands to writeback."""
    from copy import deepcopy

    backup = tmp_path / "ordinary-integrate" / "before.bak"
    backup.parent.mkdir()
    backup.write_bytes(b"accepted source before candidate")
    coord.shared_state.baseline_tput = 100.0
    coord.shared_state.current_best = {"action": "baseline", "tput": 100.0, "extra_envs": {}, "extra_server_args": ""}
    anchor = deepcopy(coord.shared_state.current_best)

    async def prepare(*, phase="open", status="kept", error_class="", recovery_errors=None, marker_task_id=None):
        task, _ = await coord.tasks.create_or_return_existing(
            TaskSpec(kind="integrate_patch", params={}, idempotency_key="ordinary-integrate")
        )
        pending = {
            "task_id": task.task_id if marker_task_id is None else marker_task_id,
            "workspace": str(backup.parent),
            "recovery": _pending_naming_a_window(coord, phase),
        }
        coord.shared_state.pending_integrate = pending
        coord.shared_state.save(coord.session_dir)
        result = {
            "status": status,
            "specialist_task_id": "ordinary-specialist",
            "output_throughput": 125.0,
        }
        if error_class:
            result["error_class"] = error_class
        if recovery_errors:
            result["recovery_errors"] = recovery_errors
        return SimpleNamespace(task=task, result=result, pending=deepcopy(pending), backup=backup, anchor=anchor)

    return prepare


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase,status,error_class",
    [
        ("open", "kept", ""),
        ("committing", "kept", ""),
        ("committing", "failed", "integrate_restore_incomplete"),
        ("open", "reverted", ""),
        ("accepted", "reverted", ""),
        ("restored", "kept", ""),
        ("accepted", "kept", "integrate_restore_incomplete"),
    ],
)
async def test_ordinary_integrate_completion_blocks_unconfirmed_before_promotion(
    coord, ordinary_integrate_completion, phase, status, error_class
):
    candidate = await ordinary_integrate_completion(phase=phase, status=status, error_class=error_class)
    original_stack = list(coord.shared_state.optimization_stack)
    original_levers = list(coord.shared_state.authored_framework_levers)
    with pytest.raises(RuntimeError, match="integrate.*recovery") as caught:
        await coord.writeback.promote_to_shared_state("integrate_patch", candidate.result, task=candidate.task)

    assert isinstance(caught.value, IntegrateRecoveryIncomplete)
    assert coord.shared_state.pending_integrate == candidate.pending
    assert coord.shared_state.current_best == candidate.anchor
    assert coord.shared_state.optimization_stack == original_stack
    assert coord.shared_state.authored_framework_levers == original_levers
    assert coord.shared_state.stop_reason == PATCH_RECOVERY_INCOMPLETE_STOP_REASON
    persisted = json.loads((coord.session_dir / "state.json").read_text(encoding="utf-8"))
    assert persisted["pending_integrate"] == candidate.pending
    assert persisted["stop_reason"] == PATCH_RECOVERY_INCOMPLETE_STOP_REASON
    assert candidate.backup.read_bytes() == b"accepted source before candidate"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["accepted", "restored"])
async def test_ordinary_integrate_completion_rejects_recovery_errors_even_with_terminal_phase(
    coord, ordinary_integrate_completion, phase
):
    candidate = await ordinary_integrate_completion(
        phase=phase, status="kept" if phase == "accepted" else "reverted", recovery_errors=["give-back failed"]
    )
    with pytest.raises(RuntimeError, match="integrate.*recovery"):
        await coord.writeback.promote_to_shared_state("integrate_patch", candidate.result, task=candidate.task)
    assert coord.shared_state.pending_integrate == candidate.pending
    assert coord.shared_state.current_best == candidate.anchor
    assert candidate.backup.exists()


@pytest.mark.asyncio
async def test_ordinary_integrate_completion_restore_error_blocks_without_marker(coord, ordinary_integrate_completion):
    candidate = await ordinary_integrate_completion(error_class="integrate_restore_incomplete")
    coord.shared_state.pending_integrate = {}
    with pytest.raises(RuntimeError, match="integrate.*recovery"):
        await coord.writeback.promote_to_shared_state("integrate_patch", candidate.result, task=candidate.task)
    assert coord.shared_state.current_best == candidate.anchor
    assert coord.shared_state.stop_reason == PATCH_RECOVERY_INCOMPLETE_STOP_REASON


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase,status,promoted",
    [
        ("accepted", "kept", True),
        ("accepted", "advanced", False),
        ("accepted", "kept_inert", False),
        ("restored", "reverted", False),
        ("restored", "apply_failed", False),
        ("restored", "failed", False),
    ],
)
async def test_ordinary_integrate_completion_clears_only_confirmed_matching_marker(
    coord, ordinary_integrate_completion, phase, status, promoted
):
    candidate = await ordinary_integrate_completion(phase=phase, status=status)
    await coord.writeback.promote_to_shared_state("integrate_patch", candidate.result, task=candidate.task)

    assert coord.shared_state.pending_integrate == {}
    assert not coord.shared_state.stop_reason
    assert coord.shared_state.current_best["tput"] == (125.0 if promoted else 100.0)
    assert bool(coord.shared_state.optimization_stack) is promoted
    persisted = json.loads((coord.session_dir / "state.json").read_text(encoding="utf-8"))
    assert persisted["pending_integrate"] == {}
    assert candidate.backup.read_bytes() == b"accepted source before candidate"


@pytest.mark.asyncio
@pytest.mark.parametrize("marker_task_id,missing_task", [("other-task", False), ("", False), ("", True)])
async def test_ordinary_integrate_completion_does_not_clear_unidentified_or_other_marker(
    coord, ordinary_integrate_completion, marker_task_id, missing_task
):
    candidate = await ordinary_integrate_completion(phase="restored", status="reverted", marker_task_id=marker_task_id)
    await coord.writeback.promote_to_shared_state(
        "integrate_patch", candidate.result, task=None if missing_task else candidate.task
    )
    assert coord.shared_state.pending_integrate == candidate.pending
    assert coord.shared_state.current_best == candidate.anchor
    assert candidate.backup.exists()


async def _accepted_integrate(coord: Coordinator, key: str, result: dict) -> Task:
    """An integrate whose executor kept its candidate and whose runner recorded ``result``, with nothing promoted yet."""
    task, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="integrate_patch", params={}, idempotency_key=key)
    )
    await record_outcome(coord, task.task_id, result)
    coord.shared_state.pending_integrate = {
        "task_id": task.task_id,
        "specialist_task_id": result["specialist_task_id"],
        "recovery": _pending_naming_a_window(coord, "accepted"),
    }
    coord.writeback._resumed_from["is_resume"] = True
    return task


@pytest.mark.asyncio
async def test_resume_replay_carries_what_the_keep_recorded_about_its_patch(coord: Coordinator) -> None:
    await _accepted_integrate(
        coord,
        "ti-owned",
        {
            "status": "kept",
            "specialist_task_id": "spec-owned",
            "output_throughput": 123.0,
            "source_phase": "FRAMEWORK_AGENT",
            "domain": "serving_specialist",
            "provenance": "specialist:serving_specialist",
            "framework_agent_authoring": True,
            "source_manifest": ("/session/optimization_stack/src/spec-owned/manifest.json"),
            "target_files": ["vllm/model.py"],
        },
    )

    report = await coord.writeback._resume_consistency_pass()

    assert any(f["kind"] == "replayed_pending_integrate" and f["appended"] is True for f in report["fixes"])
    assert coord.shared_state.optimization_stack[-1]["action"] == "integrate_patch"
    assert coord.shared_state.optimization_stack[-1]["variant_name"] == "spec-owned"
    assert coord.shared_state.optimization_stack[-1]["source_phase"] == "FRAMEWORK_AGENT"
    assert coord.shared_state.optimization_stack[-1]["provenance"] == ("specialist:serving_specialist")
    assert coord.shared_state.optimization_stack[-1]["source_manifest"] == (
        "/session/optimization_stack/src/spec-owned/manifest.json"
    )
    assert coord.shared_state.optimization_stack[-1]["target_files"] == ["vllm/model.py"]
    assert coord.shared_state.optimization_stack_has_unvalidated_keeps()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("applied", "warning"),
    [
        ("--max-num-seqs 512", None),
        (
            "--max-model-len 4096",
            (
                "replayed_keep_breaks_pin",
                "pinned_arg_changed: --max-model-len 131072 is pinned; the change sets --max-model-len 4096",
            ),
        ),
        ("8 --max-num-seqs 512", ("replayed_keep_unreadable", "a launch's args must start with a flag, got '8'")),
    ],
    ids=["clean", "breaks-pin", "unreadable"],
)
async def test_resume_replays_an_integrate_keep_only_when_it_holds_this_legs_pins(
    coord: Coordinator, applied: str, warning: tuple[str, str] | None
) -> None:
    """The KEEP was decided under the previous leg's pins; every round would start from it, so one breaking a pin of
    this leg would have each of them refused, and one whose args no pin can be read from is not kept either."""
    coord.shared_state.framework = "vllm"
    coord.shared_state.operator_pinned_args = "--max-model-len 131072"
    await _accepted_integrate(
        coord,
        "ti-pinned",
        {
            "status": "kept",
            "specialist_task_id": "spec-pinned",
            "output_throughput": 123.0,
            "extra_server_args_applied": applied,
        },
    )

    report = await coord.writeback._resume_consistency_pass()

    stacked = [row["variant_name"] for row in coord.shared_state.optimization_stack]
    refusals = [
        (w["kind"], w["variant"], w["reason"])
        for w in report["warnings"]
        if isinstance(w, dict) and w["kind"].startswith("replayed_keep_")
    ]
    assert ("spec-pinned" in stacked) is (warning is None)
    assert refusals == ([] if warning is None else [(warning[0], "spec-pinned", warning[1])])


@pytest.mark.asyncio
async def test_resume_consistency_replays_pending_integrate_keep(coord: Coordinator) -> None:
    task = await _accepted_integrate(
        coord, "ti-pending", {"status": "kept", "specialist_task_id": "spec-pending", "output_throughput": 125.0}
    )

    report = await coord.writeback._resume_consistency_pass()

    replay = next(f for f in report["fixes"] if isinstance(f, dict) and f["kind"] == "replayed_pending_integrate")
    assert replay["task_id"] == task.task_id
    assert replay["appended"] is True
    assert coord.shared_state.pending_integrate == {}
    assert coord.shared_state.optimization_stack[-1]["variant_name"] == "spec-pending"
    assert "source_phase" not in coord.shared_state.optimization_stack[-1]
    assert "domain" not in coord.shared_state.optimization_stack[-1]
    assert "framework_agent_authoring" not in coord.shared_state.optimization_stack[-1]
    assert coord.shared_state.optimization_stack[-1]["recipe_publishable"] is False
    assert coord.shared_state.optimization_stack_has_unvalidated_keeps()


@pytest.mark.asyncio
async def test_resume_consistency_rolls_back_pending_integrate(coord: Coordinator, monkeypatch) -> None:
    coord.writeback._resumed_from["is_resume"] = True
    await coord.tasks.create_or_return_existing(
        TaskSpec(kind="integrate_patch", params={}, idempotency_key="ti-roll", task_id="ti-roll")
    )
    coord.shared_state.pending_integrate = {
        "task_id": "ti-roll",
        "framework_source_root": "/tmp/framework",
        "patches": ["/tmp/p.diff"],
        "recovery": _pending_naming_a_window(coord, "open"),
    }
    monkeypatch.setattr(
        coord.writeback,
        "_resume_rollback_pending_integrate",
        lambda pending: {"reversed": list(pending["patches"]), "failed": []},
    )

    report = await coord.writeback._resume_consistency_pass()

    rolled = next(f for f in report["fixes"] if isinstance(f, dict) and f["kind"] == "rolled_back_pending_integrate")
    assert rolled["task_id"] == "ti-roll"
    assert rolled["reversed"] == ["/tmp/p.diff"]
    assert coord.shared_state.pending_integrate == {}


@pytest.mark.asyncio
async def test_resume_consistency_clears_stale_pending_integrate(coord: Coordinator) -> None:
    coord.writeback._resumed_from["is_resume"] = True
    coord.shared_state.pending_integrate = {
        "task_id": "ti-stale",
        "recovery": _pending_naming_a_window(coord, "restored"),
    }

    report = await coord.writeback._resume_consistency_pass()

    cleared = next(f for f in report["fixes"] if isinstance(f, dict) and f["kind"] == "cleared_stale_pending_integrate")
    assert cleared["task_id"] == "ti-stale"
    assert coord.shared_state.pending_integrate == {}


@pytest.mark.asyncio
async def test_resume_requeues_an_integrate_the_lost_environment_stopped(coord: Coordinator, monkeypatch) -> None:
    params = {"patch_name": "spec-patch", "source_specialist_task_id": "spec-1"}
    task, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(
            kind="integrate_patch",
            params=params,
            idempotency_key="integrate_patch:abc",
            requires_lanes=["benchmark_lane", "server_lifecycle"],
            lease_ttl_sec=900,
            dispatch_class="llm",
        )
    )
    await coord.tasks.transition(task.task_id, "running")
    await coord.tasks.transition(
        task.task_id,
        "cancelled",
        {
            "reason": "operator_confirmed_stopped",
            "confirmed_scope_gone": "lost-scope",
            "cleanup_confirmed": True,
            "outcome": {"task_id": task.task_id, "state": "cancelled", "result": {}},
        },
    )
    coord.shared_state.pending_integrate = {
        "task_id": task.task_id,
        "patches": ["/tmp/p.diff"],
        "recovery": _pending_naming_a_window(coord, "open"),
    }
    monkeypatch.setattr(
        coord.writeback,
        "_resume_rollback_pending_integrate",
        lambda pending: {"reversed": list(pending["patches"]), "failed": []},
    )
    report = {"fixes": [], "warnings": []}

    await coord.writeback._resume_recover_pending_integrate(report)

    queued = await coord.tasks.queued()
    assert [(t.kind, t.idempotency_key, t.params, t.requires_lanes, t.lease_ttl_sec) for t in queued] == [
        ("integrate_patch", "integrate_patch:abc-retry1", params, ["benchmark_lane", "server_lifecycle"], 900)
    ]
    assert [f["kind"] for f in report["fixes"]] == ["rolled_back_pending_integrate", "requeued_pending_integrate"]
    assert report["fixes"][1] == {
        "kind": "requeued_pending_integrate",
        "task_id": task.task_id,
        "requeued_task_id": queued[0].task_id,
    }
    assert coord.shared_state.pending_integrate == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "phase", "replayed"),
    [("kept", "accepted", True), ("reverted", "restored", False)],
)
async def test_resume_settles_an_env_only_integrate_from_its_task_row(
    coord: Coordinator, tmp_path: Path, status: str, phase: str, replayed: bool
) -> None:
    """A window that changed only environment variables still owes its recorded verdict.

    It has no patch or artifact to roll back, but a KEEP it recorded is a KEEP:
    clearing the sentinel without reading the task row drops the candidate's
    environment from the stack. A recorded revert still just clears.
    """
    coord.writeback._resumed_from["is_resume"] = True
    task, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="integrate_patch", params={}, idempotency_key="ti-env", task_id="ti-env")
    )
    await coord.tasks.transition(task.task_id, "running")
    result = {
        "kind": "integrate_patch",
        "status": status,
        "specialist_task_id": "env-only-candidate",
        "output_throughput": 120.0,
        "extra_envs_applied": {"ATTN_IMPL": "candidate"},
        "extra_server_args_applied": "",
    }
    await coord.tasks.transition(
        task.task_id,
        "succeeded",
        evidence={
            "cleanup_confirmed": True,
            "outcome": {"task_id": task.task_id, "state": "succeeded", "result": result},
        },
    )
    coord.shared_state.baseline_tput = 100.0
    coord.shared_state.pending_integrate = {
        "task_id": task.task_id,
        "patches": [],
        "artifacts": [],
        "config_changes": {},
        "extra_envs": {"ATTN_IMPL": "candidate"},
        "recovery": _pending_naming_a_window(coord, phase),
    }

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.pending_integrate == {}
    stack = coord.shared_state.optimization_stack or []
    kinds = [f.get("kind") for f in report["fixes"] if isinstance(f, dict)]
    if replayed:
        assert [row.get("extra_envs") for row in stack] == [{"ATTN_IMPL": "candidate"}]
        assert "replayed_pending_integrate" in kinds
    else:
        assert stack == []
        assert "replayed_pending_integrate" not in kinds


@pytest.mark.asyncio
async def test_resume_consistency_keeps_sentinel_when_the_task_row_cannot_be_read(
    coord: Coordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable task registry must not be treated as 'no KEEP exists'."""
    coord.writeback._resumed_from["is_resume"] = True
    sentinel = {
        "task_id": "ti-unreadable",
        "framework_source_root": "/tmp/framework",
        "patches": ["/tmp/p.diff"],
    }
    coord.shared_state.pending_integrate = dict(sentinel)

    async def _boom(*_args, **_kwargs):
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(coord.tasks, "find", _boom)

    rolled_back: list[dict] = []
    monkeypatch.setattr(
        coord.writeback,
        "_resume_rollback_pending_integrate",
        lambda pending: rolled_back.append(pending) or {"reversed": [], "failed": []},
    )

    with pytest.raises(sqlite3.DatabaseError, match="malformed"):
        await coord.writeback._resume_consistency_pass()

    assert rolled_back == []
    assert coord.shared_state.pending_integrate == sentinel


@pytest.mark.asyncio
async def test_resume_consistency_clears_stale_pending_integrate_with_specialist_id(coord: Coordinator) -> None:
    coord.writeback._resumed_from["is_resume"] = True
    coord.shared_state.pending_integrate = {
        "task_id": "ti-stale",
        "specialist_task_id": "spec-stale",
        "recovery": _pending_naming_a_window(coord, "restored"),
    }

    report = await coord.writeback._resume_consistency_pass()

    assert any(isinstance(f, dict) and f.get("kind") == "cleared_stale_pending_integrate" for f in report["fixes"])
    assert coord.shared_state.pending_integrate == {}


@pytest.mark.asyncio
async def test_resume_consistency_enqueues_stack_revalidate_for_unvalidated(coord: Coordinator) -> None:
    coord.writeback._resumed_from["is_resume"] = True
    coord.shared_state.baseline_tput = 100.0
    coord.shared_state.optimization_stack = [
        {
            "action": "explore",
            "variant_name": "v1",
            "candidate_extra_server_args": "--a 1",
            "extra_envs": {"A": "1"},
            "tput": 110.0,
        }
    ]
    coord.shared_state.cumulative_gain_validated_stack_len = 0
    # The lift writes both together, so a stack always has a config behind it.
    coord.shared_state.current_best = {
        "action": "explore",
        "variant_name": "v1",
        "tput": 110.0,
        "extra_server_args": "--a 1",
        "extra_envs": {"A": "1"},
    }

    report = await coord.writeback._resume_consistency_pass()

    assert coord.shared_state.optimization_stack_has_unvalidated_keeps()
    queued = await coord.tasks.queued()
    (rebench,) = [t for t in queued if t.kind == "explore" and t.params.get("source") == STACK_REVALIDATE_SOURCE]
    assert rebench.params["reason"] == "resume_unvalidated_keeps"
    assert any(f.get("kind") == "queued_resume_stack_rebench" for f in report["fixes"])


@pytest.mark.asyncio
async def test_resume_stack_revalidate_promote_clears_flag_and_sets_watermark(coord: Coordinator) -> None:
    coord.shared_state.baseline_tput = 100.0
    coord.shared_state.optimization_stack = [
        {"action": "explore", "variant_name": "v1", "candidate_extra_server_args": "--a 1", "tput": 110.0}
    ]
    coord.shared_state.cumulative_gain_validated_stack_len = 0
    task = SimpleNamespace(task_id="tr-1", params={"source": "stack_revalidate"})
    await coord.writeback.promote_to_shared_state(
        "explore",
        {"winners": [], "best_variant": None, "output_throughput": 121.0},
        task=task,
    )

    assert not coord.shared_state.optimization_stack_has_unvalidated_keeps()
    assert coord.shared_state.cumulative_gain_validated_stack_len == 1
    assert coord.shared_state.cumulative_gain_validated == pytest.approx(21.0)


@pytest.mark.asyncio
async def test_resume_revalidate_failed_rebench_keeps_flag_set(coord: Coordinator) -> None:
    coord.shared_state.baseline_tput = 100.0
    coord.shared_state.optimization_stack = [
        {"action": "explore", "variant_name": "v1", "candidate_extra_server_args": "--a 1", "tput": 110.0}
    ]
    coord.shared_state.cumulative_gain_validated_stack_len = 0
    task = SimpleNamespace(task_id="tr-fail", params={"source": "stack_revalidate"})
    await coord.writeback.promote_to_shared_state(
        "explore",
        {"winners": [], "best_variant": None, "output_throughput": 0.0},
        task=task,
    )

    assert coord.shared_state.optimization_stack_has_unvalidated_keeps()
    assert coord.shared_state.cumulative_gain_validated_stack_len == 0


@pytest.mark.asyncio
async def test_integrate_patch_keep_promotes_stack_and_clears_pending(coord: Coordinator) -> None:
    coord.shared_state.baseline_tput = 100.0
    coord.shared_state.pending_integrate = {"task_id": "ti-1", "recovery": _pending_naming_a_window(coord, "accepted")}
    task = SimpleNamespace(task_id="ti-1", params={})
    await coord.writeback.promote_to_shared_state(
        "integrate_patch",
        {
            "status": "kept",
            "specialist_task_id": "spec-1",
            "output_throughput": 112.0,
            "delta_pct": 12.0,
            "accuracy_pass": True,
            "patches_applied": ["p.diff"],
            "patches_reverted": [],
            "workspace": "/tmp/integrate",
        },
        task=task,
    )

    assert coord.shared_state.pending_integrate == {}
    assert coord.shared_state.current_best["action"] == "integrate_patch"
    assert coord.shared_state.optimization_stack[-1]["variant_name"] == "spec-1"
    assert coord.shared_state.cumulative_gain_validated == pytest.approx(12.0)
    assert coord.shared_state.cumulative_gain_validated_stack_len == len(coord.shared_state.optimization_stack)


# -- stop ----------------------------------------------------------------------
@pytest.mark.asyncio
async def test_stop_is_reported_as_a_stop_request(coord: Coordinator) -> None:
    await coord.stop()
    assert coord.stop_requested()


# -- pump_dispatcher_once --------------------------------------------------
def _sub_result(task_id: str, *, state: str = "succeeded", result=None, error=None):
    from hyperloom.orchestrator.loop.sub_agent_runner import SubAgentResult

    return SubAgentResult(task_id=task_id, state=state, result=result if result is not None else {}, error=error)


@pytest.mark.asyncio
async def test_pump_dispatcher_explore_promotes(coord: Coordinator, monkeypatch) -> None:
    coord.shared_state.baseline_tput = 800.0
    task, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(
            kind="explore",
            params={},
            idempotency_key="disp-explore",
        ),
    )

    async def fake_run(t, **kw):
        return _sub_result(
            t.task_id,
            result={
                "status": "succeeded",
                "winners": [{"name": "v0", "extra_server_args": "--tp 1"}],
                "best_variant": {"name": "v0", "extra_server_args": "--tp 1"},
                "output_throughput": 900.0,
                "round_id": "r1",
                "losers": [],
                "skipped_dup": [],
            },
        )

    monkeypatch.setattr(coord.sub, "run_task", fake_run)
    await coord.dispatcher.pump_dispatcher_once()
    await wait_for_running_action(coord.dispatcher, timeout=5)
    await coord.dispatcher._drain_completions()
    tail = await coord.bus.tail(topic="delegated_result", n=10)
    assert any(m.payload.get("task_id") == task.task_id for m in tail)


@pytest.mark.asyncio
async def test_pump_dispatcher_specialist_bookkeeping(coord: Coordinator, monkeypatch) -> None:
    monkeypatch.setattr("hyperloom.orchestrator.specialists.dispatch.SPECIALIST_AUTO_RETRY_MAX", 0)
    await coord.tasks.create_or_return_existing(
        TaskSpec(
            kind="specialist",
            params={"domain": "kernel_agent"},
            idempotency_key="disp-spec",
        ),
    )

    async def fake_run(t, **kw):
        return _sub_result(
            t.task_id,
            result={
                "status": "succeeded",
                "specialist_done": {"patches_written": []},
            },
        )

    monkeypatch.setattr(coord.sub, "run_task", fake_run)
    await coord.dispatcher.pump_dispatcher_once()
    await wait_for_running_action(coord.dispatcher, timeout=5)
    await coord.dispatcher._drain_completions()
    tail = await coord.bus.tail(topic="delegated_result", n=10)
    assert any(m.payload.get("kind") == "specialist" for m in tail)


@pytest.mark.asyncio
async def test_pump_dispatcher_absorbs_spawn_exception(coord: Coordinator, monkeypatch) -> None:
    await coord.tasks.create_or_return_existing(
        TaskSpec(
            kind="explore",
            params={},
            idempotency_key="disp-boom",
        ),
    )

    async def fake_run(t, **kw):
        raise RuntimeError("spawn boom")

    monkeypatch.setattr(coord.sub, "run_task", fake_run)
    await coord.dispatcher.pump_dispatcher_once()


# -- specialist visibility contract -----------------------------------------
@pytest.mark.asyncio
async def test_running_tasks_reader_sees_live_specialist(coord: Coordinator) -> None:
    """``get_running_tasks`` is the on-demand path and is not turn-bound."""
    spec, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(
            kind="specialist",
            params={"domain": "serving_specialist", "gap_canonical_id": "gap.xyz"},
            idempotency_key="queryable-spec",
        ),
    )
    await coord.tasks.transition(spec.task_id, "running")
    out = coord.conversation._context_running_tasks_reader()
    assert spec.task_id in out
    assert "serving_specialist" in out


# -- warm_specialist_params (rich state) -----------------------------------
@pytest.mark.asyncio
async def test_warm_specialist_params_rich_context(coord: Coordinator, monkeypatch) -> None:
    state = coord.shared_state
    state.framework = "sglang"
    state.stack_fingerprint_meta = {"sglang": "0.4.1"}
    state.model_name = "llama"
    state.gpu_type = "mi300x"
    state.operator_pinned_args = "--max-model-len 131072"
    state.operator_pinned_unset = "--max-num-seqs"
    state.last_trace_analyze = {
        "has_analysis_md": True,
        "analysis_md_path": "/tmp/a.md",
        "roofline_snapshot_id": "snap-1",
        "hot_kernels_top15": [{"name": "gemm"}],
    }
    monkeypatch.setattr(
        state,
        "find_gap",
        lambda cid: {
            "symptom": "mem bound",
            "layer": "attention",
            "domain_hint": "kernel_agent",
            "attempts": [{"r": 1}],
        },
    )
    from hyperloom.inference_optimizer.session import research_hints as rh

    monkeypatch.setattr(rh, "summarise_for_prompt", lambda sd: "HINTS-TEXT")
    from hyperloom.orchestrator.state._shared_state import render as render_mod

    monkeypatch.setattr(render_mod, "render_model_arch_compact", lambda a: "ARCH-NOTES")
    from hyperloom.inference_optimizer import framework_paths as fp

    monkeypatch.setattr(fp, "resolve_kernel_search_roots", lambda: ["/src/root"])
    monkeypatch.setattr(fp, "resolve_framework_tree", lambda framework: "/src/root/vllm/")

    params: dict = {"domain": "kernel_agent", "gap_canonical_id": "g1"}
    await coord.specialist_dispatch.warm_specialist_params(params)
    assert params["framework_version"] == "0.4.1"
    assert params["research_hints"] == "HINTS-TEXT"
    assert params["arch_notes"] == "ARCH-NOTES"
    assert params["framework_source_roots"] == ["/src/root"]
    assert params["session_framework_tree"] == "/src/root/vllm/"
    assert params["gap_symptom"] == "mem bound"
    assert params["operator_pinned_args"] == "--max-model-len 131072"
    assert params["operator_pinned_unset"] == "--max-num-seqs"
    assert "roofline_evidence" in params


# -- _record_fact_per_task (recipe KB amend path) ------------------------------
@pytest.mark.asyncio
async def test_record_fact_per_task_writes_no_lesson_for_an_unadopted_gain(coord: Coordinator, monkeypatch) -> None:
    """A lesson is for a change the session adopted; a measured gain the lift refused teaches nothing."""
    from hyperloom.orchestrator.state.task_registry import Task

    coord.knowledge_plane = KnowledgePlane(recipe_kb=object())
    amends: list[dict] = []
    monkeypatch.setattr(coord.recipe_journal, "kb_amend_recipe", lambda **k: amends.append(k))
    task = Task(task_id="fact-refused", kind="integrate_patch", state="succeeded", params={}, idempotency_key="fx")
    coord.recipe_journal._record_fact_per_task(
        task=task,
        source_session_id="sess",
        result_dict={"status": "kept", "gain_pct": 6.0, "output_throughput": 950.0},
        verdict=Verdict.REFUSED,
    )
    assert not any("append_lesson" in amend for amend in amends)


# -- plateau_advisory_block (triggered) ------------------------------------
@pytest.mark.asyncio
async def test_plateau_advisory_reports_the_config_arm_alone_as_not_a_plateau(coord: Coordinator, monkeypatch) -> None:
    """One dry arm is not a plateau: the phase stays open on the other lever."""
    import hyperloom.orchestrator.phases.machine_state as ps

    coord.shared_state.phase = ps.PHASE_FRAMEWORK_AGENT
    monkeypatch.setattr(
        ps,
        "per_lever_dryness",
        lambda *a, **k: (
            False,
            {
                "recent_keep_gain_pct": 0.1,
                "empty_streak": 3,
                "empty_streak_threshold": 5,
                "keep_gain_threshold_pct": 0.5,
                "lookback": 5,
                "source_consecutive_no_keep": 0,
                "source_threshold": 5,
                "source_candidates_exhausted": False,
                "config_arm_plateaued": True,
                "source_arm_plateaued": False,
                "switch_bottleneck": True,
            },
        ),
    )
    out = coord.conversation.plateau_advisory_block()
    assert "OPTIMIZE config arm plateaued" in out
    assert "Only one arm is dry" in out


@pytest.mark.asyncio
async def test_plateau_advisory_reports_the_source_arm_alone_as_not_a_plateau(coord: Coordinator, monkeypatch) -> None:
    import hyperloom.orchestrator.phases.machine_state as ps

    coord.shared_state.phase = ps.PHASE_FRAMEWORK_AGENT
    monkeypatch.setattr(
        ps,
        "per_lever_dryness",
        lambda *a, **k: (
            False,
            {
                "recent_keep_gain_pct": 5.0,
                "empty_streak": 0,
                "empty_streak_threshold": 5,
                "keep_gain_threshold_pct": 0.5,
                "lookback": 5,
                "source_consecutive_no_keep": 3,
                "source_threshold": 5,
                "source_candidates_exhausted": True,
                "config_arm_plateaued": False,
                "source_arm_plateaued": True,
                "switch_bottleneck": True,
            },
        ),
    )
    out = coord.conversation.plateau_advisory_block()
    assert "OPTIMIZE source arm plateaued" in out
    assert "Only one arm is dry" in out


@pytest.mark.asyncio
async def test_plateau_advisory_both_arms_dry_states_the_advance(coord: Coordinator, monkeypatch) -> None:
    """Both arms dry is the condition the phase actually leaves on."""
    import hyperloom.orchestrator.phases.machine_state as ps

    coord.shared_state.phase = ps.PHASE_FRAMEWORK_AGENT
    monkeypatch.setattr(
        ps,
        "per_lever_dryness",
        lambda *a, **k: (
            True,
            {
                "recent_keep_gain_pct": 0.1,
                "empty_streak": 3,
                "empty_streak_threshold": 5,
                "keep_gain_threshold_pct": 0.5,
                "lookback": 5,
                "source_consecutive_no_keep": 3,
                "source_threshold": 5,
                "source_candidates_exhausted": False,
                "config_arm_plateaued": True,
                "source_arm_plateaued": True,
                "switch_bottleneck": True,
            },
        ),
    )
    out = coord.conversation.plateau_advisory_block()
    assert "OPTIMIZE config arm plateaued" in out
    assert "OPTIMIZE source arm plateaued" in out
    assert "Only one arm is dry" not in out
    assert "KERNEL_AGENT" in out


# -- record_specialist_result ----------------------------------------------
def _ptask(tid: str, kind: str) -> Task:
    return Task(task_id=tid, kind=kind, state="running", params={}, idempotency_key=f"{tid}-k")


@pytest.mark.asyncio
async def test_record_specialist_result_with_proposals(coord: Coordinator) -> None:
    task = _ptask("rec-spec-1", "specialist")
    await coord.specialist_dispatch.record_specialist_result(
        task=task,
        done_payload={
            "domain": "kernel_agent",
            "gap_canonical_id": "g1",
            "proposal_set": [{"name": "fuse-moe"}],
            "summary": "found one",
            "confidence": 0.8,
        },
        source="specialist:rec-spec-1",
    )
    (row,) = coord.shared_state.specialist_rounds
    assert (row["task_id"], row["domain"], row["proposals_total"]) == ("rec-spec-1", "kernel_agent", 1)


@pytest.mark.asyncio
async def test_record_specialist_result_seeds_gaps_from_static_recon(coord: Coordinator) -> None:
    task = _ptask("rec-spec-recon", "specialist")
    await coord.specialist_dispatch.record_specialist_result(
        task=task,
        done_payload={
            "domain": "static_recon_specialist",
            "proposal_set": [],
            "recon": {
                "bridge_candidates": [
                    {
                        "id": "fused-moe",
                        "predicate_file": "vllm/model_executor/fused_moe.py",
                        "why_disabled_here": "gated on a non-gfx950 arch",
                    }
                ]
            },
        },
        source="specialist:rec-spec-recon",
    )
    assert "gap.static_recon.fused-moe" in {gap.get("canonical_id") for gap in coord.shared_state.gaps}


@pytest.mark.asyncio
async def test_record_specialist_result_logs_ungrounded_patches(coord: Coordinator) -> None:
    """A patch nobody could ground has to reach the durable failure log.

    The specialist's own notes reach the prompt only through the single inbox
    line for its task, which is rendered once.
    """
    task = _ptask("rec-spec-ug", "specialist")
    await coord.specialist_dispatch.record_specialist_result(
        task=task,
        done_payload={
            "domain": "kernel_agent",
            "gap_canonical_id": "g1",
            "proposal_set": [],
            "patches_ungrounded": ["missing_target: vllm/nope.py"],
        },
        source="specialist:rec-spec-ug",
    )
    failures = [f for f in coord.shared_state.last_action_failures if f["task_id"] == "rec-spec-ug"]
    assert [f["error_class"] for f in failures] == ["patch_targets_ungrounded"]
    assert "vllm/nope.py" in failures[0]["error_excerpt"]


@pytest.mark.asyncio
async def test_record_specialist_result_logs_proposals_whose_env_files_are_missing(coord: Coordinator) -> None:
    """A proposal dropped at admission for an env file no stage wrote reaches the failure log the same way."""
    task = _ptask("rec-spec-env", "specialist")
    await coord.specialist_dispatch.record_specialist_result(
        task=task,
        done_payload={
            "domain": "candidate_discovery_specialist",
            "gap_canonical_id": "g1",
            "proposal_set": [],
            "proposals_env_ungrounded": ["proposal 'tuned-gemm': AITER_CONFIG_GEMM_BF16 points at /tmp/t.csv"],
        },
        source="specialist:rec-spec-env",
    )
    failures = [f for f in coord.shared_state.last_action_failures if f["task_id"] == "rec-spec-env"]
    assert [f["error_class"] for f in failures] == ["proposal_env_file_missing"]
    assert "AITER_CONFIG_GEMM_BF16" in failures[0]["error_excerpt"]


@pytest.mark.asyncio
async def test_record_specialist_result_logs_proposals_that_named_a_session_file(coord: Coordinator) -> None:
    """A proposal dropped at admission under --no-source-changes reaches the failure log the same way."""
    task = _ptask("rec-spec-file", "specialist")
    await coord.specialist_dispatch.record_specialist_result(
        task=task,
        done_payload={
            "domain": "candidate_discovery_specialist",
            "gap_canonical_id": "g1",
            "proposal_set": [],
            "proposals_naming_session_file": ["proposal 'templated': server arguments name a file under the session"],
        },
        source="specialist:rec-spec-file",
    )
    failures = [f for f in coord.shared_state.last_action_failures if f["task_id"] == "rec-spec-file"]
    assert [f["error_class"] for f in failures] == ["proposal_names_session_file"]
    assert "templated" in failures[0]["error_excerpt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("enablement", [True, False])
async def test_a_session_file_proposal_dropped_in_an_enablement_round_is_held_against_the_lane(
    coord: Coordinator, enablement: bool
) -> None:
    """The lane stops on what the flag refused of its round; a round of another phase has no lane to stop."""
    task = _ptask("rec-spec-lane", "specialist")
    task.params = {"enablement": enablement}
    await coord.specialist_dispatch.record_specialist_result(
        task=task,
        done_payload={
            "domain": "enablement_specialist",
            "proposal_set": [],
            "proposals_naming_session_file": ["proposal 'templated': server arguments name a file"],
        },
        source="specialist:rec-spec-lane",
    )
    held = ["a proposal that names a session file"] if enablement else []
    assert coord.shared_state.enablement.last_refused_source_changes == held


@pytest.mark.asyncio
async def test_record_specialist_result_harvests_findings(coord: Coordinator) -> None:
    """Findings are harvested from any domain that reports them, not just the scout."""
    from hyperloom.inference_optimizer.session import research_hints

    task = _ptask("rec-spec-2", "specialist")
    await coord.specialist_dispatch.record_specialist_result(
        task=task,
        done_payload={
            "domain": "kernel_agent",
            "proposal_set": [],
            "new_findings": [
                {"what": "aiter gemm path is fused upstream", "source": "https://github.com/ROCm/aiter/pull/1"}
            ],
        },
        source="specialist:rec-spec-2",
    )
    assert [hint["what"] for hint in research_hints.load_hints(coord.session_dir)] == [
        "aiter gemm path is fused upstream"
    ]


# -- finalize_recipe_and_journal (KB path) ---------------------------
@pytest.mark.asyncio
async def test_recipe_kb_finalize_skips_without_model(coord: Coordinator) -> None:
    coord.knowledge_plane = KnowledgePlane(recipe_kb=object())
    coord.shared_state.model_name = ""
    coord.shared_state.gpu_type = "mi300x"
    outcome = coord.recipe_journal.finalize_recipe_and_journal()
    assert (outcome["status"], outcome["reason"]) == ("skipped", "missing_model_or_hardware")


# -- handle_intent routing -------------------------------------------------
@pytest.mark.asyncio
async def test_handle_intent_handler_exception_is_recorded(coord: Coordinator, monkeypatch) -> None:
    monkeypatch.setattr(coord.policy, "validate_intent", lambda s, i: None)

    async def _boom(source, intent):
        raise RuntimeError("handler boom")

    monkeypatch.setattr(coord.router, "_handle_send_message", _boom)
    await coord.router.handle_intent("orchestration", _idle_intent())


@pytest.mark.asyncio
async def test_handle_intent_broadcasts_an_alert(coord: Coordinator) -> None:
    alert = {"severity": "high", "summary": "server wedged"}
    await coord.router.handle_intent("orchestration", Intent(type=IntentType.ALERT, payload=alert))
    assert [(m.to_agent, m.payload) for m in await coord.bus.tail(topic="alert")] == [("*", alert)]


_ROUTABLE_PAYLOADS = {
    IntentType.DELEGATE: {"action_name": "baseline", "params": {}},
    IntentType.REQUEST: {"target_agent": "kernel_agent", "kind": "integrate"},
    IntentType.EXTEND_LEASE: {"task_id": "no-such-task", "extra_sec": 60},
    IntentType.PRUNE_BRANCH: {"family": "explore", "reason": "plateau"},
    IntentType.ESCALATE_STRATEGY_CHANGE: {"reason": "stalled", "next_action_hint": "baseline"},
    IntentType.SEND_MESSAGE: {"topic": "status", "body_md": "ok"},
    IntentType.ALERT: {"severity": "high", "summary": "server wedged"},
}


@pytest.mark.parametrize("intent_type", list(IntentType), ids=lambda intent_type: intent_type.value)
@pytest.mark.asyncio
async def test_every_intent_type_is_routed_to_a_handler(coord: Coordinator, intent_type: IntentType) -> None:
    """A type the vocabulary holds and the router cannot route would end every such intent as a handler exception."""
    coord.shared_state.phase = "PRELUDE"

    await coord.router.handle_intent("orchestration", Intent(type=intent_type, payload=_ROUTABLE_PAYLOADS[intent_type]))

    observed = [m.payload.get("kind") for m in await coord.bus.tail(topic="observation")]
    assert "handle_intent_exception" not in observed
    assert coord.shared_state.crash_count == 0


# -- advance_phase_if_needed -----------------------------------------------
@pytest.mark.asyncio
async def test_advance_phase_escalation_transition(coord: Coordinator, monkeypatch) -> None:
    coord.shared_state.phase = "PRELUDE"
    monkeypatch.setattr(
        phase_transitions,
        "compute_next_phase",
        lambda *a, **k: ("FRAMEWORK_AGENT", "optimize_no_more_leverage", {"evidence": "llm_escalation"}),
    )

    async def _entered(*, from_phase, to_phase, reason="", evidence=None):
        return None

    monkeypatch.setattr(coord.phase_machine, "_on_phase_entered", _entered)
    await coord.phase_machine.advance_phase_if_needed()
    assert (coord.shared_state.phase or "").upper() == "FRAMEWORK_AGENT"


@pytest.mark.asyncio
async def test_advance_phase_terminal_sets_stop_reason(coord: Coordinator, monkeypatch) -> None:
    import hyperloom.orchestrator.phases.machine_state as ps

    coord.shared_state.phase = "CYCLE_END"
    coord.shared_state.stop_reason = ""
    monkeypatch.setattr(
        phase_transitions, "compute_next_phase", lambda *a, **k: (ps.PHASE_CLOSE, "target_reached", {"terminal": True})
    )

    async def _entered(*, from_phase, to_phase, reason="", evidence=None):
        return None

    monkeypatch.setattr(coord.phase_machine, "_on_phase_entered", _entered)
    await coord.phase_machine.advance_phase_if_needed()
    assert coord.shared_state.stop_reason == "target_reached"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prior", "target", "reason", "evidence"),
    [
        ("FRAMEWORK_AGENT", "KERNEL_AGENT", "optimize_no_more_leverage", {"hint": "skip_to_kernel"}),
        # Entering the phase whose exit reads the hint is no exception: the hint was emitted for the phase it was
        # emitted in, and carrying it across would end FRAMEWORK_AGENT on arrival.
        ("PRELUDE", "FRAMEWORK_AGENT", "prelude_done", {}),
        ("FRAMEWORK_AGENT", "CYCLE_END", "some_other_reason", {}),
    ],
)
async def test_a_phase_transition_clears_the_pending_hint_whether_or_not_the_hint_drove_it(
    coord: Coordinator, monkeypatch, prior: str, target: str, reason: str, evidence: dict
) -> None:
    coord.shared_state.phase = prior
    coord.shared_state.pending_escalate_hint = "skip_to_kernel"
    monkeypatch.setattr(phase_transitions, "compute_next_phase", lambda *a, **k: (target, reason, dict(evidence)))

    async def _entered(*, from_phase, to_phase, reason="", evidence=None):
        return None

    monkeypatch.setattr(coord.phase_machine, "_on_phase_entered", _entered)
    await coord.phase_machine.advance_phase_if_needed()
    assert (coord.shared_state.phase or "").upper() == target
    assert coord.shared_state.pending_escalate_hint == ""
    assert json.loads((coord.session_dir / "state.json").read_text(encoding="utf-8"))["pending_escalate_hint"] == ""


# -- specialist ownership ----------------------------------------------------
def test_specialist_owner_is_frozen_at_creation_outside_agent_phases(
    coord: Coordinator,
) -> None:
    coord.shared_state.phase = "KERNEL_AGENT"
    explore_params = {
        "domain": "serving_specialist",
        "gap_layer": "perf_explore",
    }
    framework_params = {
        "domain": "serving_specialist",
        "gap_layer": "framework",
    }

    assert coord.specialist_dispatch.stamp_owner(explore_params) == "EXPLORE"
    assert explore_params["source_phase"] == "EXPLORE"
    assert coord.specialist_dispatch.stamp_owner(framework_params) == "FRAMEWORK_AGENT"
    assert framework_params["source_phase"] == "FRAMEWORK_AGENT"


@pytest.mark.parametrize("phase", ["KERNEL_AGENT", "ENABLEMENT"])
def test_a_patch_mode_specialist_is_owned_at_dispatch(coord: Coordinator, phase: str) -> None:
    """A freeform dispatch names no domain, gap layer or authoring phase.

    In patch mode it will still author a diff that lands through ``integrate_patch``, which the breakdown books to
    the framework agent, so that is the owner the round is frozen with.
    """
    coord.shared_state.phase = phase
    params = {"scope": "freeform", "mode": "patch", "task_description": "fix the scheduler crash"}

    assert coord.specialist_dispatch.stamp_owner(params) == "FRAMEWORK_AGENT"
    assert params["source_phase"] == "FRAMEWORK_AGENT"


def test_a_research_specialist_names_no_owner(coord: Coordinator) -> None:
    """A freeform dispatch defaults to research, which authors no patch.

    Owning that round would book a read-only investigation to the framework agent, so it keeps the gap the
    attribution model reports.
    """
    coord.shared_state.phase = "KERNEL_AGENT"
    params = {"scope": "freeform", "task_description": "find out why prefill blocks decode"}

    assert coord.specialist_dispatch.stamp_owner(params) == ""
    assert "source_phase" not in params


# -- the task a delegate becomes ---------------------------------------------
# An explore is admitted on something to measure; the tests that are not about that grid delegate one admission
# has no quarrel with.
_DELEGATE_PARAMS = {"explore": {"grid": [{"name": "v1"}]}}
_MEASURED_BASELINE = {"status": "ok", "output_throughput": 100.0, "completed_requests": 8}
_FAILED_BASELINE = {"status": "failed", "error_class": "server_launch_failed", "error": "server exited 1"}


def _delegate(action_name: str, params=None) -> Intent:
    payload = {
        "action_name": action_name,
        "params": params if params is not None else dict(_DELEGATE_PARAMS.get(action_name, {})),
    }
    return Intent(type=IntentType.DELEGATE, payload=payload)


@pytest.mark.parametrize(
    ("named", "stamped"),
    [
        pytest.param({}, {"source_phase": "FRAMEWORK_AGENT", "lever_kind": None}, id="no-lever-named"),
        pytest.param(
            {"pr_url": "https://example.com/pull/1"},
            {"source_phase": "FRAMEWORK_AGENT", "lever_kind": "upstream_pr"},
            id="an-upstream-pr",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_delegated_patch_specialist_is_queued_with_its_owner(
    coord: Coordinator, tmp_path, monkeypatch, named: dict, stamped: dict
) -> None:
    """The task is where the owner is frozen: the integrate_patch of what the specialist delivers reads it there."""
    import hyperloom.orchestrator.specialists.runner as runner_mod

    # The session's own git tree is the source; a framework installed on the host must not answer for it.
    monkeypatch.setattr(runner_mod, "resolve_framework_tree", lambda _framework: "")
    (tmp_path / "framework" / ".git").mkdir(parents=True)
    coord.shared_state.framework_repo_path = str(tmp_path / "framework")
    coord.shared_state.phase = "FRAMEWORK_AGENT"
    params = {"scope": "freeform", "mode": "patch", "task_description": "fix the scheduler crash", **named}

    await coord.router.handle_intent("orchestration", _delegate("specialist", params))

    (task,) = await coord.tasks.queued()
    assert {key: task.params.get(key) for key in ("source_phase", "lever_kind")} == stamped


async def _baselines(coord: Coordinator) -> list:
    rows = await coord.db.fetchall("SELECT task_id FROM tasks WHERE kind = 'baseline' ORDER BY created_at, rowid")
    return [await coord.tasks.get(row["task_id"]) for row in rows]


async def _run_baseline(coord: Coordinator, task, result: dict) -> None:
    """Run ``task`` to the end with ``result``; the runner books every returned result ``succeeded``."""

    async def _baseline(_ctx):
        return dict(result)

    coord.sub.register_executor("baseline", _baseline)
    lease = await coord.locks.acquire_many(
        list(task.requires_lanes), holder_id=task.task_id, task_id=task.task_id, action="baseline", ttl_sec=600
    )
    await coord.sub.run_task(task, prebound_lease=lease)
    assert (await coord.tasks.get(task.task_id)).state == "succeeded"


@pytest.mark.asyncio
async def test_a_delegated_explore_is_seeded_with_the_stack_it_measures_on(coord: Coordinator) -> None:
    # Regression: explore must inherit current_best.extra_envs as its env base, else the accepted stack's envs
    # collapse to the last variant's delta.
    coord.shared_state.phase = "FRAMEWORK_AGENT"
    coord.shared_state.baseline_tput = 800.0
    coord.shared_state.current_best = {
        "tput": 900.0,
        "extra_server_args": "--kv-cache-dtype fp8",
        "extra_envs": {"VLLM_ROCM_USE_AITER_MHA": "1", "HIP_FORCE_DEV_KERNARG": "1"},
    }

    await coord.router.handle_intent("orchestration", _delegate("explore", {"grid": [{"name": "v0"}]}))

    (task,) = await coord.tasks.queued()
    assert task.params["base_extra_args"] == "--kv-cache-dtype fp8"
    assert task.params["base_extra_envs"] == {
        "VLLM_ROCM_USE_AITER_MHA": "1",
        "HIP_FORCE_DEV_KERNARG": "1",
    }
    assert task.params["keep_threshold_pct"] == pytest.approx(resolve_keep_threshold(coord.shared_state))
    assert task.params["proposal_msg_id"]


@pytest.mark.asyncio
async def test_a_repeated_baseline_delegate_is_answered_by_the_one_still_queued(coord: Coordinator) -> None:
    """A baseline is its launch: a later tick, a key the agent wrote or a param outside the launch starts no second
    bring-up."""
    await coord.router.handle_intent("orchestration", _delegate("baseline", {"runs": 1}))
    (first,) = await _baselines(coord)
    coord.shared_state.tick = int(coord.shared_state.tick or 0) + 7

    await coord.router.handle_intent("orchestration", _delegate("baseline", {"runs": 2, "tag": "again"}))
    await coord.router.handle_intent(
        "orchestration",
        Intent(type=IntentType.DELEGATE, payload={"action_name": "baseline", "idempotency_key": "baseline-take-2"}),
    )

    assert [t.task_id for t in await _baselines(coord)] == [first.task_id]
    assert await _observed(coord, "policy_denied", "rule") == ["duplicate_idempotency_key_running"] * 2


@pytest.mark.asyncio
async def test_baseline_delegates_with_different_launches_queue_separately(coord: Coordinator) -> None:
    await coord.router.handle_intent("orchestration", _delegate("baseline", {}))
    await coord.router.handle_intent(
        "orchestration", _delegate("baseline", {"extra_envs": {"VLLM_ROCM_USE_AITER_MOE": "0"}})
    )

    assert len(await _baselines(coord)) == 2
    assert await _observed(coord, "policy_denied", "rule") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "refusal", "keys_after"),
    [
        (_FAILED_BASELINE, [], ["{key}", "{key}-retry1"]),
        ({**_MEASURED_BASELINE, "measure_round_dropped": True}, [], ["{key}", "{key}-retry1"]),
        (_MEASURED_BASELINE, ["duplicate_idempotency_key"], ["{key}"]),
    ],
    ids=["failed-result", "cold-figure-only", "measured-result"],
)
async def test_a_baseline_twin_answers_a_repeat_delegate_only_once_it_measured(
    coord: Coordinator, result: dict, refusal: list[str], keys_after: list[str]
) -> None:
    """Whether the twin measured is in its result: a failed one, or one that kept only its warm-up's cold figure,
    leaves a retry key; one that measured its hot round is the answer."""
    await coord.router.handle_intent("orchestration", _delegate("baseline", {}))
    (first,) = await _baselines(coord)
    await _run_baseline(coord, first, result)

    await coord.router.handle_intent("orchestration", _delegate("baseline", {}))

    assert await _observed(coord, "policy_denied", "rule") == refusal
    assert [t.idempotency_key for t in await _baselines(coord)] == [
        key.format(key=first.idempotency_key) for key in keys_after
    ]
    denied = [
        m.payload for m in await coord.bus.tail(topic="observation", n=50) if m.payload.get("kind") == "policy_denied"
    ]
    assert all(first.task_id in payload["hint"] for payload in denied)


@pytest.mark.asyncio
async def test_a_baseline_delegate_is_refused_once_every_retry_key_is_spent(coord: Coordinator) -> None:
    from hyperloom.orchestrator.state.task_registry import RETRY_KEY_ATTEMPTS

    for _ in range(RETRY_KEY_ATTEMPTS):
        await coord.router.handle_intent("orchestration", _delegate("baseline", {}))
        (task,) = [t for t in await coord.tasks.queued() if t.kind == "baseline"]
        await coord.tasks.transition(task.task_id, "running")
        await coord.tasks.transition(task.task_id, "failed")
    assert await _observed(coord, "policy_denied", "rule") == []

    await coord.router.handle_intent("orchestration", _delegate("baseline", {}))

    assert len(await _baselines(coord)) == RETRY_KEY_ATTEMPTS
    assert [t for t in await coord.tasks.queued() if t.kind == "baseline"] == []
    assert await _observed(coord, "policy_denied", "rule") == ["duplicate_idempotency_key"]
    assert await _observed(coord, "policy_denied", "reason") == [
        f"delegate{{action_name='baseline'}} duplicate idempotency_key exhausted retries for "
        f"{(await _baselines(coord))[0].idempotency_key!r}"
    ]


# -- handle_delegate branches ----------------------------------------------
@pytest.mark.asyncio
async def test_handle_delegate_pruned_advisory(coord: Coordinator, monkeypatch) -> None:
    coord.shared_state.baseline_tput = 800.0
    coord.shared_state.phase = "FRAMEWORK_AGENT"
    monkeypatch.setattr(coord.shared_state, "is_pruned", lambda a: True)
    await coord.router.handle_delegate("orchestration", _delegate("explore"))
    assert await coord.tasks.queued()
    assert await _observed(coord, "delegate_pruned_advisory", "action") == ["explore"]


@pytest.mark.asyncio
async def test_handle_delegate_admission_denied(coord: Coordinator, monkeypatch) -> None:
    coord.shared_state.phase = "PRELUDE"
    recorded: list = []

    async def _rec(source, intent, denied, action_name=None):
        recorded.append(denied)

    monkeypatch.setattr(coord.router, "record_policy_denied", _rec)
    await coord.router.handle_delegate("orchestration", _delegate("explore"))
    assert [d.rule for d in recorded] == ["phase_incompatible"]
    assert await coord.tasks.queued() == []


# -- one integrate_patch per specialist deliverable -------------------------
def _make_real_patch(coord: Coordinator, sid: str) -> None:
    from hyperloom.inference_optimizer.session.session_paths import runs_dir

    wt = runs_dir(coord.session_dir, "specialist", sid) / "worktree"
    wt.mkdir(parents=True, exist_ok=True)
    (wt / "kernel.py").write_text("# patched\n", encoding="utf-8")


async def _integrate_tasks(coord: Coordinator) -> list:
    rows = await coord.db.fetchall("SELECT task_id FROM tasks WHERE kind = 'integrate_patch' ORDER BY created_at")
    return [await coord.tasks.get(row["task_id"]) for row in rows]


_AUTHORING_PARAMS = {
    "source_phase": "FRAMEWORK_AGENT",
    "domain": "serving_specialist",
    "gap_canonical_id": "gap.framework.moe",
    "gap_layer": "framework",
    "framework_agent_authoring": True,
    "framework_agent_candidate_id": "cand-1",
}
_PATCH_DELIVERABLE = {
    "patches_written": ["kernel.py"],
    "proposal_set": [{"name": "fused-moe", "atomic": True, "extra_envs": {"SGLANG_X": "1"}}],
}
# What the integrate_patch of that deliverable carries, whichever route queued it.
_DELIVERABLE_PARAMS = {
    "specialist_task_id": "spec-a",
    "patch_name": "fused-moe",
    "extra_envs": {"SGLANG_X": "1"},
    "source_phase": "FRAMEWORK_AGENT",
    "domain": "serving_specialist",
    "gap_canonical_id": "gap.framework.moe",
    "gap_layer": "framework",
    "provenance": "specialist:serving_specialist",
    "framework_agent_authoring": True,
    "framework_agent_candidate_id": "cand-1",
}


async def _dispatch_specialist(
    coord: Coordinator, monkeypatch, done: dict, params: dict | None = None
) -> asyncio.Event:
    """Dispatch specialist ``spec-a``; it runs until the returned event is set, then ends with ``done``."""
    monkeypatch.setattr("hyperloom.orchestrator.specialists.dispatch.SPECIALIST_AUTO_RETRY_MAX", 0)
    coord.shared_state.phase = "FRAMEWORK_AGENT"
    coord.shared_state.baseline_tput = 1000.0
    _make_real_patch(coord, "spec-a")
    started, finish = asyncio.Event(), asyncio.Event()

    async def _specialist(_ctx):
        started.set()
        await finish.wait()
        return {"status": "succeeded", "specialist_done": dict(done)}

    coord.sub.register_executor("specialist", _specialist)
    await coord.tasks.create_or_return_existing(
        TaskSpec(
            kind="specialist", params=dict(params or _AUTHORING_PARAMS), idempotency_key="spec-a", task_id="spec-a"
        )
    )
    await coord.dispatcher.pump_dispatcher_once()
    await asyncio.wait_for(started.wait(), timeout=5)
    return finish


async def _end_specialist(coord: Coordinator, finish: asyncio.Event, *, booked: bool = True) -> None:
    finish.set()
    await wait_for_running_action(coord.dispatcher, timeout=5)
    if booked:
        await coord.dispatcher._drain_completions()


def _integrate_request(params: dict | None = None) -> Intent:
    payload = {"action_name": "integrate_patch", "params": params or {"specialist_task_id": "spec-a"}}
    return Intent(type=IntentType.DELEGATE, payload=payload)


async def _observed(coord: Coordinator, kind: str, field: str) -> list:
    return [m.payload[field] for m in await coord.bus.tail(topic="observation", n=50) if m.payload.get("kind") == kind]


@pytest.mark.asyncio
@pytest.mark.parametrize("booked", [False, True], ids=["asked-before-its-result-is-booked", "asked-after"])
async def test_an_agents_integrate_patch_waits_for_its_specialist_and_lands_the_deliverable_once(
    coord: Coordinator, monkeypatch, booked: bool
) -> None:
    """Asked for while the specialist runs it is denied; asked for once it ended it is the task the Coordinator queues."""
    finish = await _dispatch_specialist(coord, monkeypatch, _PATCH_DELIVERABLE)

    await coord.router.handle_intent("orchestration", _integrate_request())

    assert await _observed(coord, "policy_denied", "rule") == ["integrate_patch_specialist_unfinished"]
    assert await _integrate_tasks(coord) == []

    await _end_specialist(coord, finish, booked=booked)
    await coord.router.handle_intent("orchestration", _integrate_request())
    await coord.dispatcher._drain_completions()

    (task,) = await _integrate_tasks(coord)
    assert (task.state, task.idempotency_key) == ("queued", "integrate_patch:spec-a")
    assert {key: task.params.get(key) for key in _DELIVERABLE_PARAMS} == _DELIVERABLE_PARAMS
    assert task.params["keep_threshold_pct"] == pytest.approx(resolve_keep_threshold(coord.shared_state))
    assert await _observed(coord, "specialist_patch_integrate_queued", "task_id") == ([task.task_id] if booked else [])


@pytest.mark.asyncio
async def test_an_agent_cannot_integrate_a_specialist_that_left_nothing(coord: Coordinator, monkeypatch) -> None:
    finish = await _dispatch_specialist(coord, monkeypatch, {"patches_written": []})
    await _end_specialist(coord, finish)

    await coord.router.handle_intent("orchestration", _integrate_request())

    assert await _observed(coord, "policy_denied", "rule") == ["integrate_patch_no_deliverable"]
    assert await _integrate_tasks(coord) == []


@pytest.mark.asyncio
async def test_an_agent_cannot_queue_an_integrate_patch_that_names_no_specialist(coord: Coordinator) -> None:
    """Denied where it enters, so it never takes the landing lanes to fail in the executor."""
    coord.shared_state.phase = "FRAMEWORK_AGENT"
    coord.shared_state.baseline_tput = 1000.0

    params = {"source_phase": "FRAMEWORK_AGENT", "enablement_launch_only": True}

    await coord.router.handle_intent("orchestration", _integrate_request(params))

    assert await _observed(coord, "policy_denied", "rule") == ["integrate_patch_no_specialist"]
    assert await _integrate_tasks(coord) == []
    assert coord.shared_state.last_action_failures == []


@pytest.mark.asyncio
async def test_an_agent_cannot_queue_the_integrate_patch_of_an_upstream_pr(coord: Coordinator) -> None:
    """Only the FRAMEWORK_AGENT pump lands a diff fetched from an upstream PR."""
    coord.shared_state.phase = "FRAMEWORK_AGENT"
    coord.shared_state.baseline_tput = 1000.0
    params = {
        "patch_source": "upstream_pr",
        "candidate": {"repo": "vllm-project/vllm", "pr_number": 1015},
        "source_phase": "FRAMEWORK_AGENT",
    }

    await coord.router.handle_intent("orchestration", _integrate_request(params))

    assert await _observed(coord, "policy_denied", "rule") == ["integrate_patch_upstream_pr"]
    assert await _integrate_tasks(coord) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ended_with", "refusal", "tasks_after"),
    [
        (None, "duplicate_idempotency_key_running", 1),
        ({"status": "reverted", "benched": True}, "duplicate_idempotency_key", 1),
        ({"status": "apply_failed"}, None, 2),
    ],
    ids=["still-queued", "benchmarked", "ended-unmeasured"],
)
async def test_an_agents_integrate_patch_meets_the_one_the_coordinator_queued(
    coord: Coordinator,
    monkeypatch,
    ended_with: dict | None,
    refusal: str | None,
    tasks_after: int,
) -> None:
    """Every route shares the deliverable's key, so it is benchmarked once; a retry is the same deliverable."""
    await _end_specialist(coord, await _dispatch_specialist(coord, monkeypatch, _PATCH_DELIVERABLE))
    (queued,) = await _integrate_tasks(coord)
    if ended_with is not None:

        async def _integrate(_ctx):
            return dict(ended_with)

        coord.sub.register_executor("integrate_patch", _integrate)
        lease = await coord.locks.acquire_many(
            list(queued.requires_lanes),
            holder_id=queued.task_id,
            task_id=queued.task_id,
            action="integrate_patch",
            ttl_sec=600,
        )
        await coord.sub.run_task(queued, prebound_lease=lease)

    await coord.router.handle_intent("orchestration", _integrate_request())

    assert await _observed(coord, "policy_denied", "rule") == ([refusal] if refusal else [])
    tasks = await _integrate_tasks(coord)
    assert [task.idempotency_key for task in tasks] == ["integrate_patch:spec-a", "integrate_patch:spec-a-retry1"][
        :tasks_after
    ]
    assert {key: tasks[-1].params.get(key) for key in _DELIVERABLE_PARAMS} == _DELIVERABLE_PARAMS


@pytest.mark.asyncio
async def test_a_finished_deliverable_is_queued_for_integrate_patch_once(coord: Coordinator, monkeypatch) -> None:
    await _end_specialist(coord, await _dispatch_specialist(coord, monkeypatch, _PATCH_DELIVERABLE))
    await coord.phase_framework.integrate_specialist_deliverable(
        task=await coord.tasks.get("spec-a"), done_payload=dict(_PATCH_DELIVERABLE)
    )

    (task,) = await _integrate_tasks(coord)
    assert (task.state, task.idempotency_key) == ("queued", "integrate_patch:spec-a")


@pytest.mark.asyncio
@pytest.mark.parametrize("inside", [False, True], ids=["outside-the-session", "inside-the-session"])
async def test_a_deliverable_is_queued_only_when_its_paths_stay_inside_the_session(
    coord: Coordinator, monkeypatch, tmp_path: Path, inside: bool
) -> None:
    """The path walk runs where the deliverable becomes task params, on both routes, so a refusal leaves no row."""
    probe_config = (coord.session_dir if inside else tmp_path.parent / f"{tmp_path.name}-elsewhere") / "probe.yaml"
    finish = await _dispatch_specialist(
        coord,
        monkeypatch,
        _PATCH_DELIVERABLE,
        params={
            "enablement": True,
            "source_phase": "ENABLEMENT",
            "domain": "serving_specialist",
            "gap_canonical_id": "gap.enablement.boot",
            "enablement_origin": "eval",
            "enablement_probe_config_path": str(probe_config),
        },
    )

    await _end_specialist(coord, finish)
    await coord.router.handle_intent("orchestration", _integrate_request())

    refused_by_the_coordinator = await _observed(coord, "specialist_patch_integrate_refused", "rule")
    refused_to_the_agent = await _observed(coord, "policy_denied", "rule")
    tasks = await _integrate_tasks(coord)
    if inside:
        assert (refused_by_the_coordinator, refused_to_the_agent) == ([], ["duplicate_idempotency_key_running"])
        assert [task.params["config_path"] for task in tasks] == [str(probe_config)]
    else:
        assert (refused_by_the_coordinator, refused_to_the_agent) == (
            ["path_outside_session_dir"],
            ["path_outside_session_dir"],
        )
        assert tasks == []
        assert await _observed(coord, "specialist_patch_integrate_refused", "specialist_task_id") == ["spec-a"]
        assert coord.shared_state.last_action_failures == []


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True], ids=["queued-by-the-coordinator", "delegate"])
async def test_an_enablement_round_moves_onto_the_integrate_patch_of_its_config_deliverable(
    coord: Coordinator, monkeypatch, delegated: bool
) -> None:
    """The round the specialist held is handed to the task that measures what it delivered, whoever queued it."""

    finish = await _dispatch_specialist(
        coord,
        monkeypatch,
        {"proposal_set": [{"name": "enable", "extra_envs": {"X": "1"}}]},
        params={
            "enablement": True,
            "source_phase": "ENABLEMENT",
            "domain": "serving_specialist",
            "gap_canonical_id": "gap.enablement.boot",
        },
    )
    opened = await coord.rounds.open("round-spec-a", now_unix=1.0, holder_task_id="spec-a", lease_sec=600.0)
    assert opened.ok

    await _end_specialist(coord, finish, booked=not delegated)
    if delegated:
        await coord.router.handle_intent("orchestration", _integrate_request())

    (task,) = await _integrate_tasks(coord)
    assert (task.params["enablement"], task.params["extra_envs"]) == (True, {"X": "1"})
    assert (await coord.rounds.held()).holder_task_id == task.task_id


# -- promote_warm_replay branches ------------------------------------------
def _warm_task():
    from hyperloom.orchestrator.state.task_registry import Task

    return Task(
        task_id="warm-x",
        kind="replay_warm_recipe",
        state="running",
        params={"extra_envs": {"HSA_FORCE": "1"}, "baseline_tput_anchor": 800.0},
        idempotency_key="warm-k",
    )


def test_promote_warm_replay_already_pushed(coord: Coordinator) -> None:
    coord.shared_state.baseline_tput = 800.0
    coord.shared_state.optimization_stack = [{"action": "replay_warm_recipe"}]
    coord.phase_prelude.promote_warm_replay(
        {"status": "succeeded", "output_throughput": 900.0},
        task=_warm_task(),
    )
    n = sum(
        1
        for e in coord.shared_state.optimization_stack
        if isinstance(e, dict) and e.get("action") == "replay_warm_recipe"
    )
    assert n == 1


# -- on_enter_close 7-step sequencer ---------------------------------------
@pytest.mark.asyncio
async def test_on_enter_close_runs_full_sequence(coord: Coordinator, monkeypatch) -> None:
    async def _fake_run(task, **kw):
        from hyperloom.orchestrator.loop.sub_agent_runner import SubAgentResult

        return SubAgentResult(task_id=task.task_id, state="succeeded", result={}, error=None)

    monkeypatch.setattr(coord.sub, "run_task", _fake_run)
    from hyperloom.orchestrator.phases.machine import Transition

    coord.shared_state.set_stop_reason("target_reached")
    await coord.phase_close.on_enter_close(
        Transition(from_phase="CYCLE_END", to_phase="CLOSE", reason="CYCLE_END", evidence={})
    )
    assert coord.shared_state.close_sequence_done is True
    assert coord.shared_state.stop_reason


# -- _pump_framework_agent_phase -----------------------------------------------
def _enter_framework(coord: Coordinator) -> None:
    import hyperloom.orchestrator.phases.machine_state as ps

    coord.shared_state.phase = ps.PHASE_FRAMEWORK_AGENT
    coord.shared_state.framework_agent_phase_done = False


@pytest.mark.asyncio
async def test_pump_framework_agent_routes_a_candidate_to_its_integrate_patch(coord: Coordinator, monkeypatch) -> None:
    """The pump queues a direct-route candidate's integrate_patch itself."""
    _enter_framework(coord)
    candidate = {
        "candidate_id": "c1",
        "pr_url": "https://example.com/pr/1",
        "batch_id": "b1",
        "route": "direct_framework",
    }
    monkeypatch.setattr(
        coord.phase_framework,
        "_select_next_framework_agent_candidate",
        lambda exclude_ids=(): None if candidate["candidate_id"] in exclude_ids else candidate,
    )

    await coord.phase_framework._pump_framework_agent_phase()

    (task,) = [t for t in await coord.tasks.queued() if t.kind == "integrate_patch"]
    assert task.params["framework_agent_candidate_id"] == "c1"
    assert task.params["patch_source"] == "upstream_pr"


_PR_CANDIDATE = {
    "pr_url": "https://github.com/sgl-project/sglang/pull/42",
    "diff_url": "https://github.com/sgl-project/sglang/pull/42.diff",
    "repo": "sgl-project/sglang",
    "ref": "perf/moe",
    "title": "perf: fuse the MoE gate",
    "framework": "sglang",
    "route": "direct_framework",
}


async def _pump_discovered_candidate(coord: Coordinator, monkeypatch) -> list[str]:
    """Pump FRAMEWORK_AGENT once over one discovered upstream PR; returns the discovery rounds later pumps ask for."""
    _enter_framework(coord)
    coord.shared_state.framework_agent_batches = [{"batch_id": "b1", "candidates": [dict(_PR_CANDIDATE)]}]
    discoveries: list[str] = []

    async def _discover(*, reason: str) -> bool:
        discoveries.append(reason)
        return True

    monkeypatch.setattr(coord.phase_framework, "_maybe_enqueue_candidate_discovery", _discover)
    await coord.phase_framework._pump_framework_agent_phase()
    return discoveries


@pytest.mark.asyncio
async def test_pump_framework_agent_does_not_route_an_in_flight_candidate_again(
    coord: Coordinator, monkeypatch
) -> None:
    """A candidate whose integrate_patch is queued is neither queued again nor passed over for discovery."""
    discoveries = await _pump_discovered_candidate(coord, monkeypatch)

    await coord.phase_framework._pump_framework_agent_phase()

    (task,) = await _integrate_tasks(coord)
    assert (task.state, task.params["patch_source"]) == ("queued", "upstream_pr")
    assert discoveries == []


@pytest.mark.asyncio
async def test_pump_framework_agent_moves_on_from_a_candidate_whose_integrate_patch_was_cancelled(
    coord: Coordinator, monkeypatch
) -> None:
    """A row cancelled while queued books no result, so the pump gives its candidate the terminal row."""
    discoveries = await _pump_discovered_candidate(coord, monkeypatch)
    (task,) = await _integrate_tasks(coord)
    await coord.tasks.transition(task.task_id, "cancelled", {"reason": "phase_budget"})

    for _ in range(3):
        await coord.phase_framework._pump_framework_agent_phase()

    assert [task.task_id] == [t.task_id for t in await _integrate_tasks(coord)]
    assert [(row["status"], row["provenance"]) for row in coord.shared_state.framework_agent_phase_progress] == [
        ("no_result_failed", "pump")
    ]
    assert discoveries == ["candidate_pool_empty", "candidate_pool_empty"]


# -- atomic config levers ride with the patch they are inseparable from -----
async def _queued_integrate_params(coord: Coordinator) -> dict:
    """Return the params of the integrate_patch task the bridge just queued."""
    rows = [t for t in await coord.tasks.queued() if t.kind == "integrate_patch"]
    assert rows, "the bridge queued no integrate_patch task"
    return dict(rows[-1].params)


@pytest.mark.asyncio
async def test_integrate_patch_task_carries_atomic_config_lever(coord: Coordinator) -> None:
    """A lever the specialist marked ``atomic`` reaches integrate_patch with its patch.

    The patch clears a framework guard that the server then asserts on through the
    flag, so a round that applies one without the other cannot boot.
    """
    from hyperloom.orchestrator.state.task_registry import Task

    sid = "spec-atomic-lever"
    _make_real_patch(coord, sid)
    task = Task(task_id=sid, kind="specialist", state="running", params={}, idempotency_key="kv-atomic")
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={
            "patches_written": ["kernel.py"],
            "proposal_set": [
                {
                    "name": "deepseek-v4-rocm-enable",
                    "atomic": True,
                    "extra_args": "--kv-cache-dtype fp8",
                    "extra_envs": {"VLLM_MHC_TORCH_FALLBACK": "1"},
                }
            ],
        },
    )
    params = await _queued_integrate_params(coord)
    assert params["extra_server_args"] == "--kv-cache-dtype fp8"
    assert params["extra_envs"] == {"VLLM_MHC_TORCH_FALLBACK": "1"}


@pytest.mark.asyncio
async def test_integrate_patch_task_omits_non_atomic_config_lever(coord: Coordinator) -> None:
    """An ordinary companion lever stays the config bridge's business, not the patch's."""
    from hyperloom.orchestrator.state.task_registry import Task

    sid = "spec-plain-lever"
    _make_real_patch(coord, sid)
    task = Task(task_id=sid, kind="specialist", state="running", params={}, idempotency_key="kv-plain")
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={
            "patches_written": ["kernel.py"],
            "proposal_set": [{"name": "opt-only", "extra_args": "--speculative-num-steps 3"}],
        },
    )
    params = await _queued_integrate_params(coord)
    assert "extra_server_args" not in params
    assert "extra_envs" not in params


@pytest.mark.asyncio
async def test_enablement_patch_carries_its_companion_lever_even_when_not_atomic(coord: Coordinator) -> None:
    """An ENABLEMENT round takes the lever from the lane, not from ``atomic``.

    Observed live: a specialist emitted ``atomic: false`` on a lever whose own
    reason read "Required to boot at all once the patch lands". Trusting that
    boolean drops ``--kv-cache-dtype fp8``, every launch dies on the assertion the
    patch was written to get past, no round is ever kept, and the recipe the run
    exists to produce is never emitted.
    """
    from hyperloom.orchestrator.state.task_registry import Task

    sid = "spec-enablement-lever"
    _make_real_patch(coord, sid)
    task = Task(
        task_id=sid,
        kind="specialist",
        state="running",
        params={"enablement": True},
        idempotency_key="kv-enablement",
    )
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={
            "patches_written": ["kernel.py"],
            "proposal_set": [
                {
                    "name": "dsv4-flash-fp8-kvcache-fp8",
                    "atomic": False,
                    "extra_args": "--kv-cache-dtype fp8",
                    "reason": "Required to boot at all once the patch lands.",
                }
            ],
        },
    )
    params = await _queued_integrate_params(coord)
    assert params["extra_server_args"] == "--kv-cache-dtype fp8"


@pytest.mark.asyncio
async def test_optimization_patch_still_omits_a_non_atomic_lever(coord: Coordinator) -> None:
    """Outside enablement the precedence is unchanged: a patch is its own outcome."""
    from hyperloom.orchestrator.state.task_registry import Task

    sid = "spec-opt-lever"
    _make_real_patch(coord, sid)
    task = Task(task_id=sid, kind="specialist", state="running", params={}, idempotency_key="kv-opt")
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={
            "patches_written": ["kernel.py"],
            "proposal_set": [{"name": "opt-only", "atomic": False, "extra_args": "--speculative-num-steps 3"}],
        },
    )
    assert "extra_server_args" not in (await _queued_integrate_params(coord))


@pytest.mark.asyncio
async def test_enablement_round_inherits_the_flags_earlier_rounds_established(coord: Coordinator) -> None:
    """A flag the architecture requires outlives the deliverable that first named it.

    Observed live: round 1 established ``--kv-cache-dtype fp8``, round 3's specialist
    was working a different blocker and restated no lever at all, and the round went
    straight back to ``AssertionError: DeepseekV4 only supports fp8 kv-cache format
    for now, got auto`` -- a wall round 1 had already cleared. ``_rearm_on_advanced``
    accumulates these into ``accepted_config``; the launch has to read them back.
    """
    from hyperloom.orchestrator.state.task_registry import Task

    coord.shared_state.enablement.accepted_config = {
        "extra_server_args": "--kv-cache-dtype fp8",
        "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
    }
    sid = "spec-inherit"
    _make_real_patch(coord, sid)
    task = Task(
        task_id=sid,
        kind="specialist",
        state="running",
        params={"enablement": True},
        idempotency_key="kv-inherit",
    )
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={
            "patches_written": ["kernel.py"],
            # This round restates nothing, exactly as the live round-3 deliverable did.
            "proposal_set": [{"name": "rocm-aiter-sparse-indexer", "atomic": False, "extra_args": ""}],
        },
    )
    params = await _queued_integrate_params(coord)
    assert "--kv-cache-dtype fp8" in params["extra_server_args"]
    assert params["extra_envs"]["VLLM_ROCM_USE_AITER"] == "1"


@pytest.mark.asyncio
async def test_this_round_overrides_an_inherited_flag(coord: Coordinator) -> None:
    """Inheriting is not pinning: the current round still has the last word."""
    from hyperloom.orchestrator.state.task_registry import Task

    coord.shared_state.enablement.accepted_config = {"extra_server_args": "--max-num-seqs 64"}
    sid = "spec-override"
    _make_real_patch(coord, sid)
    task = Task(
        task_id=sid,
        kind="specialist",
        state="running",
        params={"enablement": True},
        idempotency_key="kv-override",
    )
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={
            "patches_written": ["kernel.py"],
            "proposal_set": [{"name": "raise-seqs", "atomic": False, "extra_args": "--max-num-seqs 128"}],
        },
    )
    args = (await _queued_integrate_params(coord))["extra_server_args"]
    assert "--max-num-seqs 128" in args
    assert "64" not in args


@pytest.mark.asyncio
async def test_optimization_rounds_inherit_nothing(coord: Coordinator) -> None:
    """The inheritance is an enablement rule; optimization keeps its own precedence."""
    from hyperloom.orchestrator.state.task_registry import Task

    coord.shared_state.enablement.accepted_config = {"extra_server_args": "--kv-cache-dtype fp8"}
    sid = "spec-no-inherit"
    _make_real_patch(coord, sid)
    task = Task(task_id=sid, kind="specialist", state="running", params={}, idempotency_key="kv-noinherit")
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={"patches_written": ["kernel.py"], "proposal_set": [{"name": "opt", "extra_args": ""}]},
    )
    assert "extra_server_args" not in (await _queued_integrate_params(coord))


@pytest.mark.asyncio
async def test_integrate_patch_task_survives_a_non_dict_first_proposal(coord: Coordinator) -> None:
    """A malformed proposal entry costs the integrate_patch its patch name, not the task itself."""
    from hyperloom.orchestrator.state.task_registry import Task

    sid = "spec-bare-proposal"
    _make_real_patch(coord, sid)
    task = Task(task_id=sid, kind="specialist", state="running", params={}, idempotency_key="kv-bare")
    await coord.phase_framework.integrate_specialist_deliverable(
        task=task,
        done_payload={"patches_written": ["kernel.py"], "proposal_set": ["fuse-moe"]},
    )
    assert (await _queued_integrate_params(coord))["patch_name"] == ""


@pytest.mark.asyncio
async def test_a_restored_tree_settles_even_when_the_task_carried_no_result(coord, pending_candidate):
    """An attempt that died after putting the tree back has nothing left to roll back.

    The verdict table needs a result to say "settled", and this task has an
    empty one, so the sentinel used to be held until someone edited state.json.
    """
    candidate = await pending_candidate(patches=True)
    assert isinstance(_pending_window(coord).undo(), Undone)
    await coord.tasks.transition(candidate.task.task_id, "running")
    await coord.tasks.transition(candidate.task.task_id, "failed")
    await coord.tasks.append_completion_evidence(
        candidate.task.task_id, {"outcome": {"result": {}}, "cleanup_confirmed": True}
    )
    report = {"fixes": [], "warnings": []}

    await coord.writeback._resume_recover_pending_integrate(report)

    assert coord.shared_state.pending_integrate == {}
    assert any(entry.get("kind") == "settled_pending_integrate" for entry in report["fixes"])


@pytest.mark.asyncio
async def test_a_failed_online_restore_is_retried_not_held_forever(coord, pending_candidate):
    """_finish_attempt returns normally on a failed restore, so the row reads succeeded.

    That discharged nothing: the teardown is still owed and must be retried.
    """
    candidate = await pending_candidate(patches=True)
    await coord.tasks.transition(candidate.task.task_id, "running")
    await coord.tasks.transition(candidate.task.task_id, "succeeded")
    await coord.tasks.append_completion_evidence(
        candidate.task.task_id,
        {
            "outcome": {"result": {"status": "failed", "error_class": "integrate_restore_incomplete"}},
            "cleanup_confirmed": True,
        },
    )
    report = {"fixes": [], "warnings": []}

    await coord.writeback._resume_recover_pending_integrate(report)

    # The rollback ran, so the candidate's edits are gone from the tree.
    assert (candidate.root / "cfg.json").read_text(encoding="utf-8") == "A\n"
