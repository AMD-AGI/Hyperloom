# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""IntegratePatchExecutor tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hyperloom.orchestrator.tests._helpers import (
    patch_integrate_patch_roots,
)

from hyperloom.rounds.accuracy_gate import framework_run_eval_envs


















def test_framework_run_eval_envs_forces_for_authored_with_baseline():
    assert framework_run_eval_envs({"framework_agent_authoring": True, "accuracy_baseline": 0.8}) == {
        "RUN_EVAL": "true"
    }
    assert framework_run_eval_envs({"framework_agent_candidate_id": "c1", "accuracy_baseline": 0.8}) == {
        "RUN_EVAL": "true"
    }


def test_framework_run_eval_envs_no_force_without_baseline():
    # No baseline score -> nothing to gate against -> don't force eval.
    assert framework_run_eval_envs({"framework_agent_authoring": True}) is None
    assert framework_run_eval_envs({"framework_agent_authoring": True, "accuracy_baseline": 0.0}) is None


def test_framework_run_eval_envs_forces_only_for_eval_origin_enablement():
    # Eval-origin fails closed without a raw accuracy; boot-origin stays provisional.
    assert framework_run_eval_envs({"enablement": True, "enablement_origin": "eval"}) == {"RUN_EVAL": "true"}
    assert framework_run_eval_envs({"enablement": True, "enablement_origin": "launch"}) is None
    assert framework_run_eval_envs({"enablement": True}) is None


def test_framework_run_eval_envs_none_for_generic_explore():
    assert framework_run_eval_envs({"specialist_task_id": "s1", "accuracy_baseline": 0.8}) is None
    assert framework_run_eval_envs({}) is None




def test_session_framework_root_is_named_not_guessed(tmp_path: Path, monkeypatch):
    """``resolve_session_framework_root`` answers "which tree is this session
    optimising", which is a different question from "what may be edited"."""
    from hyperloom.frameworks.framework_paths import (
        _scriptable_frameworks,
        resolve_session_framework_root,
    )

    scriptable = _scriptable_frameworks()
    assert scriptable, "no scriptable framework registered to exercise the prefixed path"
    prefix = scriptable[0].upper()
    monkeypatch.setenv("FRAMEWORK", scriptable[0])

    session = tmp_path / "session-checkout"
    session.mkdir()
    monkeypatch.delenv(f"{prefix}_REPO_PATH", raising=False)
    monkeypatch.delenv(f"{prefix}_DIR", raising=False)

    monkeypatch.delenv("FRAMEWORK_REPO_PATH", raising=False)
    assert resolve_session_framework_root() == ""

    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(session))
    assert resolve_session_framework_root() == f"{session}/"

    # The framework-prefixed name is the more specific statement and wins.
    prefixed = tmp_path / "prefixed-checkout"
    prefixed.mkdir()
    monkeypatch.setenv(f"{prefix}_REPO_PATH", str(prefixed))
    assert resolve_session_framework_root() == f"{prefixed}/"


def test_session_framework_root_ignores_other_framework_env(
    tmp_path: Path,
    monkeypatch,
):
    from hyperloom.frameworks.framework_paths import resolve_session_framework_root

    active = tmp_path / "active-sglang"
    stale = tmp_path / "stale-vllm"
    active.mkdir()
    stale.mkdir()
    monkeypatch.setenv("FRAMEWORK", "sglang")
    monkeypatch.delenv("SGLANG_REPO_PATH", raising=False)
    monkeypatch.delenv("SGLANG_DIR", raising=False)
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(active))
    monkeypatch.setenv("VLLM_REPO_PATH", str(stale))

    assert resolve_session_framework_root() == f"{active}/"








# --------------------------------------------------------------------------- #
# Structural vetting of an untrusted diff, before it reaches ``git apply``.
#
# ``vet_patches`` only runs at authoring time, so an explicit ``params.patches``
# entry and every fetched ``upstream_pr`` diff reach the executor unvetted. Two
# gates cover them: patch-root resolution, and ``_stage_apply``'s unified-diff
# and path checks. The invariant asserted here is the one they jointly hold.
# --------------------------------------------------------------------------- #




