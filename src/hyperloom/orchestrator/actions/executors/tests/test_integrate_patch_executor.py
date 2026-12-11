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


_VALID_PATCH = """\
diff --git a/src.py b/src.py
index 0000000..1111111 100644
--- a/src.py
+++ b/src.py
@@ -1,2 +1,2 @@
 def f():
-    return 1
+    return 2
"""


# Targets an existing file with stale context lines — exercises the
# ``git_apply_failed`` path, distinct from the ``patch_target_missing`` preflight.
_BAD_PATCH = """\
diff --git a/src.py b/src.py
index 0000000..1111111 100644
--- a/src.py
+++ b/src.py
@@ -1,2 +1,2 @@
 def f():
-    return 999
+    return 2
"""


# A framework rewrite in the shape the enablement lane authors them: the new
# path only runs when an environment variable turns it on.
_SWITCH_GATED_PATCH = """\
diff --git a/src.py b/src.py
index 0000000..1111111 100644
--- a/src.py
+++ b/src.py
@@ -1,2 +1,5 @@
+import os
 def f():
-    return 1
+    if os.environ.get("HL_TEST_FUSE") == "1":
+        return 2
+    return 1
"""


# The reads a scan of diff lines cannot tell apart from the gate above: an
# opt-out that runs the new path precisely while the name is unset, a write,
# and a value the code needs. None of them keeps the change from running, so
# none of them may cost the round its bench.
_ENV_READING_PATCH = """\
diff --git a/src.py b/src.py
index 0000000..1111111 100644
--- a/src.py
+++ b/src.py
@@ -1,2 +1,6 @@
+import os
 def f():
-    return 1
+    if not os.environ.get("HL_TEST_DISABLE_FAST_PATH"):
+        os.environ["HL_TEST_CHILD_FLAG"] = "1"
+        return 2 + len(os.getenv("TRITON_CACHE_DIR") or "")
+    return 1
"""


# Targets a file absent from the framework tree — must be caught by the
# missing-target preflight, not a wasted ``git apply``.
_MISSING_TARGET_PATCH = """\
diff --git a/nonexistent.py b/nonexistent.py
index 0000000..1111111 100644
--- a/nonexistent.py
+++ b/nonexistent.py
@@ -1,1 +1,1 @@
-OLD
+NEW
"""


@pytest.fixture(autouse=True)
def _integrate_patch_test_framework_roots(monkeypatch, tmp_path):
    patch_integrate_patch_roots(monkeypatch, tmp_path)


def _write_specialist_workspace(
    session_dir: Path,
    task_id: str,
    *,
    patch_contents: list[str] | None = None,
    done_payload_override: dict[str, Any] | None = None,
) -> Path:
    workspace = session_dir / "runs" / "specialist" / task_id
    (workspace / "worktree" / "patches").mkdir(parents=True, exist_ok=True)
    patch_paths: list[str] = []
    for i, contents in enumerate([_VALID_PATCH] if patch_contents is None else patch_contents, start=1):
        path = workspace / "worktree" / "patches" / f"{i:03d}_test.patch"
        path.write_text(contents, encoding="utf-8")
        patch_paths.append(f"patches/{path.name}")
    payload: dict[str, Any] = {
        "gap_canonical_id": "gap.test.integrate",
        "domain": "serving_specialist",
        "proposal_set": [],
        "patches_written": patch_paths,
        "summary": "PR-A4 test",
        "confidence": 0.5,
    }
    if done_payload_override:
        payload.update(done_payload_override)
    (workspace / "specialist_done.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    return workspace


_BASE_TPUT = 100.0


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


def _patch_for(rel_path: str) -> str:
    """A minimal unified diff naming ``rel_path`` as its modify target."""
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"index 0000000..1111111 100644\n"
        f"--- a/{rel_path}\n"
        f"+++ b/{rel_path}\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )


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


# Enablement runnable gate: the bench is the launch probe; positive throughput
# means the server booted -> KEEP; else -> REVERT. The perf/accuracy KEEP gate is
# bypassed for enablement-tagged integrations.
def _persist_observation(session_dir: Path, slot: str, log_text: str) -> str:
    """Observe ``log_text`` as a server log and persist it the way a round does."""
    from hyperloom.bringup import observe_bringup, write_boot_observation
    from hyperloom.inference_optimizer.session.session_paths import bringup_dir

    out = session_dir / slot
    out.mkdir(parents=True, exist_ok=True)
    verdict = observe_bringup(server_log=log_text, session_dir=session_dir)
    return write_boot_observation(verdict.observation, records=bringup_dir(session_dir), output_dir=out, attempt=0)


_KEEP_RECORD_KEYS = (
    "enablement_environment_closure",
    "enablement_installed_versions_at_keep",
)


def _assert_ledger_survived(ledger):
    assert [row["outcome"] for row in ledger] == ["applied"]
    assert ledger[0]["round_task_id"] == "t-spec-ledger"
    # Nothing has judged the round yet, so no row claims the graded launch.
    assert ledger[0]["round_disposition"] == "unreported"
    assert ledger[0]["present_at_final_launch"] is False


# --------------------------------------------------------------------------- #
# Structural vetting of an untrusted diff, before it reaches ``git apply``.
#
# ``vet_patches`` only runs at authoring time, so an explicit ``params.patches``
# entry and every fetched ``upstream_pr`` diff reach the executor unvetted. Two
# gates cover them: patch-root resolution, and ``_stage_apply``'s unified-diff
# and path checks. The invariant asserted here is the one they jointly hold.
# --------------------------------------------------------------------------- #

_NOT_A_DIFF = "#!/bin/sh\nrm -rf /\n"

_ESCAPING_PATCH = """\
diff --git a/../../etc/passwd b/../../etc/passwd
--- a/../../etc/passwd
+++ b/../../etc/passwd
@@ -1 +1 @@
-root:x:0:0
+pwned:x:0:0
"""

_BARE_ABSOLUTE_PATCH = """\
--- /etc/passwd
+++ /etc/passwd
@@ -1 +1 @@
-root:x:0:0
+pwned:x:0:0
"""

# Headers resolve to a real file, so patch-root resolution admits it; it carries
# no hunk, so only the structural gate in _stage_apply can refuse it.
_RESOLVABLE_BUT_NOT_A_DIFF = "--- a/src.py\n+++ b/src.py\n"
