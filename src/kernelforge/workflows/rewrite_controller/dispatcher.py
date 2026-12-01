# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Dispatch one validated controller task to a named-kernel forge-loop."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from kernelforge.workflows.rewrite_controller.contracts import (
    TASK_STATUS_FAILED,
    TASK_STATUS_RUNNING,
    TASK_STATUS_SKIPPED,
    TASK_STATUS_SUCCEEDED,
    KernelRewriteTask,
)
from kernelforge.workflows.rewrite_controller.forge_runner import (
    ForgeLoopOutcome,
    build_forge_loop_invocation,
    run_forge_loop,
)
from kernelforge.workflows.rewrite_controller.paths import ControllerLayout
from kernelforge.workflows.rewrite_controller.publisher import PATCH_FILENAME
from kernelforge.workflows.rewrite_controller.recovery import RecoveryResult, recover_task_result
from kernelforge.workflows.rewrite_controller.state import TaskStateStore
from kernelforge.workflows.rewrite_controller.task import load_task
from kernelforge.workflows.rewrite_controller.worktree import (
    FORGE_LOOP_OUTPUT_DIRNAME,
    OperatorWorktree,
    WorktreeError,
    create_operator_worktree,
    operator_workspace,
    release_operator_worktree,
    stage_operator_driver,
)

log = logging.getLogger(__name__)

#: Where forge-loop's task preparer writes its per-attempt record, relative to
#: the workspace it prepares.
_PREPARATION_AUDIT_DIRNAME = "task_preparation"


@dataclass(frozen=True)
class SingleTaskResult:
    """Outcome of one controller task dispatch."""

    task: KernelRewriteTask | None
    worktree: OperatorWorktree | None
    forge_outcome: ForgeLoopOutcome | None
    patch_path: Path | None
    status: str
    reason: str = ""


def _persist_forge_loop_output(task_dir: Path, outcome: ForgeLoopOutcome) -> None:
    """Keep one forge-loop's console output beside its result."""
    for name, text in (("forge-loop.stdout.log", outcome.stdout), ("forge-loop.stderr.log", outcome.stderr)):
        if not (text or "").strip():
            continue
        try:
            (Path(task_dir) / name).write_text(text, encoding="utf-8")
        except OSError:
            log.warning("could not persist %s for %s", name, task_dir, exc_info=True)


def _failure_detail(outcome: ForgeLoopOutcome) -> str:
    if outcome.timed_out:
        return "forge-loop timed out"
    if outcome.returncode != 0:
        detail = (outcome.stderr or outcome.stdout).strip()
        return f"forge-loop exited {outcome.returncode}: {detail[-1000:]}"
    if outcome.result is None:
        return "forge-loop emitted no structured result"
    if not outcome.best_commit:
        return "forge-loop produced no best commit"
    return "forge-loop produced no validated improvement"


#: What ``_visible_gpu_count`` returns when nothing could answer. Distinct from
#: zero, which is itself an answer: an empty device mask says this dispatch has
#: no GPU, and refusing a task for that is right, while refusing one because
#: the count could not be read would ground every task on such a host.
GPU_COUNT_UNKNOWN = -1


def _visible_gpu_count() -> int:
    """How many GPUs this dispatch can give a task, or ``GPU_COUNT_UNKNOWN``.

    The masking variables come first because they are what really bounds the
    child, and reading them costs nothing. ``torch`` is the fallback rather than
    the first answer: importing it here is seconds of work the single-rank path
    should not pay.
    """
    for variable in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        raw = os.environ.get(variable)
        if raw is None:
            continue
        # An empty mask is an answer -- no GPU at all -- so it is returned as
        # zero rather than folded into "could not tell".
        return len([item for item in raw.split(",") if item.strip()])
    try:
        import torch

        return int(torch.cuda.device_count())
    except (ImportError, OSError, RuntimeError):
        return GPU_COUNT_UNKNOWN


def _insufficient_gpus(task: KernelRewriteTask) -> str:
    """Why this machine cannot run the task's ranks, or "" when it can.

    Silence when the count cannot be established: refusing on an answer nobody
    gave would ground every task on a host this cannot read.

    ``dist_harness`` refuses the same shortage at launch, and this check is kept
    anyway because the two say different things. A task whose ranks exceed the
    machine is sound; the machine is wrong. Asked here, before a campaign opens,
    the answer is a skip that leaves the task for a host that can run it. Left to
    the harness, it is a driver that exits non-zero, which is a failed campaign
    against a task that deserved none -- after preparation has already spent
    most of its budget.
    """
    if task.world_size <= 1:
        return ""
    visible = _visible_gpu_count()
    if visible == GPU_COUNT_UNKNOWN or visible >= task.world_size:
        return ""
    return f"task declares {task.world_size} ranks but only {visible} GPU(s) are visible to this dispatch"


def _keep_preparation_audit(
    layout: ControllerLayout,
    task: KernelRewriteTask,
    worktree: OperatorWorktree | None,
) -> None:
    """Save the driver-preparation record before the workspace goes away.

    Preparation is where a task whose driver does not yet conform either
    becomes runnable or stops. Its record is the only account of which of those
    happened and why, and it is written inside the workspace, which the release
    below deletes. Best-effort: losing the copy must not turn a dispatch that
    otherwise succeeded into a failure.
    """
    if worktree is None:
        return
    source = worktree.workspace / FORGE_LOOP_OUTPUT_DIRNAME / _PREPARATION_AUDIT_DIRNAME
    if not source.is_dir():
        return
    destination = layout.preparation_audit_dir(task.operator_id)
    try:
        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
    except OSError as error:
        log.warning("could not keep the preparation audit for %s: %s", task.operator_id, error)


def _skipped_result(task: KernelRewriteTask | None, reason: str) -> SingleTaskResult:
    """A dispatch that stopped before any worktree was created."""
    return SingleTaskResult(
        task=task,
        worktree=None,
        forge_outcome=None,
        patch_path=None,
        status=TASK_STATUS_SKIPPED,
        reason=reason,
    )


def _failed_result(
    task: KernelRewriteTask,
    worktree: OperatorWorktree | None,
    outcome: ForgeLoopOutcome | None,
    reason: str,
) -> SingleTaskResult:
    """A dispatch that ran and published nothing."""
    return SingleTaskResult(
        task=task,
        worktree=worktree,
        forge_outcome=outcome,
        patch_path=None,
        status=TASK_STATUS_FAILED,
        reason=reason,
    )


def _settled_result(
    task: KernelRewriteTask,
    worktree: OperatorWorktree,
    outcome: ForgeLoopOutcome,
    recovered: RecoveryResult,
    state_store: TaskStateStore,
) -> SingleTaskResult:
    """Record the finished forge-loop as succeeded when a result was published, else as failed."""
    if recovered.patch_dir is not None:
        patch_path = recovered.patch_dir / PATCH_FILENAME
        state_store.transition(
            TASK_STATUS_SUCCEEDED,
            reason=(
                "published from forge-loop checkpoint" if outcome.timed_out else "published from completed forge-loop"
            ),
            result_patch_dir=str(recovered.patch_dir),
        )
        return SingleTaskResult(
            task=task,
            worktree=worktree,
            forge_outcome=outcome,
            patch_path=patch_path,
            status=TASK_STATUS_SUCCEEDED,
        )
    forge_failure = _failure_detail(outcome)
    reason = (
        forge_failure
        if outcome.timed_out or outcome.returncode != 0 or outcome.result is None
        else recovered.reason or forge_failure
    )
    state_store.transition(TASK_STATUS_FAILED, reason=reason)
    return _failed_result(task, worktree, outcome, reason)


def dispatch_single_task(
    task_dir: str | Path,
    *,
    layout: ControllerLayout,
    deadline_unix: float,
    expected_base_commit: str | None = None,
) -> SingleTaskResult:
    """Validate and run one task without affecting sibling task failures."""
    task_path = Path(task_dir).expanduser().resolve()
    parsed = load_task(
        task_path,
        expected_base_commit=expected_base_commit,
        record_state=True,
    )
    if parsed.task is None:
        return _skipped_result(None, parsed.reason)

    task = parsed.task
    state_store = TaskStateStore(task_path)
    # Before the worktree, so a task this host cannot run never takes the lock
    # on a repository another one could have borrowed.
    starved = _insufficient_gpus(task)
    if starved:
        state_store.transition(TASK_STATUS_SKIPPED, reason=starved)
        return _skipped_result(task, starved)
    state_store.transition(
        TASK_STATUS_RUNNING,
        workspace_dir=str(operator_workspace(task, layout)),
    )
    worktree: OperatorWorktree | None = None
    outcome: ForgeLoopOutcome | None = None
    try:
        worktree = create_operator_worktree(task, layout)
        invocation = build_forge_loop_invocation(
            task,
            task_dir=task_path,
            worktree=worktree,
            deadline_unix=deadline_unix,
            driver=stage_operator_driver(task, task_path, worktree),
        )
        outcome = run_forge_loop(
            invocation,
            on_checkpoint=lambda: recover_task_result(
                layout,
                task_path,
                update_state=False,
            ),
        )
        _persist_forge_loop_output(task_path, outcome)
        recovered = recover_task_result(layout, task_path, update_state=False)
        return _settled_result(task, worktree, outcome, recovered, state_store)
    except (WorktreeError, subprocess.SubprocessError, OSError, ValueError) as error:
        log.warning("single-task dispatch failed for %s: %s", task_path, error, exc_info=True)
        reason = f"single-task dispatch failed: {error}"
        state_store.transition(TASK_STATUS_FAILED, reason=reason)
        return _failed_result(task, worktree, outcome, reason)
    except Exception as error:  # the task ends failed rather than left running, then the error reaches the controller
        log.exception("single-task dispatch of %s raised", task_path)
        state_store.transition(
            TASK_STATUS_FAILED, reason=f"single-task dispatch raised: {type(error).__name__}: {error}"
        )
        raise
    finally:
        # The controller's closing sweep cannot stand in for this one. It runs
        # after every task's release, and a borrowed repository has by then given
        # its campaign branch back -- so the best commit a patch would be
        # exported from is already unreachable. This is the last moment the tree
        # and the branch still exist, so a recovery that failed for a passing
        # reason gets one more attempt here. Publication is idempotent.
        try:
            if worktree is not None and worktree.inplace:
                try:
                    recover_task_result(layout, task_path, update_state=False)
                except (subprocess.SubprocessError, OSError):
                    log.warning(
                        "last-chance recovery of %s failed; the tree is released either way", task_path, exc_info=True
                    )
        finally:
            # After that, never before: the patch is what the campaign was for, and
            # this returns the tree the patch was built in. A private checkout is
            # left standing instead, because the closing sweep does read those.
            _keep_preparation_audit(layout, task, worktree)
            release_operator_worktree(worktree)


__all__ = [
    "SingleTaskResult",
    "dispatch_single_task",
]
