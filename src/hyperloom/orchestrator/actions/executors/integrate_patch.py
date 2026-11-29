# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Apply specialist patches to live framework roots and KEEP or REVERT by benchmark."""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Any

from hyperloom.inference_optimizer.breakdown.stop_reasons import PATCH_RECOVERY_INCOMPLETE_STOP_REASON

from ...delivery.change import ChangeWindow, Unsettled
from hyperloom.rounds.grid.grid_base import DEFAULT_KEEP_THRESHOLD_PCT
from hyperloom.rounds.grid.grid_inputs import SessionDirField
from .integrate._integrate_apply import ApplyStageMixin
from ._integrate_attempt import IntegrateAttempt
from .integrate._integrate_bench import BenchStageMixin
from .integrate._integrate_build import BuildStageMixin
from .integrate._integrate_enablement_gate import EnablementGateMixin
from .integrate._integrate_perf_gate import PerfGateMixin
from .integrate._integrate_resolve import ResolveStageMixin
from .integrate._integrate_vocabulary import KEEP_STATUSES, RESULT_BENCHED, RESULT_FRAMEWORK_CHANGED, RESULT_GRADED
from hyperloom.rounds.candidate_builds import CandidateBuilds


log = logging.getLogger(__name__)


class IntegratePatchExecutor(
    ApplyStageMixin,
    BenchStageMixin,
    BuildStageMixin,
    EnablementGateMixin,
    PerfGateMixin,
    ResolveStageMixin,
):
    """ActionRunner for the ``integrate_patch`` action (PR-A4)."""

    session_dir = SessionDirField()

    def __init__(
        self,
        *,
        session_dir: Path | str | None = None,
        default_config_path: Path | str | None = None,
        keep_threshold_pct: float = DEFAULT_KEEP_THRESHOLD_PCT,
        native: CandidateBuilds | None = None,
    ):
        """Initialize the integrate-patch executor.

        Args:
            session_dir (Path | str | None): Session output directory;
                auto-resolved when ``None``.
            default_config_path (Path | str | None): Fallback benchmark
                config path, if any.
            keep_threshold_pct (float): Minimum gain to KEEP a patch.
                Defaults to :data:`DEFAULT_KEEP_THRESHOLD_PCT`.
            native (CandidateBuilds | None): The session's builds of its
                framework server, when it builds the server from source.
        """
        self.session_dir = session_dir
        self.default_config_path = Path(default_config_path) if default_config_path else None
        self.keep_threshold_pct = float(keep_threshold_pct)
        self.native = native

    async def __call__(self, ctx) -> dict[str, Any]:
        """Apply a specialist's patches/config changes and benchmark them."""
        params = dict(ctx.task.params or {})
        extra = getattr(ctx, "extra", None) or {}
        attempt = IntegrateAttempt(
            task_id=ctx.task.task_id,
            phase_deadline=extra.get("phase_deadline"),
            covered_step=bool(extra.get("covered_step")),
        )

        early = await self._stage_resolve(attempt, params, extra)
        if early is not None:
            return early

        # Every stage from here on leaves something behind and crosses awaits while
        # it is there: provisioning builds the attempt's runtime, and the apply and
        # the gate both write the framework tree with the operator's uncommitted
        # work set aside -- the apply stage writes a KB record on each of its
        # failure verdicts. So the guard spans them all: whichever stage was
        # running, the change window is undone, which takes the candidate back
        # out and gives the operator's work back, and the stop is re-raised
        # rather than graded.
        try:
            # The runtime is provisioned AFTER the Critic gate (in _stage_resolve)
            # and BEFORE any patch apply / setup replay.
            provision_early = await self._stage_provision_attempt_runtime(attempt, params, attempt.specialist_task_id)
            if provision_early is not None:
                return provision_early
            result = await self._stage_apply(attempt, params, extra)
            if result is None:
                result = await self._stage_build(attempt)
            if result is None:
                result = {RESULT_BENCHED: True, **await self._stage_gate(attempt, params)}
        except BaseException:
            try:
                self._finish_attempt(attempt, {"status": "cancelled"})
            except (OSError, AttributeError) as exc:
                log.error("integrate_patch: could not persist cancelled attempt recovery: %s", exc)
            raise
        return self._finish_attempt(attempt, result)

    def _finish_attempt(self, attempt: IntegrateAttempt, result: dict[str, Any]) -> dict[str, Any]:
        """Settle the attempt's change window exactly once before returning: accepted for a KEEP, undone otherwise."""
        kept = result.get("status") in KEEP_STATUSES
        unsettled = _accept_window(attempt.window) if kept else _undo_window(attempt.window)
        if attempt.merged_patches:
            result["patches_merged"] = attempt.merged_patches
        if attempt.native_build is not None:
            result["native_build"] = attempt.native_build.to_record()
        result[RESULT_FRAMEWORK_CHANGED] = attempt.changes_framework
        state = attempt.shared_state
        if state is not None:
            state.save(self.session_dir)
        if unsettled:
            if state is not None and hasattr(state, "set_stop_reason"):
                # Not environment_fault: the host is fine, the tree this attempt
                # patched is not, and the report for environment_fault tells the
                # operator to look at the install instead.
                state.set_stop_reason(PATCH_RECOVERY_INCOMPLETE_STOP_REASON)
                state.save(self.session_dir)
            return {
                **result,
                "status": "failed",
                "error_class": "integrate_restore_incomplete",
                "recovery_errors": unsettled,
                RESULT_GRADED: False,
            }
        if kept:
            self._accept_build(attempt)
        else:
            result["patches_reverted"] = [str(patch) for patch in attempt.applied]
            if attempt.applied_artifacts:
                result["artifacts_reverted"] = [row["rel_target"] for row in attempt.applied_artifacts]
            root = attempt.attempt_venv_root
            if root:
                self._gc_attempt_dir(Path(root).parent)
        return result


def _accept_window(window: ChangeWindow | None) -> list[str]:
    """Keep what the attempt wrote; why its window could not be accepted, the window then staying open."""
    if window is None:
        return []
    try:
        window.accept()
    except OSError as error:
        return [str(error)]
    return []


def _undo_window(window: ChangeWindow | None) -> list[str]:
    """Take back what the attempt wrote; what could not be restored, the window then staying open."""
    outcome = window.undo() if window is not None else None
    return list(outcome.errors) if isinstance(outcome, Unsettled) else []


__all__ = ["IntegratePatchExecutor"]
