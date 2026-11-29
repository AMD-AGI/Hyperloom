# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``_KernelTimelineMixin``: the KERNEL phase's timeline -- the recorder opened at entry and every row written to it.

Each lane writes its own shape into the one recorder (Controller rewrites, GEMM campaigns, fusion runs), so the rows a
cycle leaves behind are readable in the order the work happened rather than per lane. The recorder is closed with the
optimization stack the phase found and the one it left, because a row that says what was adopted is only useful
beside the stack depth it was adopted at.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hyperloom_common.coerce import first_str
from hyperloom.inference_optimizer.breakdown.recorder import tool_versions
from hyperloom.inference_optimizer.breakdown.recorder.kernel_records import (
    FusionRun,
    GemmTuningRun,
    KernelExit,
    KernelRewriteRun,
    LaneRunFields,
)
from ..actions.stop_attribution import stopped_by_the_run_class
from .kernel_gemm_tuning import _first_text

if TYPE_CHECKING:
    from .machine import Transition

log = logging.getLogger(__name__)


class _KernelTimelineMixin:
    """Record what the KERNEL phase did into the cycle's kernel timeline."""

    def timeline(self) -> Any:
        """The in-flight kernel timeline recorder, or ``None``."""
        return self._kernel_timeline_recorder

    def _open_kernel_timeline(self, *, route: str, route_reason: str, from_phase: str) -> None:
        """Open the kernel timeline event for this KERNEL entry."""
        from hyperloom.inference_optimizer.breakdown.recorder.kernel_event_recorder import make_kernel_recorder

        state = self.shared_state
        recorder = make_kernel_recorder(
            macro_cycle=int(state.macro_cycle or 0),
            route=route,
            route_reason=route_reason,
            resumed=str(from_phase or "") == "resume",
        )
        self._kernel_timeline_recorder = recorder
        if recorder is None:
            return
        state = self.shared_state
        stack = state.optimization_stack if isinstance(state.optimization_stack, list) else []
        self._kernel_stack_at_entry = [dict(item) for item in stack if isinstance(item, dict)]
        cached = state.last_trace_analyze or {}
        recorder.begin(
            stack_depth_in=state.cumulative_gain_validated_stack_len or None,
            tput_before=state.current_best.get("tput"),
            session_baseline_tput=state.baseline_tput or None,
            snapshot=cached,
            snapshot_staleness="absent" if not cached else "fresh",
        )
        self._record_kernel_discovered_from_cache(provenance="entry_snapshot")

    def _record_kernel_discovered_from_cache(self, *, provenance: str) -> None:
        """Record the profiling table the visit inherited or just produced."""
        recorder = self.timeline()
        if recorder is None:
            return
        cached = self.shared_state.last_trace_analyze or {}
        recorder.record_discovered_kernels(cached, provenance=provenance)

    def _record_kernel_rewrite_controller_timeline(self, result: dict[str, Any]) -> None:
        """Record settled Controller integrations as Forge kernel rewrites."""
        integration = result.get("integration")
        rows = integration.get("results") if isinstance(integration, dict) else None
        recorder = self.timeline()
        if recorder is None or not isinstance(rows, list):
            return
        cycle = int(result.get("macro_cycle") or self.shared_state.macro_cycle or 0)
        recorded_any = False
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            kernel_id = first_str(row.get("operator_id"))
            if not kernel_id:
                continue
            status = first_str(row.get("status"), "unknown").lower()
            if status == "kept":
                decision = "KEEP"
            elif status.startswith("reverted"):
                decision = "REVERT"
            elif status.startswith("skipped") or stopped_by_the_run_class(status):
                decision = "SKIPPED"
            else:
                decision = "FAILED"
            gain_pct = row.get("gain_pct")
            speedup = (
                1.0 + float(gain_pct) / 100.0
                if isinstance(gain_pct, (int, float)) and not isinstance(gain_pct, bool)
                else None
            )
            recorder.record_kernel_rewrite(
                KernelRewriteRun(
                    lane=LaneRunFields(
                        run_id=f"controller-c{cycle}-{index}",
                        status=status,
                        micro_decision=decision,
                        failure_reason=first_str(row.get("reason")),
                        # The integration status is this route's failure taxonomy
                        # (``reverted_apply_conflict``, ``skipped_dirty_worktree``),
                        # and an integration row carries no separate class.
                        error_class="" if status == "kept" else status,
                    ),
                    kernel_id=kernel_id,
                    kernel_name=kernel_id.split(":")[2] if len(kernel_id.split(":")) > 2 else "",
                    backends_tried=["forge"],
                    adopted_backend="forge" if decision == "KEEP" else "",
                    speedup=speedup or None,
                )
            )
            recorded_any = True
        if recorded_any:
            tool_versions.record_tool_version(self.session_dir, tool="forge")

    def _record_gemm_tuning_timeline(self, result: dict[str, Any]) -> None:
        """Record a settled GEMM campaign in the Forge lane -- one row per tuner that ran.

        A campaign can run several tuners (e.g. ``fmoe_ck`` and ``a4w4_blockscale``) in one cycle;
        each has its own status, shape coverage and failure. Collapsing them into one row joined
        `tuner` names with a comma and let one tuner's `failure_reason` land on a row whose
        `gain_pct` came from a different, successful tuner -- a row that read as both "complete"
        and "failed" at once. The campaign's own validated gain (``result["e2e_gain_pct"]``, set by
        ``_validate_gemm_tuning_e2e`` only after e2e validation of the winning candidate) is
        attached to the tuner whose artifact was actually applied (``tuned_file``); a tuner's own
        best micro speedup is never substituted for it, since a per-shape timing ratio is not the
        axis the KEEP verdict was graded on.
        """
        recorder = self.timeline()
        if recorder is None:
            return
        try:
            self._record_gemm_tuner_rows(recorder, result)
        except OSError:
            log.debug("kernel timeline: GEMM tuning record failed", exc_info=True)

    def _record_gemm_tuner_rows(self, recorder: Any, result: dict[str, Any]) -> None:
        """Write one timeline row per tuner the campaign ran, and the campaign's own tool version."""
        tuner_rows = [row for row in result.get("tuners_run") or [] if isinstance(row, dict)]
        shape_capture = result.get("shape_capture") or {}
        base_run_id = (
            _first_text(result, "task_id")
            or Path(_first_text(result, "workspace")).name
            or f"gemm-c{int(self.shared_state.macro_cycle or 0)}"
        )
        tuned_file = _first_text(result, "tuned_file", "config_path")
        # Without per-tuner rows the campaign itself is the one row. It names these facts the way the campaign
        # envelope does, so it enters the loop under the per-tuner names and every field keeps its own source.
        campaign_row = {
            "tuner": result.get("tuner"),
            "total_shapes": result.get("shapes_total", shape_capture.get("shape_count")),
            "improved_shapes": result.get("shapes_tuned"),
            "artifact": tuned_file,
            "elapsed_s": result.get("duration_sec"),
            "error": result.get("error"),
            "skip_reason": result.get("skip_reason"),
            "error_class": result.get("error_class"),
        }
        for row in tuner_rows or [campaign_row]:
            tuner_name = _first_text(row, "tuner")
            # The campaign's e2e-validated gain names the axis the KEEP was graded on; it
            # belongs on the tuner whose artifact was actually applied, not on every row
            # this cycle produced.
            artifact = _first_text(row, "artifact", "env_value")
            applied = not tuner_rows or artifact == tuned_file != ""
            recorder.record_gemm_tuning_run(
                GemmTuningRun(
                    lane=LaneRunFields(
                        run_id=f"{base_run_id}-{tuner_name}" if tuner_rows and tuner_name else base_run_id,
                        status=_first_text(row, "status", default=_first_text(result, "status", default="unknown")),
                        micro_decision=_first_text(result, "micro_decision", "decision"),
                        integrate_ref=_first_text(result, "integration_id"),
                        started_at=_first_text(result, "started_at"),
                        ended_at=_first_text(result, "ended_at", "ts"),
                        duration_sec=row.get("elapsed_s", result.get("duration_sec")),
                        error_class=_first_text(row, "error_class"),
                        failure_reason=_first_text(row, "error", "skip_reason", "error_class"),
                    ),
                    shapes_total=row.get("total_shapes", result.get("shapes_total", shape_capture.get("shape_count"))),
                    shapes_tuned=row.get("improved_shapes"),
                    config_path=artifact,
                    # _validate_gemm_tuning_e2e writes the validated gain to e2e_gain_pct, not
                    # gain_pct -- no producer on this path sets a bare "gain_pct" key.
                    gain_pct=result.get("e2e_gain_pct") if applied else None,
                    graded_objective=_first_text(result, "graded_objective") if applied else "",
                    tuner=tuner_name,
                )
            )
        backend = _first_text(result, "backend", "engine").lower()
        if backend:
            tool_versions.record_tool_version(self.session_dir, tool=backend)

    def _record_fusion_timeline(self, result: dict[str, Any]) -> None:
        """Record a settled fusion campaign in the Forge lane."""
        recorder = self.timeline()
        if recorder is None or not isinstance(result, dict):
            return
        recorder.record_fusion_run(
            FusionRun(
                lane=LaneRunFields(
                    run_id=first_str(result.get("fusion_run_id")),
                    status=first_str(result.get("status"), "unknown"),
                    micro_decision=first_str(result.get("micro_decision"), result.get("decision")),
                    integrate_ref=first_str(result.get("integration_id")),
                    started_at=first_str(result.get("started_at")),
                    ended_at=first_str(result.get("ended_at"), result.get("ts")),
                    duration_sec=result.get("duration_sec"),
                    error_class=first_str(result.get("error_class")),
                    failure_reason=first_str(result.get("error"), result.get("skip_reason"), result.get("error_class")),
                ),
                pattern=first_str(result.get("pattern"), result.get("fusion_pattern")),
                target_module=first_str(result.get("target_module"), result.get("kernel_name")),
                applied=bool(result.get("kept")),
                gain_pct=result.get("gain_pct"),
                patch_path=first_str(result.get("patch_path"), result.get("source_patch")),
            )
        )
        tool_versions.record_tool_version(self.session_dir, tool="forge")
        agent_backend = first_str(result.get("agent_backend")).lower()
        if agent_backend:
            tool_versions.record_tool_version(self.session_dir, tool=agent_backend)

    def close_kernel_timeline(self, tr: "Transition") -> None:
        """Close the kernel timeline event when the phase is left."""
        exit_reason = tr.reason
        recorder = self.timeline()
        if recorder is None:
            return
        self._kernel_timeline_recorder = None
        state = self.shared_state
        stack_before = getattr(self, "_kernel_stack_at_entry", None) or []
        stack_after = [dict(item) for item in (state.optimization_stack or []) if isinstance(item, dict)]
        if len(stack_after) >= len(stack_before):
            stack_added = stack_after[len(stack_before) :]
            stack_removed = []
        else:
            stack_added = [item for item in stack_after if item not in stack_before]
            stack_removed = [item for item in stack_before if item not in stack_after]
        recorder.finish(
            KernelExit(
                exit_reason=exit_reason,
                tput_after=state.current_best.get("tput"),
                cumulative_gain_validated_out=state.cumulative_gain_validated or None,
                stack_depth_out=state.cumulative_gain_validated_stack_len or None,
                stack_added=stack_added,
                stack_removed=stack_removed,
            )
        )
