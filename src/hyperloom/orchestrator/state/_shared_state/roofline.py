# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``_RooflineStateMixin`` — trace-analyze and roofline-snapshot recording for :class:`..shared_state.SharedState`."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from hyperloom_common.coerce import to_int
from hyperloom_common.timeutil import now_iso

log = logging.getLogger(__name__)


def first_positive_tput(d: Any) -> float:
    """Return the first positive ``tput``/``output_throughput`` from a dict."""
    src = d if isinstance(d, dict) else {}
    for key in ("tput", "output_throughput"):
        val = src.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    return 0.0


# How many hot kernels ``record_trace_analyze`` keeps in the trace summary (matches the ``*_top15`` field names).
_TRACE_HOT_KERNEL_TOP_N = 15


def _saturation_delta(sat: dict[str, Any], prev_sat: dict[str, Any], key: str) -> float | None:
    current, previous = sat.get(key), prev_sat.get(key)
    if current is None or previous is None:
        return None
    return round(float(current) - float(previous), 2)


def _hot_kernel_row(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "kernel_id": entry.get("kernel_id"),
        "name": entry.get("name"),
        "kernel_name": entry.get("kernel_name") or "",
        "module": entry.get("module") or "",
        "op": entry.get("op") or "",
        "phase": entry.get("phase") or "",
        "kernel_category": entry.get("kernel_category") or "",
        "gpu_pct": entry.get("gpu_pct"),
        "call_count": entry.get("call_count"),
        "duration_us": entry.get("duration_us"),
        "shapes": [
            " x ".join(map(str, item.get("inputs") or []))
            for item in entry.get("input_shapes") or []
            if isinstance(item, dict)
        ],
        "bound_type": entry.get("bound_type") or "",
        "arithmetic_intensity": entry.get("flops_per_byte"),
        "flops_per_byte": entry.get("flops_per_byte"),
        "efficiency_percent": entry.get("efficiency_percent"),
        "source_file": entry.get("source_file") or "",
        "reusable_native_kernel": bool(entry.get("reusable_native_kernel")),
    }


# roofline_snapshots history cap (record_trace_analyze).
_ROOFLINE_SNAPSHOTS_CAP = 50


class _RooflineStateMixin:
    def _resolve_baseline_achieved_tput(self) -> float:
        """Baseline throughput for a baseline-arm roofline snapshot."""
        if isinstance(self.baseline_tput, (int, float)) and self.baseline_tput > 0:
            return float(self.baseline_tput)
        return first_positive_tput(self.last_baseline)

    def _resolve_current_best_achieved_tput(self) -> float:
        """Optimized-arm throughput for a current_best roofline snapshot."""
        return first_positive_tput(self.current_best)

    def _roofline_throughput_unit(self) -> str:
        """Return the throughput unit for roofline snapshots of this workload."""
        from hyperloom.inference_optimizer import framework_registry

        framework = str(getattr(self, "framework", "") or "").strip().lower()
        return framework_registry.throughput_unit(framework)

    def record_trace_analyze(
        self,
        payload: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        """Write ``last_trace_analyze`` (single writer); ``roofline_snapshot_id`` increments from the previous nested value, restarting from 1 when the cache was cleared."""
        if not isinstance(result, dict):
            return
        summary, reusable_ids = self._build_hot_kernel_summaries(result)
        warning_rows = result.get("trace_health_warnings")
        warning_rows = warning_rows if isinstance(warning_rows, list) else []
        # Monotonic snapshot counter: read previous value + 1.
        recorded = self.last_trace_analyze if isinstance(self.last_trace_analyze, dict) else {}
        analysis_md_path = str(result.get("trace_report_path") or "")
        self.last_trace_analyze = {
            "trace_input": str(payload.get("trace_input") or ""),
            "steady_state_trace": str(result.get("steady_state_trace") or ""),
            "candidates_path": str(result.get("candidates_path") or ""),
            "kernel_roofline_path": str(result.get("kernel_roofline_path") or ""),
            "hot_kernels_top15": summary,
            "reusable_native_kernel_ids": reusable_ids,
            "trace_health_warnings": [dict(e) for e in warning_rows if isinstance(e, dict) and e.get("code")],
            "analysis_md_path": analysis_md_path,
            # The path can outlive its file; this is whether the report held anything when this roofline was recorded.
            "has_analysis_md": os.path.isfile(analysis_md_path) and os.path.getsize(analysis_md_path) > 0,
            "roofline_snapshot_id": to_int(recorded.get("roofline_snapshot_id"), 0) + 1,
            "roofline_baseline_gain_at_snapshot": float(self.cumulative_gain_validated),
            "ts": now_iso(),
        }

        self._append_roofline_snapshot_history(payload)

    def _build_hot_kernel_summaries(
        self,
        result: dict[str, Any],
    ) -> "tuple[list[dict[str, Any]], list[str]]":
        """Build ``(summary, reusable_ids)`` from the top-N hot kernels."""
        hot = result.get("hot_kernels")
        summary: list[dict[str, Any]] = []
        reusable_ids: list[str] = []
        for entry in hot[:_TRACE_HOT_KERNEL_TOP_N] if isinstance(hot, list) else []:
            if not isinstance(entry, dict):
                continue
            row = _hot_kernel_row(entry)
            summary.append(row)
            if row["reusable_native_kernel"] and row["kernel_id"]:
                reusable_ids.append(str(row["kernel_id"]))
        return summary, reusable_ids

    def _append_roofline_snapshot_history(self, payload: dict[str, Any]) -> None:
        """Append a compact roofline snapshot of ``last_trace_analyze`` for report-side comparison.

        Runs after the canonical write above, so a failure here cannot undo it.
        """
        from hyperloom.inference_optimizer.roofline_ceiling import compute_roofline_breakdown_from_state
        from hyperloom.inference_optimizer.roofline_snapshot import (
            RooflineReading,
            attach_perfmodel_breakdown,
            build_roofline_snapshot,
        )
        from hyperloom.orchestrator.trace_analysis.hl_trace.digest import workload_summary

        latest = self.last_trace_analyze
        snapshot_id = latest["roofline_snapshot_id"]
        analysis_md_path = str(latest["analysis_md_path"])
        kernel_roofline_path = str(latest["kernel_roofline_path"])
        # Resolve which arm this snapshot measures first so the ceiling is anchored to the same arm as achieved.
        forced_arm = str((payload or {}).get("roofline_arm") or "").strip()
        # Unknown arm values fall through to current_best inference; warn.
        if forced_arm and forced_arm not in ("baseline", "current_best"):
            log.warning(
                "record_trace_analyze: ignoring unknown roofline_arm=%r; falling back to current_best inference",
                forced_arm,
            )
            forced_arm = ""
        cb_tput = self.current_best.get("tput")
        snapshot_arm = forced_arm or ("current_best" if first_positive_tput({"tput": cb_tput}) else "baseline")
        achieved_tput = (
            self._resolve_current_best_achieved_tput()
            if snapshot_arm == "current_best"
            else self._resolve_baseline_achieved_tput()
        )
        fw = str(getattr(self, "framework", "") or "")
        history_entry = build_roofline_snapshot(
            snapshot_id=snapshot_id,
            ts=latest["ts"],
            workload=workload_summary(Path(analysis_md_path)) if analysis_md_path else None,
            reading=RooflineReading(
                # Primary decode ceiling plus memory/compute sides (PerfModel bottom-up).
                ceiling=compute_roofline_breakdown_from_state(self, arm=snapshot_arm),
                achieved_tok_per_sec=achieved_tput,
                throughput_unit=self._roofline_throughput_unit(),
            ),
            framework=fw,
        )
        # Per-op PerfModel breakdown for dashboard visualization (serving runs only).
        attach_perfmodel_breakdown(history_entry, self, arm=snapshot_arm)
        history_entry["trace_input"] = str(latest["trace_input"])
        history_entry["macro_cycle"] = int(getattr(self, "macro_cycle", 0) or 0)
        history_entry["analysis_md_path"] = analysis_md_path
        # Sidecar artifact pointer for per-kernel roofline data.
        history_entry["kernel_roofline_path"] = kernel_roofline_path
        if not isinstance(self.roofline_snapshots, list):
            self.roofline_snapshots = []
        self.roofline_snapshots.append(history_entry)
        self._record_bottleneck_saturation(history_entry, snapshot_id)
        # R3: retire the pending switch once the top bottleneck has drifted.
        self.maybe_clear_bottleneck_switch_on_drift(
            str(history_entry.get("top_bottleneck") or ""),
        )
        if len(self.roofline_snapshots) > _ROOFLINE_SNAPSHOTS_CAP:
            # Always keep snapshot #1 as the report's baseline anchor.
            base = self.roofline_snapshots[0]
            tail = self.roofline_snapshots[-(_ROOFLINE_SNAPSHOTS_CAP - 1) :]
            self.roofline_snapshots = [base, *tail]

    def _record_bottleneck_saturation(self, history_entry: dict[str, Any], snapshot_id: Any) -> None:
        """Stamp the saturation of this snapshot's dominant direction and how it shifted since the previous cycle."""
        from hyperloom.inference_optimizer.roofline_snapshot import direction_saturation

        sat = direction_saturation(history_entry)
        hint = sat.get("domain_hint") if isinstance(sat.get("domain_hint"), dict) else {}
        domain_key = str(hint.get("domain") or sat.get("direction") or "unknown")
        latest_cycle = int(history_entry.get("macro_cycle") or 0)
        prev_cycle_snapshot: dict[str, Any] = {}
        for prev in reversed(self.roofline_snapshots[:-1]):
            if int(prev.get("macro_cycle") or 0) < latest_cycle:
                prev_cycle_snapshot = prev
                break
        if not prev_cycle_snapshot and len(self.roofline_snapshots) >= 2:
            prev_cycle_snapshot = self.roofline_snapshots[-2]
        prev_sat = direction_saturation(prev_cycle_snapshot) if prev_cycle_snapshot else {}
        if not isinstance(self.saturated_directions, dict):
            self.saturated_directions = {}
        self.saturated_directions[domain_key] = {
            **sat,
            "domain": domain_key,
            "tag": str(hint.get("tag") or ""),
            "macro_cycle": latest_cycle,
            "snapshot_id": snapshot_id,
            "top_bottleneck": history_entry.get("top_bottleneck"),
        }
        self.bottleneck_shift = {
            "from": prev_sat.get("direction", ""),
            "to": sat.get("direction", ""),
            "prev_cycle": prev_cycle_snapshot.get("macro_cycle"),
            "cycle": latest_cycle,
            "within_delta": _saturation_delta(sat, prev_sat, "within_pct"),
            "gap_delta": _saturation_delta(sat, prev_sat, "gap_pct"),
            "bound_kind_changed": (
                bool(prev_sat) and str(prev_sat.get("bound_kind") or "") != str(sat.get("bound_kind") or "")
            ),
            "current": sat,
            "previous": prev_sat,
        }

    def current_top_bottleneck(self) -> str:
        """Return the latest roofline snapshot's ``top_bottleneck`` (\"\" when none)."""
        snaps = self.roofline_snapshots if isinstance(self.roofline_snapshots, list) else []
        if not snaps:
            return ""
        latest = snaps[-1]
        if isinstance(latest, dict):
            return str(latest.get("top_bottleneck") or "")
        return ""

    def current_within_roofline_pct(self) -> float | None:
        """Return the latest snapshot's achieved share of its roofline ceiling."""
        snaps = self.roofline_snapshots if isinstance(self.roofline_snapshots, list) else []
        if not snaps:
            return None
        latest = snaps[-1]
        if not isinstance(latest, dict):
            return None
        value = latest.get("within_roofline_pct")
        if not isinstance(value, (int, float)):
            return None
        return float(value)

    def mark_bottleneck_switch(self, prev_bottleneck: str = "") -> None:
        """Flag that the next macro-cycle should redirect off ``prev_bottleneck`` (R3)."""
        self.pending_bottleneck_switch = True
        pb = (prev_bottleneck or "").strip() or self.current_top_bottleneck()
        if pb:
            self.last_cycle_bottleneck = pb

    def clear_bottleneck_switch(self) -> None:
        """Clear the pending bottleneck-switch handoff (R3)."""
        self.pending_bottleneck_switch = False
        self.last_cycle_bottleneck = ""

    def maybe_clear_bottleneck_switch_on_drift(self, new_top_bottleneck: str) -> bool:
        """Retire a pending switch once the live top bottleneck has drifted (R3)."""
        if not bool(getattr(self, "pending_bottleneck_switch", False)):
            return False
        nt = (new_top_bottleneck or "").strip()
        if nt and nt != (self.last_cycle_bottleneck or ""):
            self.clear_bottleneck_switch()
            return True
        return False

    @property
    def roofline_snapshot_id(self) -> int:
        """Counter of the newest roofline snapshot, or 0 before the first one."""
        raw = (self.last_trace_analyze or {}).get("roofline_snapshot_id")
        return int(raw) if isinstance(raw, int) else 0
