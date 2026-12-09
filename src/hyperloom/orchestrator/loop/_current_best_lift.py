# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Lifting a measured winner into ``current_best``, and the stack entry it leaves behind."""

from __future__ import annotations

import logging
import shlex
import uuid
from datetime import datetime, timezone
from typing import Any, Mapping, NamedTuple, Sequence

from hyperloom_common.coerce import to_str_list
from hyperloom.inference_optimizer.grid_server_args import (
    compose_server_args,
    dedupe_extra_server_args,
    merge_cumulative_extra_server_args,
    strip_benchmark_harness_flags,
)
from hyperloom.inference_optimizer.pinned_change import LaunchChange, pin_break
from hyperloom.inference_optimizer.session.optimization_journal import classify_change_kind, operation_kind_for
from hyperloom.orchestrator.lever import lever_kind_for_task
from inference_suite.contracts import FailedStep
from inference_suite.frameworks import Framework

from ..launch_controls import LAUNCH_CONTROL_KEYS, kept_launch_controls
from ..measurement.runtime_findings import KEEP_REASON_CORRECTNESS_FIX
from ..source_snapshot import report_missing_source_snapshot
from ..state.shared_state import resolve_graded_comparison
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hyperloom.common.perf_metric import GradedComparison

log = logging.getLogger(__name__)


class _LiftRequest(NamedTuple):
    task_kind: str
    tput: float
    variant: dict[str, Any]
    gap_canonical_id: str
    entry_extra: Mapping[str, Any]


class _ResolvedLaunch(NamedTuple):
    variant_name: Any
    candidate_args: str
    full_args: str
    overlay: str
    #: The winner's args stand in for the previous best's (``args_mode=replace``) rather than stacking on them.
    replaces: bool


_APPEND, _REPLACE = "append", "replace"
_REMOVE_ARGS, _UNSET_ENVS, _ARGS_MODE = LAUNCH_CONTROL_KEYS


def _args_mode(record: Mapping[str, Any]) -> str:
    return str(record.get(_ARGS_MODE) or _APPEND).strip().lower()


def _replaces(agentx: bool, previous: Mapping[str, Any], bv: Mapping[str, Any]) -> bool:
    """Whether the winner ``bv`` persists as a replace snapshot, by the rule its explore or integrate round applied."""
    from ..actions.executors._proposal_identity import keeps_effective_args

    removals, unsets = to_str_list(bv.get(_REMOVE_ARGS)), to_str_list(bv.get(_UNSET_ENVS))
    if _args_mode(bv) == _REPLACE:
        return True
    return bool(removals or unsets) and keeps_effective_args(
        agentx, _args_mode(previous), _args_mode(bv), removals, unsets
    )


def _stacked_args(previous_args: str, candidate_args: str, full_args: str, removals: list[str]) -> str:
    """The previous best's args with the winner stacked on: what it removes goes, then what it asserts is laid on.

    A winner that removes a flag an earlier KEEP accepted is measured without it, so the previous args must not put
    it back; a flag the winner removes and then asserts again keeps the winner's value.
    """
    if removals:
        return dedupe_extra_server_args(
            compose_server_args(inherited_args=previous_args, variant_extra_args=candidate_args, remove_args=removals)
        )
    return merge_cumulative_extra_server_args(previous_args, candidate_args, full_args)


def _stacked_controls(previous: Mapping[str, Any], bv: Mapping[str, Any]) -> dict[str, Any]:
    """The launch controls of a winner stacked on the previous best: both bests' removals and unsets, in order.

    Explore hands the lift the removals its stack accumulated, integrate only its own round's, so the lift carries the
    previous best's itself. One the winner reasserts is pruned afterwards, against the composed args and envs.
    """

    def _both(key: str) -> list[str]:
        return list(dict.fromkeys([*to_str_list(previous.get(key)), *to_str_list(bv.get(key))]))

    return {_REMOVE_ARGS: _both(_REMOVE_ARGS), _UNSET_ENVS: _both(_UNSET_ENVS), _ARGS_MODE: previous.get(_ARGS_MODE)}


def _resolved_launch(
    previous: Mapping[str, Any], bv: Mapping[str, Any], *, agentx: bool, pinned: Sequence[str]
) -> _ResolvedLaunch:
    """The launch keeping ``bv`` leaves; ``pinned`` is the session's pinned argv, whose flags are kept even when they
    are harness flags."""
    candidate_args = strip_benchmark_harness_flags(
        bv.get("candidate_extra_server_args") or bv.get("extra_server_args"), pinned
    )
    full_args = strip_benchmark_harness_flags(bv.get("extra_server_args"), pinned)
    replaces = _replaces(agentx, previous, bv)
    if replaces:
        full_args = dedupe_extra_server_args(full_args)
    else:
        full_args = _stacked_args(
            strip_benchmark_harness_flags(previous.get("extra_server_args"), pinned),
            candidate_args,
            full_args,
            to_str_list(bv.get(_REMOVE_ARGS)),
        )
    return _ResolvedLaunch(
        variant_name=bv.get("name"),
        candidate_args=candidate_args,
        full_args=full_args,
        overlay=str(bv.get("final_overlay") or "").strip() or str(previous.get("final_overlay") or "").strip(),
        replaces=replaces,
    )


def _kept_args(launch: _ResolvedLaunch) -> dict[str, str]:
    """The server args a stack entry keeps for ``launch``: its own change beside the launch it leaves."""
    return {"candidate_extra_server_args": launch.candidate_args, "extra_server_args": launch.full_args}


def _graded_source(measurement: Mapping[str, Any], output_tput: float) -> dict[str, Any]:
    """*measurement* with the caller's resolved output throughput stamped in.

    A winner record does not always carry its own throughput, so grading must
    not read back out what the caller already resolved.
    """
    return {**measurement, "output_throughput": float(output_tput)}


def _already_stacked(stack: list[Any], request: _LiftRequest, variant_name: Any) -> bool:
    rows = [row for row in stack if isinstance(row, dict)]
    applied = {(str(row.get("action")), str(row.get("variant_name"))) for row in rows}
    if (request.task_kind, str(variant_name or "")) in applied:
        return True
    fingerprint = str(request.variant.get("fingerprint") or "")
    return bool(fingerprint) and any(fingerprint == str(row.get("fingerprint") or "") for row in rows)


def _variant_fingerprint(bv: Mapping[str, Any], candidate_args: str, full_args: str) -> str:
    recorded = str(bv.get("fingerprint") or "").strip()
    if recorded:
        return recorded
    from hyperloom.inference_optimizer.canonical_fingerprint import canonical_fingerprint

    return canonical_fingerprint(
        candidate_args or full_args,
        dict(bv.get("extra_envs") or {}),
        remove_args=bv.get("remove_args"),
        unset_envs=bv.get("unset_envs"),
        args_mode=str(bv.get("args_mode") or _APPEND),
    )


def _variant_attribution(bv: Mapping[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    # Authored-kernel names separate a config gain from a gain measured with a
    # kernel loaded. Absent on every flags-only variant.
    kernels = [str(name).strip() for name in (bv.get("accepted_kernels") or []) if str(name).strip()]
    if kernels:
        fields["accepted_kernels"] = kernels
    for key in ("baseline_enablement", "attribution_eligible", "recipe_publishable", "framework_agent_authoring"):
        if key in bv:
            fields[key] = bool(bv.get(key))
    for key in ("domain", "gap_layer", "keep_reason", "resolves_finding"):
        if bv.get(key):
            fields[key] = str(bv.get(key))
    provenance = str(bv.get("provenance") or "").strip()
    if provenance:
        fields["provenance"] = provenance
    if bv.get("task_id"):
        fields["task_id"] = str(bv.get("task_id"))
    return fields


def _variant_launch_controls(bv: Mapping[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key in LAUNCH_CONTROL_KEYS:
        if bv.get(key):
            fields[key] = bv.get(key)
    recipe_delta = bv.get("recipe_delta")
    if isinstance(recipe_delta, Mapping):
        fields["recipe_delta"] = {
            "extra_server_args": str(recipe_delta.get("extra_server_args") or "").strip(),
            "extra_envs": dict(recipe_delta.get("extra_envs") or {}),
            "remove_args": to_str_list(recipe_delta.get("remove_args")),
            "unset_envs": to_str_list(recipe_delta.get("unset_envs")),
            "args_mode": _args_mode(recipe_delta),
        }
    if bv.get("effective_extra_server_args"):
        fields["effective_extra_server_args"] = dedupe_extra_server_args(
            strip_benchmark_harness_flags(bv.get("effective_extra_server_args"))
        )
    return fields


def _variant_source_layer(bv: Mapping[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key in ("source_snapshot", "source_manifest", "source_import_root", "framework_root", "base_sha"):
        value = bv.get(key)
        if value:
            fields[key] = str(value)
    # Copied unconditionally: False is the meaningful value that marks a
    # snapshot unusable, so truthiness must not drop it.
    if "source_snapshot_complete" in bv:
        fields["source_snapshot_complete"] = bool(bv["source_snapshot_complete"])
    target_files = [str(path) for path in (bv.get("target_files") or []) if str(path).strip()]
    if target_files:
        fields["target_files"] = target_files
    scope = str(bv.get("scope") or "").strip()
    if scope:
        fields["scope"] = scope
    if bv.get("source_layer_landed"):
        fields["source_layer_landed"] = True
    return fields


class CurrentBestLiftMixin:
    """Accepting a winner as the run's new current best."""

    def lift_to_current_best(
        self,
        task_kind: str,
        best_tput: float,
        bv: dict[str, Any],
        *,
        gap_canonical_id: str = "",
        entry_extra: Mapping[str, Any] | None = None,
    ) -> bool:
        """Accept prebaseline enablement config or lift an improving measured winner.

        The only writer of ``optimization_stack``, and the only config-KEEP
        writer of ``current_best`` (the baseline anchor is the other one). Also
        the only place a winner is merged onto the previous config instead of
        replacing it, so ``unset_envs`` and cumulative args stay correct across
        the whole stack.

        Args:
            task_kind: The action kind that produced the winner (stamped on the
                stack entry / current_best).
            best_tput: The winning variant's measured throughput.
            bv: The winning variant dict (args, envs, metrics, provenance).
            gap_canonical_id: When known, stamped onto the stack entry so
                provenance resolves by gap id rather than name.
            entry_extra: Per-action metadata for the stack entry only;
                ``current_best`` stays a pure config record.

        Returns:
            ``True`` when the configuration was accepted, ``False`` when a
            performance winner was not comparable or did not beat the anchor,
            or when keeping it would break a server flag the operator pinned.
        """
        cand_source = _graded_source(bv, best_tput)
        graded = (
            None
            if (
                task_kind == "integrate_patch"
                and float(self.shared_state.baseline_tput or 0.0) <= 0.0
                and bv.get("baseline_enablement") is True
                and bv.get("attribution_eligible") is False
            )
            else resolve_graded_comparison(self.shared_state, cand_source)
        )
        if graded is not None and self._refuses_graded_winner(task_kind, bv, graded):
            return False
        previous = self.shared_state.current_best
        launch = self._kept_launch(bv)
        broken = self._kept_pin_break(bv, launch)
        if broken is not None:
            reason = f"{FailedStep.PINNED_ARG_CHANGED.value}: {broken}"
            refusal = f"{task_kind} winner {launch.variant_name!r} not kept: {reason}"
            log.warning("current_best held: %s", refusal)
            return False
        request = _LiftRequest(
            task_kind=task_kind,
            tput=float(best_tput),
            variant=bv,
            gap_canonical_id=gap_canonical_id,
            entry_extra=entry_extra or {},
        )
        if launch.candidate_args or launch.variant_name:
            self._append_stack_entry(request, launch, graded)
        self._write_current_best(request, launch, cand_source, previous)
        return True

    def kept_pin_break(self, bv: Mapping[str, Any]) -> str | None:
        """Why lifting the winner ``bv`` would keep a launch that breaks a server flag the operator pinned; ``None``
        when the kept launch serves every pin, or the session pins nothing.

        Every round starts from what the lift keeps, so such a launch would have every later round refused. The lift
        refuses it; a KEEP replayed on resume, which no round composed under this leg's pins, asks first, to name the pin
        in the resume report.

        Raises:
            ValueError: When the session pins flags and the kept args start with a value.
        """
        return self._kept_pin_break(bv, self._kept_launch(bv))

    def _kept_launch(self, bv: Mapping[str, Any]) -> _ResolvedLaunch:
        from hyperloom.common.perf_metric import agentx_active

        return _resolved_launch(
            self.shared_state.current_best,
            bv,
            agentx=agentx_active(benchmark_mode=self.shared_state.benchmark_mode),
            pinned=shlex.split(self.shared_state.operator_pinned_args),
        )

    def _kept_pin_break(self, bv: Mapping[str, Any], launch: _ResolvedLaunch) -> str | None:
        """:meth:`kept_pin_break` of ``bv`` resolved as ``launch``, read as the stack entry the lift writes for it."""
        pins = self.shared_state.server_pins
        if not pins:
            return None
        change = LaunchChange.of_kept({**bv, **_kept_args(launch)})
        # The session's recorded context is the MAX_MODEL_LEN every round renders, whatever the shell exports.
        context = self.shared_state.max_model_len or None
        return pin_break(pins, Framework(self.shared_state.framework), change, context)

    def _refuses_graded_winner(self, task_kind: str, bv: Mapping[str, Any], graded: "GradedComparison") -> bool:
        from hyperloom.common.perf_metric import VERDICT_KEEP

        if not graded.comparable:
            log.info("current_best held: %s winner not comparable (%s)", task_kind, graded.degrade_reason)
            return True
        if graded.veto_reason:
            log.warning(
                "current_best held: %s winner refused by %s (%s)", task_kind, graded.vetoed_by, graded.veto_reason
            )
            return True
        correctness_fix = bv.get("keep_reason") == KEEP_REASON_CORRECTNESS_FIX
        if graded.graded_on_intvty and graded.verdict != VERDICT_KEEP and not correctness_fix:
            log.info(
                "current_best held: %s winner refused by %s, intvty %.1f->%.1f tput %.1f->%.1f",
                task_kind,
                graded.refused_by,
                graded.reference,
                graded.candidate,
                graded.tput_reference,
                graded.tput_candidate,
            )
            return True
        if graded.reference > 0 and graded.candidate <= graded.reference and not correctness_fix:
            log.info(
                "current_best held at %.1f %s: %s winner measured %.1f (no lift)",
                graded.reference,
                graded.objective,
                task_kind,
                graded.candidate,
            )
            return True
        return False

    def _append_stack_entry(
        self,
        request: _LiftRequest,
        launch: _ResolvedLaunch,
        graded: "GradedComparison | None",
    ) -> None:
        if _already_stacked(self.shared_state.optimization_stack, request, launch.variant_name):
            return
        stack_entry = self._stack_entry(request, launch)
        self.shared_state.optimization_stack.append(stack_entry)
        report_missing_source_snapshot(stack_entry, request.task_kind, launch.variant_name)
        # Mirror the append into gain_per_stack_entry so the two lists stay index-aligned.
        self.shared_state.append_stack_gain_entry(new_tput=request.tput)
        if graded is None:
            return
        # ``graded.reference`` is the anchor this winner had to beat, and this
        # call is the last moment it exists: the current_best write that follows
        # overwrites it.
        from hyperloom.common.perf_metric import baseline_on_axis
        from hyperloom.inference_optimizer.breakdown.recorder import stack_event

        stack_event.record_adoption(
            stack_index=len(self.shared_state.optimization_stack) - 1,
            entry=stack_entry,
            graded=graded,
            baseline_tput=baseline_on_axis(self.shared_state, graded.objective),
        )

    def _stack_entry(self, request: _LiftRequest, launch: _ResolvedLaunch) -> dict[str, Any]:
        bv = request.variant
        entry: dict[str, Any] = {
            "stack_entry_id": uuid.uuid4().hex,
            "action": request.task_kind,
            "variant_name": launch.variant_name,
            **_kept_args(launch),
            "candidate_extra_envs": dict(bv.get("candidate_extra_envs") or {}),
            "extra_envs": dict(bv.get("extra_envs") or {}),
            # Carry the promoting lane's accuracy verdict onto the stack so CLOSE
            # reads one place instead of reconstructing which lane promoted the
            # champion. ``None`` means "not gated".
            "accuracy": bv.get("accuracy"),
            "tput": request.tput,
            "workspace": bv.get("workspace"),
            "ts": datetime.now(timezone.utc).isoformat(),
            # Stable filter label for "what kind of optimization" (backend / param
            # / env), so the stack can be sliced like the timeline.
            "operation_kind": operation_kind_for(
                request.task_kind,
                classify_change_kind(
                    request.task_kind,
                    {"extra_server_args": launch.candidate_args, "extra_envs": dict(bv.get("extra_envs") or {})},
                ),
            ),
            **self._variant_authorship(request.task_kind, bv, launch.variant_name),
            **_variant_attribution(bv),
            **_variant_launch_controls(bv),
            **_variant_source_layer(bv),
        }
        fingerprint = _variant_fingerprint(bv, launch.candidate_args, launch.full_args)
        if fingerprint:
            entry["fingerprint"] = fingerprint
        if request.gap_canonical_id:
            entry["gap_canonical_id"] = request.gap_canonical_id
        if launch.overlay:
            entry["final_overlay"] = launch.overlay
        for key, value in request.entry_extra.items():
            if value not in (None, "", [], {}):
                entry[str(key)] = value
        return entry

    def _variant_authorship(self, task_kind: str, bv: Mapping[str, Any], variant_name: Any) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        source_phase = str(
            bv.get("source_phase") or (self.shared_state.phase if task_kind != "integrate_patch" else "") or ""
        ).strip()
        if source_phase:
            fields["source_phase"] = source_phase
        lever_kind = lever_kind_for_task(task_kind, bv)
        if lever_kind:
            fields["lever_kind"] = lever_kind
        else:
            log.warning(
                "lift: no lever_kind for a %s winner (variant=%s); the stack entry will report as unattributed",
                task_kind,
                variant_name,
            )
        return fields

    def _write_current_best(
        self,
        request: _LiftRequest,
        launch: _ResolvedLaunch,
        cand_source: Mapping[str, Any],
        previous: Mapping[str, Any],
    ) -> None:
        from hyperloom.common.perf_metric import constraint_fields, graded_axes_of

        bv = request.variant
        envs = dict(previous.get("extra_envs") or {})
        for key in to_str_list(bv.get(_UNSET_ENVS)):
            envs.pop(key, None)
        envs.update(dict(bv.get("extra_envs") or {}))
        current_best: dict[str, Any] = {
            "action": request.task_kind,
            "tput": request.tput,
            "variant_name": launch.variant_name,
            "extra_server_args": launch.full_args,
            "extra_envs": envs,
            "final_overlay": launch.overlay,
            "ttft_mean_ms": bv.get("ttft_mean_ms"),
            **constraint_fields(bv),
            "tpot_mean_ms": bv.get("tpot_mean_ms"),
            "workspace": bv.get("workspace"),
            # The axes of the measurement this KEEP was graded on. Without them
            # the next round's anchor has no snapshot, and the session degrades
            # to output grading permanently after the first KEEP.
            **graded_axes_of(cand_source),
        }
        current_best.update(
            kept_launch_controls(
                bv if launch.replaces else _stacked_controls(previous, bv),
                previous,
                extra_server_args=launch.full_args,
                extra_envs=envs,
            )
        )
        if bv.get("effective_extra_server_args"):
            current_best["effective_extra_server_args"] = dedupe_extra_server_args(
                strip_benchmark_harness_flags(bv.get("effective_extra_server_args"))
            )
        if launch.replaces and not current_best.get(_ARGS_MODE):
            current_best[_ARGS_MODE] = _REPLACE
        self.shared_state.current_best = current_best
        self.shared_state.working_recipe_generation = int(self.shared_state.working_recipe_generation or 0) + 1
        self._stamp_current_best_measurement(bv)
