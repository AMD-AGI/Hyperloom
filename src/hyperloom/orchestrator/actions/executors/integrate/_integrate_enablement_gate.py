# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The enablement gate: whether an applied switch is correct and what it keeps."""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ....bringup import (
    load_boot_observation,
    observation_summary,
    round_advanced,
    round_outcome_unchanged,
    verdict_of,
)
from ....bringup.persist import LoadedObservation
from ....enablement.recipe import keep_probe, keep_records
from ..framework_change import _framework_switch_manifest as _switch_manifest
from .._accuracy_gate import enablement_correctness
from .._integrate_attempt import IntegrateAttempt
from ._integrate_results import _PatchBench
from ..patching._nogit_patch import _is_git_tree
from ..patching._patch_git import _uncommitted_revert
from ..patching._patch_snapshot import _git_commit_kept, _patch_touched_paths
from ._integrate_vocabulary import FILTERED_BEFORE_BENCH_CLASS, RESULT_BENCHED
from ..patching._patch_sources import _read_patch_texts
from ..serving._server_argv import ConfigUnreadable
from ..workload._workload_envs import FrameworkScriptMismatchError
from ..benchmark_run.accuracy import accuracy_round_due

log = logging.getLogger(__name__)


def _attach_attempt_evidence(verdict: dict[str, Any], attempt: IntegrateAttempt) -> None:
    """Add to a verdict what the applied attempt holds and the gate itself cannot see."""
    if attempt.dropped_env_overrides:
        verdict["dropped_env_overrides"] = attempt.dropped_env_overrides


def _filtered_verdict(
    attempt: IntegrateAttempt, params: dict[str, Any], bench_result: dict[str, Any]
) -> dict[str, Any]:
    """The revert of a variant a pre-bench filter refused, carrying the refusal as its reason; it was never launched.

    An enablement round's revert says so, as every other enablement result does, so the lane takes it back.
    """
    refusal = str(bench_result.get("error") or "")
    verdict: dict[str, Any] = {
        "status": "reverted",
        "error_class": FILTERED_BEFORE_BENCH_CLASS,
        "error": refusal,
        "reason": refusal,
        "specialist_task_id": attempt.specialist_task_id,
        "patches_applied": [],
        "patches_reverted": [],
        "bench_result": bench_result,
        "workspace": str(attempt.output_root),
        RESULT_BENCHED: False,
    }
    if params.get("enablement"):
        verdict["enablement"] = True
    return verdict


def _inert_round_evidence(
    attempt: IntegrateAttempt,
    *,
    served: bool,
    before: LoadedObservation,
    after: LoadedObservation,
) -> dict[str, Any]:
    """The env names an inert round's diff reads that nothing armed for its boot.

    A round is inert only on the one outcome that shows its patch changed
    nothing the boot did: it never served, and the boot stopped at the wall the
    boot before it stopped at, with the same failure. A revert that served and
    failed minimal correctness, or that died at another wall, says nothing about
    whether the patched path was reached, so it carries no such lead and this
    answers ``{}``.

    One of the names may be a switch nothing turns on, so they ride along as a
    lead for the next round's mandate. A read is not proof of a gate (an opt-out
    switch, a write and a plain value read read the same), which is why this is
    evidence beside a boot that already happened and not a refusal.
    """
    if served or not round_outcome_unchanged(before.observation, after.observation):
        return {}
    armed = {*attempt.extra_envs_applied, *os.environ}
    names = _switch_manifest.unarmed_env_reads(_read_patch_texts(attempt.applied), armed=armed)
    return {"inert_round_env_reads": names} if names else {}


def _observation_evidence(half: str, loaded: LoadedObservation) -> dict[str, Any]:
    """The ``<half>_observation`` summary, path and degraded reason of one loaded boot observation."""
    return {
        f"{half}_observation": observation_summary(loaded.observation) if loaded.observation is not None else None,
        f"{half}_observation_path": loaded.path,
        f"{half}_observation_degraded": loaded.degraded,
    }


@dataclass(frozen=True)
class _EnablementGrade:
    """What the enablement gate read off one benched round."""

    bench_result: dict[str, Any]
    correctness_ok: bool | None
    run_reason: str
    served: bool
    before: LoadedObservation
    after: LoadedObservation
    evidence: dict[str, Any]


def _reverted_enablement_verdict(attempt: IntegrateAttempt, grade: _EnablementGrade) -> dict[str, Any]:
    """The verdict of a round whose boot neither runs nor reached a deeper wall."""
    return {
        "status": "reverted",
        "specialist_task_id": attempt.specialist_task_id,
        "patches_applied": [],
        "patches_reverted": [],
        "artifacts_reverted": [],
        "framework_root": str(attempt.framework_root or ""),
        "output_throughput": grade.bench_result.get("output_throughput"),
        "enablement": True,
        "runnable": False,
        "correctness_verified": grade.correctness_ok is True,
        "reason": f"enablement not runnable: {grade.run_reason}",
        "setup_commands_applied": attempt.setup_commands_applied,
        "bench_result": grade.bench_result,
        "workspace": str(attempt.output_root),
        **grade.evidence,
        # Only an inert round -- one whose boot stopped exactly where the
        # boot before it did -- hands the next mandate the env names its
        # diff read; every other revert leaves this out.
        **_inert_round_evidence(attempt, served=grade.served, before=grade.before, after=grade.after),
    }


def _advanced_enablement_verdict(attempt: IntegrateAttempt, grade: _EnablementGrade) -> dict[str, Any]:
    """The verdict of a round whose boot does not run yet but stopped at a deeper wall."""
    root_text = str(attempt.framework_root or "")
    bench_result = grade.bench_result
    after_loaded = grade.after
    # round_advanced is only true for a recorded after-observation.
    assert after_loaded.observation is not None
    wall = after_loaded.observation.stage_failed
    signature = verdict_of(after_loaded.observation).signature
    return {
        "status": "advanced",
        "specialist_task_id": attempt.specialist_task_id,
        "patches_applied": [str(patch) for patch in attempt.applied],
        "patches_reverted": [],
        "artifacts_applied": attempt.applied_artifacts,
        "extra_envs_applied": attempt.extra_envs_applied,
        "extra_server_args_applied": attempt.extra_server_args_applied,
        "framework_root": root_text,
        "output_throughput": bench_result.get("output_throughput"),
        "enablement": True,
        "advanced": True,
        "runnable": False,
        "correctness_verified": False,
        "reason": (
            f"enablement progressed: {grade.run_reason}; boot advanced "
            f"to a new gap ({wall.name if wall is not None else 'no wall recorded'})"
        ),
        "setup_commands_applied": attempt.setup_commands_applied,
        "after_signature": signature.to_dict(),
        "enablement_launch_log": str(bench_result.get("error") or ""),
        # The wall this round advanced to, for the next round's before half.
        "enablement_observation_path": after_loaded.path,
        "bench_result": bench_result,
        "workspace": str(attempt.output_root),
        **grade.evidence,
        **attempt.accepted_runtime_records(),
    }


class EnablementGateMixin:
    """Grade an applied enablement switch, commit what it keeps, and write the framework record the next session reads."""

    async def _stage_gate(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Bench + enablement/perf KEEP/REVERT gate.

        Runs _bench_patch, applies the appropriate gate, and returns the
        final integration result. Never returns None.
        """
        specialist_task_id = attempt.specialist_task_id
        output_root = attempt.output_root
        assert output_root is not None
        params = attempt.benchmark_params(params)

        # Bound both bench legs by the session wall-clock, as the sweep and explore
        # arms already are: the declared cap answers "how long before this counts
        # as hung", not "how much budget is left", so without this a patch benched
        # near the end of a run could outlive the run itself. Resolved once here
        # and reused by the parity leg -- the deadline is an absolute monotonic
        # timestamp, so it stays correct as the gate progresses.
        try:
            bench_result, gate_evidence = await self._bench_patch(
                replace(_PatchBench.for_attempt(attempt, params), launch_controls=attempt.launch_controls),
                extra_server_args_applied=attempt.extra_server_args_applied,
                extra_envs_applied=attempt.extra_envs_applied,
            )
        except FrameworkScriptMismatchError as exc:
            return {
                "status": "reverted",
                "error_class": "framework_script_mismatch",
                "error": str(exc),
                "specialist_task_id": specialist_task_id,
                "patches_applied": [],
                "patches_reverted": [],
                "artifacts_reverted": [],
                "reason": str(exc),
                "workspace": str(output_root),
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "status": "reverted",
                "error_class": "bench_exception",
                "error": repr(exc),
                "specialist_task_id": specialist_task_id,
                "patches_applied": [],
                "patches_reverted": [],
                "reason": f"bench raised: {exc!r}",
                "workspace": str(output_root),
            }

        if bench_result.get("error_class") == FILTERED_BEFORE_BENCH_CLASS:
            verdict = _filtered_verdict(attempt, params, bench_result)
        elif params.get("enablement"):
            verdict = await self._gate_enablement(
                attempt=attempt,
                params=params,
                bench_result=bench_result,
                gate_evidence=gate_evidence,
            )
        else:
            verdict = await self._gate_perf(
                attempt=attempt,
                params=params,
                bench_result=bench_result,
                gate_evidence=gate_evidence,
            )
        _attach_attempt_evidence(verdict, attempt)
        return verdict

    async def _gate_enablement(
        self,
        *,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        bench_result: dict[str, Any],
        gate_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        """Enablement gate: runnability + minimal-correctness.

        A round is accepted when the boot runs or reaches a deeper wall, and its
        writes then stay in the tree for the next round to build on; ``kept`` and
        ``advanced`` differ only in whether the lane is finished. Anything short
        of that reverts to the state the previous round left.

        The verdict depends on the trigger origin, because the two origins have
        different evidence available:

        * ``accuracy >= floor`` -> ``correctness_ok=True`` (KEEP, verified).
          eval-origin additionally requires the score to carry a task + metric;
          without them it did not come from a real eval and fails closed.
        * present but below floor / non-positive / non-finite ->
          ``correctness_ok=False`` (REVERT, garbage output).
        * ``accuracy is None`` -> eval-origin fails closed
          (``correctness_ok=False``): the trigger *was* an accuracy failure, so a
          candidate that produces no score has not shown it fixed anything.
          boot-origin stays ``None`` (KEEP but provisional) — it only ever
          claimed to make the model boot, and eval-less runs must not be blocked.

        A served round of an AgentX session runs its accuracy round into its slot
        and is graded again after it, unless the session opted out;
        ``bench_result`` records the round.

        On KEEP the benched env/arg layers are reported as
        ``enablement_effective_config``, captured from the variant that ran: the
        materialized YAML holds only the base layer, so the revalidation baseline
        needs them to re-run the graded config.
        When an attempt runtime was provisioned, an accepted round (kept or
        advanced) records it in the result (``enablement_kept_stack_action``) so
        it survives rearm. On REVERT, the attempt runtime dir is GC'd.

        Every verdict carries ``framework_root`` (the source tree patches were applied
        against, needed to replay them on a fresh machine).
        """
        specialist_task_id = attempt.specialist_task_id
        output_root = attempt.output_root
        assert output_root is not None
        root_text = str(attempt.framework_root or "")

        from hyperloom.common.failure_signature import runnable_decision

        from ..benchmark_result import is_valid_measurement

        # A measurement exists only where the client completed requests, so it
        # witnesses the serving instead of inferring it from a log marker.
        served = is_valid_measurement(bench_result)
        if served and accuracy_round_due(attempt.shared_state):
            await self._run_patch_accuracy_round(attempt, params, bench_result, gate_evidence)
        correctness_ok, eval_provenance = enablement_correctness(params, gate_evidence)

        after_loaded = load_boot_observation(bench_result.get("boot_observation_path"))
        before_loaded = load_boot_observation(params.get("enablement_before_observation_path"))
        evidence = {
            **_observation_evidence("before", before_loaded),
            **_observation_evidence("after", after_loaded),
            **eval_provenance,
        }

        runs, run_reason = runnable_decision(served=served, correctness_ok=correctness_ok)
        advanced = not runs and not served and round_advanced(before_loaded.observation, after_loaded.observation)
        grade = _EnablementGrade(
            bench_result=bench_result,
            correctness_ok=correctness_ok,
            run_reason=run_reason,
            served=served,
            before=before_loaded,
            after=after_loaded,
            evidence=evidence,
        )
        if not runs and not advanced:
            return _reverted_enablement_verdict(attempt, grade)

        # Accepted: the boot either runs or reached a deeper wall. Both keep the
        # work in the tree and differ only in whether the lane is finished.
        commit_failure, _ = self._commit_accepted_work(
            attempt, f"hyperloom enablement {'advanced' if advanced else 'kept'} {specialist_task_id}"
        )
        if commit_failure:
            return _uncommitted_revert(
                attempt,
                commit_failure,
                "enablement progress",
                enablement=True,
                framework_root=root_text,
            )

        if advanced:
            return _advanced_enablement_verdict(attempt, grade)
        return await self._keep_enablement(attempt, params, grade)

    async def _keep_enablement(
        self, attempt: IntegrateAttempt, params: dict[str, Any], grade: _EnablementGrade
    ) -> dict[str, Any]:
        """Record a round whose boot runs, and return its ``kept`` verdict."""
        specialist_task_id = attempt.specialist_task_id
        bench_result = grade.bench_result
        correctness_ok = grade.correctness_ok
        provisional = correctness_ok is None
        reason = f"enablement runnable: {grade.run_reason}"
        if provisional:
            reason += " (provisional: served but eval produced no accuracy; correctness not verified)"
        kept_result: dict[str, Any] = {
            "status": "kept",
            "specialist_task_id": specialist_task_id,
            "patches_applied": [str(patch) for patch in attempt.applied],
            "patches_reverted": [],
            "artifacts_applied": attempt.applied_artifacts,
            "extra_server_args_applied": attempt.extra_server_args_applied,
            "extra_envs_applied": attempt.extra_envs_applied,
            "framework_root": str(attempt.framework_root or ""),
            "output_throughput": bench_result.get("output_throughput"),
            "enablement": True,
            "runnable": True,
            "correctness_verified": correctness_ok is True,
            "provisional": provisional,
            "reason": reason,
            "setup_commands_applied": attempt.setup_commands_applied,
            "bench_result": bench_result,
            "workspace": str(attempt.output_root),
            # Base YAML only; the env/arg layers live in enablement_effective_config.
            "enablement_accepted_config_path": str(bench_result.get("materialized_config") or ""),
            # Captured from the variant this leg launched, so a revalidation
            # replays the graded configuration rather than a re-derived one.
            "enablement_effective_config": dict(bench_result.get("effective_config") or {}),
            **grade.evidence,
        }
        kept_result.update(attempt.accepted_runtime_records())
        try:
            kept_result.update(self._enablement_keep_records(attempt, params=params, bench_result=bench_result))
        except (OSError, subprocess.SubprocessError, ConfigUnreadable):
            # An observation beside the verdict: a capture that cannot read the
            # tree or the graded config, or spawn the probe, leaves the record
            # empty rather than failing the round.
            log.exception("integrate_patch: enablement KEEP record capture failed")
        return kept_result

    def _enablement_keep_records(
        self,
        attempt: IntegrateAttempt,
        *,
        params: dict[str, Any],
        bench_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Capture the environment and tree observations of this KEEP."""
        enablement = attempt.shared_state.enablement
        materialized_config = str(bench_result.get("materialized_config") or "")
        framework = keep_probe.graded_framework(params, materialized_config)
        closure, assertions = keep_probe.probe_keep_environment(
            params,
            keep_probe.KeepEvidence(
                build_manifest=enablement.build_manifest,
                specialist_task_id=attempt.specialist_task_id,
                provision_result=attempt.provision_result,
            ),
            framework=framework,
            materialized_config=materialized_config,
        )
        return {
            "enablement_environment_closure": closure,
            "enablement_installed_versions_at_keep": assertions,
            "enablement_build_extensions_not_carried": keep_records.build_extensions_not_carried(
                enablement,
                attempt.framework_root,
                specialist_task_id=attempt.specialist_task_id,
            ),
            "enablement_levers_without_readers": keep_records.levers_without_readers(
                enablement,
                attempt.framework_root,
                framework=framework,
                effective_config=bench_result.get("effective_config"),
            ),
        }

    @staticmethod
    def _commit_accepted_work(attempt: IntegrateAttempt, message: str) -> tuple[str, bool]:
        """Commit this round's patch and artifact writes so they survive a later revert.

        A non-git root needs no commit: nothing there resets the tree between
        rounds, so the writes are already durable.

        Returns:
            ``(failure_note, head_advanced)``. ``failure_note`` is empty on
            success. ``head_advanced`` is ``True`` only when a real commit
            landed, which is what makes ``HEAD^..HEAD`` this round's diff.
        """
        framework_root = attempt.framework_root
        if framework_root is None or not _is_git_tree(framework_root):
            return "", False
        root_resolved = framework_root.resolve()
        try:
            touched = _patch_touched_paths(framework_root, attempt.applied)
            # An artifact installed into a sibling root is not addressable by a
            # rel path under this one, so it belongs to no commit here.
            artifact_rels = [
                str(a["rel_target"])
                for a in attempt.applied_artifacts
                if a.get("rel_target") and Path(str(a["root"])).resolve() == root_resolved
            ]
            ok, note = _git_commit_kept(framework_root, message, list(dict.fromkeys(touched + artifact_rels)))
        except (OSError, RuntimeError) as exc:
            return f"commit raised: {exc!r}", False
        if not ok:
            return note or "git commit failed", False
        return "", note == ""
