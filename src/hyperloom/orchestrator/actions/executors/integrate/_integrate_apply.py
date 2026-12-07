# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Applying a resolved patch series to the live tree, and refusing the attempt when it will not apply."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hyperloom.inference_optimizer.session.session_paths import runs_dir

from ....framework.write_boundary import artifacts_refused_by_boundary
from ....specialists.patch_safety import is_unified_diff, patch_escapes_tree
from ..patching._apply_feedback import ApplyFeedback, PatchApplyResult
from ..framework_change._enablement_config import _established_enablement_config, _merge_established_server_args
from .._git import _git_head_sha, _run_git_cp
from .._integrate_attempt import IntegrateAttempt
from ._integrate_refusals import UNSWITCHED_BRIDGE_ADVISORY, _preflight_missing_targets, _unswitched_bridge_refusal
from ._integrate_results import (
    _Deliverable,
    _apply_failed,
    _no_patches_result,
    _pending_sentinel,
    _reauthor_fields,
    _unresolved_root_rejection,
)
from ..patching._nogit_patch import _apply_patch_no_git, _is_git_tree
from ..patching._patch_git import _git_apply_collect_feedback, _git_stash_if_dirty
from ..patching._patch_sources import (
    _resolve_framework_root,
    _sole_patch_root,
    framework_root_refused_by_boundary,
    resolved_explicit_root,
)
from .._setup_replay import replay_setup_commands
from ..patching.patch_conflict_merge import ConflictQuery, apply_patch_resolving_conflicts
from ..source_tree_identity import new_recovery_record

log = logging.getLogger(__name__)


async def _return_overlap_to_author(_query: ConflictQuery) -> None:
    """Decline an overlapping region, so its specialist re-authors the patch on the kept stack under review."""


async def _merge_onto_kept_stack(attempt: IntegrateAttempt, patch: Path, strict: PatchApplyResult) -> PatchApplyResult:
    """Land a patch the strict apply refused by merging it onto HEAD, which carries every KEEP so far.

    Only mechanical merges land. A refused merge restores the files it touched to HEAD and keeps the strict failure,
    with its steps appended, for the apply_failed re-author.
    """
    merge = await apply_patch_resolving_conflicts(attempt.framework_root, patch, resolver=_return_overlap_to_author)
    if not merge.applied:
        return replace(strict, error=strict.error + merge.note())
    log.info("integrate_patch: %s landed by %s merge%s", patch.name, merge.strategy, merge.note())
    attempt.merged_patches.append({"patch": str(patch), "strategy": merge.strategy, "steps": list(merge.steps)})
    return PatchApplyResult(ok=True)


@dataclass(frozen=True)
class _PatchSeries:
    """What applying an attempt's patch series did to its framework tree."""

    patches: list[Path]
    #: The patch that stopped the series, and why; empty when every patch landed.
    errors: list[dict[str, str]]
    feedback: tuple[ApplyFeedback, ...]
    #: One ``{patch, check}`` row per patch the tree already held in full, naming the check that showed it.
    already_present: list[dict[str, str]]

    @property
    def changed_nothing(self) -> bool:
        """Every patch landed and the tree already held each one, so the tree is unchanged."""
        return bool(self.patches) and len(self.already_present) == len(self.patches)


async def _apply_patch_series(
    attempt: IntegrateAttempt,
    patch_paths: list[Path],
    *,
    git_head: str,
    backup_root: Path,
) -> _PatchSeries:
    """Apply each delivered patch to the attempt's tree, stopping at the first one that does not land.

    A patch the tree already holds still lands, so one subset patch inside a larger
    series does not fail the series. ``attempt.applied`` is appended to in place, so
    a cancellation mid-series still leaves the undo able to see what reached the tree.
    """
    framework_root = attempt.framework_root
    errors: list[dict[str, str]] = []
    feedback: list[ApplyFeedback] = []
    already_present: list[dict[str, str]] = []
    nogit_backups: list[dict[str, Any]] = []
    for patch in patch_paths:
        # ``vet_patches`` runs at authoring time inside the specialist runner, so a
        # patch from anywhere else -- ``params.patches``, every remotely-fetched
        # ``upstream_pr`` diff -- arrives unvetted.
        try:
            text = patch.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            errors.append({"patch": str(patch), "stderr": f"unreadable: {exc!r}"})
            break
        if not is_unified_diff(text):
            errors.append({"patch": str(patch), "stderr": "not a unified diff"})
            break
        escaping = patch_escapes_tree(text)
        if escaping is not None:
            errors.append({"patch": str(patch), "stderr": f"path escapes tree: {escaping!r}"})
            break
        if git_head:
            result = _git_apply_collect_feedback(framework_root, patch)
            if not result.ok:
                result = await _merge_onto_kept_stack(attempt, patch, result)
        else:
            result = _apply_patch_no_git(framework_root, patch, backup_root, seq_offset=len(nogit_backups))
            nogit_backups.extend(result.backups)
        if not result.ok:
            errors.append({"patch": str(patch), "stderr": result.error})
            if result.feedback is not None:
                feedback.append(result.feedback)
            break
        if result.present_by is not None:
            already_present.append({"patch": str(patch), "check": result.present_by.value})
        attempt.applied.append(patch)
    return _PatchSeries(patch_paths, errors, tuple(feedback), already_present)


def _changes_beyond_patches(attempt: IntegrateAttempt, deliverable: _Deliverable) -> bool:
    """Whether the round has something to measure even when the tree already holds every patch."""
    return bool(
        deliverable.extra_server_args
        or deliverable.extra_envs
        or deliverable.launch_controls
        or deliverable.artifact_specs
        or attempt.setup_commands_applied
        or (attempt.attempt_venv_root and not attempt.shared_state.enablement.kept_stack_action)
    )


def _applied_no_bench_result(attempt: IntegrateAttempt, deliverable: _Deliverable) -> dict[str, Any]:
    """The result of an ``apply_only`` round, which leaves its changes applied and skips the bench."""
    return {
        "status": "applied_no_bench",
        "specialist_task_id": attempt.specialist_task_id,
        "patches_applied": [str(patch) for patch in attempt.applied],
        "patches_reverted": [],
        "artifacts_applied": attempt.applied_artifacts,
        "extra_server_args_applied": attempt.extra_server_args_applied,
        "extra_envs_applied": attempt.extra_envs_applied,
        "dropped_env_overrides": deliverable.dropped_env_overrides,
        "reason": "apply_only=True; benchmark skipped",
        "workspace": str(attempt.output_root),
    }


def _refuse_unswitched_bridge(
    attempt: IntegrateAttempt, params: dict[str, Any], deliverable: _Deliverable
) -> dict[str, Any] | None:
    """The refusal of a bridge patch that is not behind a default-off switch; None when the round may go on."""
    bridge = _unswitched_bridge_refusal(
        params,
        attempt.done_payload,
        patch_paths=deliverable.patch_paths,
        switch_manifest=deliverable.switch_manifest,
    )
    if not bridge:
        return None
    reason = f"bridge patch declares no framework_switches although {bridge}"
    # The authored-lane retry renders only retry_feedback into the re-author's mandate.
    refusal = ApplyFeedback(
        patch=str(deliverable.patch_paths[0]),
        channel="bridge_not_switch_gated",
        stderr=f"Refused before benching: {reason}.\n{UNSWITCHED_BRIDGE_ADVISORY}",
    )
    return _apply_failed(
        attempt,
        "bridge_not_switch_gated",
        reason,
        **_reauthor_fields(params, deliverable.patch_paths, feedback=(refusal,)),
    )


def _unusable_artifact_refusal(attempt: IntegrateAttempt, deliverable: _Deliverable) -> dict[str, Any] | None:
    """Refuse an attempt whose artifacts cannot be used where they would land, or ``None``.

    Both checks run before anything is backed up, so a refusal leaves the tree untouched.
    """
    if deliverable.artifact_runtime_errors:
        return _apply_failed(
            attempt,
            "artifact_not_runtime_ready",
            deliverable.artifact_runtime_errors,
            artifacts_applied=[],
            artifact_errors=deliverable.artifact_runtime_errors,
            reason=(
                "AITER GEMM model-config artifacts must contain measured, "
                "non-placeholder rows for the target GPU architecture and CU count"
            ),
        )
    # The spec already carries the one root `_resolve_artifact_target` resolved
    # it against, so this checks that target directly instead of re-deriving a
    # candidate set.
    refused = artifacts_refused_by_boundary([spec.target for spec in deliverable.artifact_specs])
    if refused:
        return _apply_failed(
            attempt,
            "artifact_refused_by_write_boundary",
            refused,
            artifacts_applied=[],
            artifact_errors=refused,
            reason=(
                "An installed artifact lands outside the declared write boundary, so it would join the "
                "measured configuration without the operator being able to reproduce it"
            ),
        )
    return None


class ApplyStageMixin:
    """Open the mutation window, apply the patch series to the live tree, and refuse the attempt when it does not apply."""

    async def _stage_apply(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        extra: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Setup replay, patch/artifact apply, pending_integrate sentinel.

        Returns an early-exit result dict on failure/no-patches/already_present/apply_only,
        or None to continue to bench+gate. Records mutations on the attempt.
        """
        shared_state = attempt.shared_state
        # Read back what earlier rounds established before either publish point
        # below decides what this round launches with.
        inherited_args, inherited_envs = _established_enablement_config(params, shared_state)
        if params.get("enablement"):
            await self._record_closure_baseline(attempt, params)
            setup_refusal = await replay_setup_commands(attempt, params=params, session_dir=self.session_dir)
            if setup_refusal is not None:
                return setup_refusal

        deliverable = _Deliverable.resolve(attempt, params)
        attempt.switch_manifest = deliverable.switch_manifest
        # Off the loop: the boundary check stats every artifact target.
        unusable = await asyncio.to_thread(_unusable_artifact_refusal, attempt, deliverable)
        if unusable is not None:
            return unusable
        bridge_refusal = _refuse_unswitched_bridge(attempt, params, deliverable)
        if bridge_refusal is not None:
            return bridge_refusal

        if not (deliverable.patch_paths or _changes_beyond_patches(attempt, deliverable)):
            if params.get("enablement_launch_only"):
                # Launch-only mode: skip the no-patches early-return and fall through to bench.
                output_root = runs_dir(self.session_dir, "integrate_patch", attempt.specialist_task_id)
                output_root.mkdir(parents=True, exist_ok=True)
                attempt.output_root = output_root
                attempt.extra_envs_applied = dict(inherited_envs)
                attempt.extra_server_args_applied = inherited_args
                return None
            return _no_patches_result(attempt, deliverable, params)

        framework_root, root_refusal = await self._resolve_apply_root(attempt, params, deliverable.patch_paths)
        if root_refusal is not None:
            return root_refusal

        stash_refusal = self._begin_mutation(attempt, deliverable, params, extra, framework_root=framework_root)
        if stash_refusal is not None:
            return stash_refusal

        applied_refusal = await self._apply_deliverable(attempt, params, deliverable)
        if applied_refusal is not None:
            return applied_refusal

        # Inherited first, this round last: inheriting is not pinning.
        attempt.extra_server_args_applied = _merge_established_server_args(
            inherited_args, deliverable.extra_server_args
        )
        attempt.extra_envs_applied = {**inherited_envs, **deliverable.extra_envs}
        attempt.launch_controls = deliverable.launch_controls
        attempt.dropped_env_overrides = deliverable.dropped_env_overrides
        if params.get("apply_only"):
            return _applied_no_bench_result(attempt, deliverable)
        return None

    async def _apply_deliverable(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        deliverable: _Deliverable,
    ) -> dict[str, Any] | None:
        """Apply the deliverable's patches and artifacts inside the open mutation window; a refusal on failure."""
        shared_state = attempt.shared_state
        recovery = attempt.pending["recovery"]
        recovery_root = Path(recovery["root"])
        recovery["phase"] = "ready"
        if shared_state is not None:
            shared_state.save(self.session_dir)

        # An artifact preimage has to describe the tree as this attempt found
        # it, so it is taken before the patches run: a patch that creates the
        # very file an artifact then overwrites would otherwise be recorded as
        # pre-existing, and the recovery would leave it behind instead of
        # deleting it. Nothing is installed here, so a failure leaves the tree
        # exactly as the stash left it.
        if deliverable.artifact_specs:
            backup_errors = self._backup_artifacts(
                deliverable.artifact_specs,
                backup_root=recovery_root / "artifact_backups",
            )
            if backup_errors:
                return _apply_failed(
                    attempt,
                    "artifact_backup_failed",
                    deliverable.artifact_resolve_errors + backup_errors,
                    artifacts_applied=[],
                    workspace=str(attempt.output_root),
                )
            recovery["artifacts_prepared"] = True
            if shared_state is not None:
                shared_state.save(self.session_dir)

        series = await _apply_patch_series(
            attempt,
            deliverable.patch_paths,
            git_head=recovery["git_head"],
            backup_root=recovery_root / "patch_backups",
        )
        ended = self._end_patch_series(attempt, params, deliverable, series)
        if ended is not None:
            return ended

        if deliverable.artifact_specs:
            applied_artifacts, artifact_apply_errors = self._apply_artifacts(
                deliverable.artifact_specs,
                backup_root=recovery_root / "artifact_backups",
            )
            attempt.applied_artifacts = applied_artifacts
            if artifact_apply_errors:
                return _apply_failed(
                    attempt,
                    "artifact_install_failed",
                    deliverable.artifact_resolve_errors + artifact_apply_errors,
                    artifacts_applied=[],
                    workspace=str(attempt.output_root),
                )
        return None

    async def _resolve_apply_root(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        patch_paths: list[Path],
    ) -> tuple[Path | None, dict[str, Any] | None]:
        """The framework root the patches land in, or the refusal when no single root holds every patch target."""
        # An acquired runtime is what the boot resolves, so the shared framework
        # tree is not what the server imports and the root the specialist authored
        # against does not describe the tree this round's patches land in.
        runtime_source_root = attempt.runtime_source_root
        explicit_root = runtime_source_root or str(params.get("framework_source_root") or "").strip() or None
        framework_root = (
            resolved_explicit_root(runtime_source_root)
            if runtime_source_root
            # Off the loop: settling a tie between matching trees runs git once per patch.
            else await asyncio.to_thread(
                _resolve_framework_root,
                explicit_root,
                patch_paths=patch_paths,
                recorded_root=_sole_patch_root(
                    attempt.done_payload, patch_paths, specialist_workspace=attempt.specialist_workspace
                ),
            )
        )
        if framework_root is not None and patch_paths:
            # The single checkpoint for both branches above: an acquired runtime
            # root skips patch-root resolution (and with it the boundary check
            # embedded there) entirely, so without this an acquired-runtime round
            # would never have its patch targets checked against the boundary.
            refusal = await asyncio.to_thread(framework_root_refused_by_boundary, framework_root, patch_paths)
            if refusal is not None:
                # Reported as its own class rather than folded into "no usable root": the
                # specialist's answer to an unresolved root is to author against a different
                # tree, which the boundary refuses just as flatly, so it would retry forever.
                return None, _apply_failed(
                    attempt,
                    "patch_refused_by_write_boundary",
                    [refusal],
                    **_reauthor_fields(
                        params,
                        patch_paths,
                        advisory=(
                            "this session declares a write boundary; author the patch so every "
                            "file it touches is inside it, rather than against another tree"
                        ),
                    ),
                )
        if patch_paths and framework_root is None:
            unresolved = _apply_failed(
                attempt,
                **_unresolved_root_rejection(explicit_root, patch_paths),
                **_reauthor_fields(params, patch_paths),
            )
            # A set spanning two trees is exactly what fails root resolution here,
            # so this is the result that has to carry the reason onward.
            if (attempt.done_payload or {}).get("patches_span_multiple_roots"):
                unresolved["patches_span_multiple_roots"] = True
            return None, unresolved
        if patch_paths:
            missing_records = _preflight_missing_targets(framework_root, patch_paths)
            if missing_records:
                return framework_root, _apply_failed(
                    attempt,
                    "patch_target_missing",
                    missing_records,
                    **_reauthor_fields(
                        params,
                        patch_paths,
                        advisory="patch target file(s) absent from framework_source_root "
                        f"{framework_root}; author patches only against files that "
                        "exist in the installed framework tree (inspect it with "
                        "Glob/Grep before writing the diff).",
                    ),
                )
        return framework_root, None

    def _begin_mutation(
        self,
        attempt: IntegrateAttempt,
        deliverable: _Deliverable,
        params: dict[str, Any],
        extra: dict[str, Any],
        *,
        framework_root: Path | None,
    ) -> dict[str, Any] | None:
        """Open this attempt's workspace and recovery evidence, then bank the operator's work.

        The sentinel and the recovery record are written before any framework tree
        mutation; the Coordinator clears the sentinel after promoting the final result.
        """
        shared_state = attempt.shared_state
        task_runs = runs_dir(self.session_dir, "integrate_patch", attempt.task_id)
        output_root = Path(params.get("output_dir") or extra.get("workspace") or task_runs)
        output_root.mkdir(parents=True, exist_ok=True)
        attempt.output_root = output_root
        git_head = ""
        if framework_root is not None and _is_git_tree(framework_root):
            git_head = _git_head_sha(framework_root)
            if deliverable.patch_paths and not git_head:
                # Patches on a git tree keep no per-file backups, so the recorded HEAD is their only way back.
                raise OSError(f"cannot read the HEAD of {framework_root} to restore to")
        task_runs.mkdir(parents=True, exist_ok=True)
        recovery_root = Path(tempfile.mkdtemp(prefix="recovery-", dir=task_runs)).resolve()
        recovery = new_recovery_record(framework_root, git_head=git_head, recovery_root=recovery_root)
        attempt.pending = _pending_sentinel(attempt, deliverable, framework_root=framework_root, recovery=recovery)
        if shared_state is not None:
            shared_state.pending_integrate = attempt.pending
            try:
                shared_state.save(self.session_dir)
            except OSError:
                log.exception("integrate_patch: failed to persist pending_integrate sentinel")

        stash_state, stash_note = _git_stash_if_dirty(framework_root)
        if stash_state == "failed":
            recovery["phase"] = "restored"
            log.error(
                "integrate_patch: cannot stash user changes in %s: %s; aborting to avoid data loss",
                framework_root,
                stash_note,
            )
            return _apply_failed(
                attempt,
                "stash_failed",
                f"refusing to proceed: user changes could not be stashed ({stash_note})",
            )

        # The stash is on the stack and the tree is about to be mutated, so
        # ``__call__``'s undo has to be able to see both before anything writes.
        attempt.framework_root = framework_root
        if stash_state == "stashed":
            cp = _run_git_cp(["-C", str(framework_root), "rev-parse", stash_note], timeout=30.0)
            if cp is None or cp.returncode != 0:
                raise OSError("cannot persist the exact pre-candidate stash identity")
            recovery["stash_oid"] = cp.stdout.strip()
        return None

    def _end_patch_series(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        deliverable: _Deliverable,
        series: _PatchSeries,
    ) -> dict[str, Any] | None:
        """End the round at its patch series when a patch did not land, or when it holds nothing left to measure."""
        if series.errors:
            return _apply_failed(
                attempt,
                "git_apply_failed",
                series.errors,
                workspace=str(attempt.output_root),
                **_reauthor_fields(params, series.patches, feedback=series.feedback),
            )
        if series.changed_nothing and not _changes_beyond_patches(attempt, deliverable):
            return self._end_already_present(attempt, params, series.already_present)
        return None

    def _end_already_present(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        evidence: list[dict[str, str]],
    ) -> dict[str, Any]:
        """End a round whose every patch the tree already holds, and that changes nothing else, without a benchmark.

        The attempt's ``applied`` list is emptied, because :meth:`_finish_attempt` reports
        that list as reverted, and nothing was applied.
        """
        log.info("integrate_patch: the framework tree already holds this candidate; not benchmarking: %s", evidence)
        attempt.applied.clear()
        result: dict[str, Any] = {
            "status": "already_present",
            "specialist_task_id": attempt.specialist_task_id,
            "already_present": evidence,
            "patches_applied": [],
            "reason": "the framework tree already holds every change in this candidate, so there is nothing to measure",
        }
        if params.get("enablement"):
            result["enablement"] = True
        return result
