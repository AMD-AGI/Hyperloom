# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Applying a resolved patch series to the live tree, and refusing the attempt when it will not apply."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from hyperloom.inference_optimizer.session.session_paths import runs_dir
from hyperloom_common.patch_apply import Refusal, Refused

from ....delivery.change import ChangeWindow, Present, open_window
from ....delivery.checkout import Checkout, checkout_of, read_blob
from ....specialists.patch_safety import is_unified_diff, patch_escapes_tree
from ..patching._apply_feedback import ApplyFeedback, PresenceCheck, build_apply_feedback
from ..framework_change._enablement_config import _established_enablement_config, _merge_established_server_args
from .._integrate_attempt import IntegrateAttempt
from ._integrate_refusals import (
    UNDECLARED_SETTING_ADVISORY,
    UNSWITCHED_BRIDGE_ADVISORY,
    _preflight_missing_targets,
    _undeclared_setting_refusal,
    _unswitched_bridge_refusal,
)
from ._integrate_results import (
    _Deliverable,
    _apply_failed,
    _no_patches_result,
    _pending_sentinel,
    _reauthor_fields,
    _unresolved_root_rejection,
)
from ..patching._patch_artifacts import _ArtifactSpec
from ..patching._patch_sources import (
    _resolve_framework_root,
    _sole_patch_root,
    resolved_explicit_root,
)
from .._setup_replay import replay_setup_commands
from ..patching.patch_conflict_merge import MergeRefused, merge_onto

log = logging.getLogger(__name__)

_ACTION = "integrate_patch"


async def _merge_onto_kept_stack(
    attempt: IntegrateAttempt, patch: Path, text: str, checkout: Checkout
) -> MergeRefused | None:
    """Land a patch the tree refused by merging it onto the tree, which carries every KEEP so far.

    Only mechanical merges land: a region both sides rewrote goes back to its specialist, who re-authors the patch
    on the kept stack. A refused merge has written nothing and is returned, its steps being part of the
    apply_failed re-author; a merge that landed returns nothing.
    """
    root = attempt.framework_root
    with tempfile.TemporaryDirectory(prefix="hyperloom-merge-") as scratch:
        merge = await merge_onto(root, text, Path(scratch), read_base=partial(read_blob, checkout))
        if isinstance(merge, MergeRefused):
            return merge
        attempt.window.place(root, merge.change, merge.strategy, text, patch.name)
    log.info("integrate_patch: %s landed by %s merge%s", patch.name, merge.strategy, merge.note())
    attempt.merged_patches.append({"patch": str(patch), "strategy": merge.strategy, "steps": list(merge.steps)})
    return None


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


def _vetted_patch_text(patch: Path) -> tuple[str, str]:
    """The patch as git is to be given it, or why it may not be applied: ``(text, refusal)``, one of them empty.

    ``vet_patches`` runs at authoring time inside the specialist runner, so a patch from anywhere else --
    ``params.patches``, every remotely-fetched ``upstream_pr`` diff -- arrives unvetted.
    """
    try:
        shown = patch.read_text(encoding="utf-8", errors="replace")
        text = patch.read_bytes().decode("utf-8", "surrogateescape")
    except OSError as exc:
        return "", f"unreadable: {exc!r}"
    if not is_unified_diff(shown):
        return "", "not a unified diff"
    escaping = patch_escapes_tree(shown)
    if escaping is not None:
        return "", f"path escapes tree: {escaping!r}"
    return text, ""


async def _apply_patch_series(attempt: IntegrateAttempt, patch_paths: list[Path]) -> _PatchSeries:
    """Land each delivered patch in the attempt's tree through its change window, stopping at the first one that
    does not land.

    A patch the tree already holds still counts as landed, so one subset patch inside a larger series does not fail
    the series. A patch a checkout refuses is merged from the blobs it was written against, where they are there.
    ``attempt.applied`` is appended to in place, so a cancellation mid-series still reports what reached the tree.

    Raises:
        OSError: Git could not be run, or a file could not be recorded or written; the window holds what was.
    """
    root = attempt.framework_root
    checkout = checkout_of(root)
    errors: list[dict[str, str]] = []
    feedback: list[ApplyFeedback] = []
    already_present: list[dict[str, str]] = []
    for patch in patch_paths:
        text, refusal = _vetted_patch_text(patch)
        if refusal:
            errors.append({"patch": str(patch), "stderr": refusal})
            break
        landed = attempt.window.land(root, text, patch.name)
        if isinstance(landed, Refused):
            detail = landed.detail
            if landed.reason is Refusal.DOES_NOT_APPLY and checkout is not None:
                merge_refused = await _merge_onto_kept_stack(attempt, patch, text, checkout)
                if merge_refused is None:
                    attempt.applied.append(patch)
                    continue
                detail += merge_refused.note()
            errors.append({"patch": str(patch), "stderr": detail})
            feedback.append(
                build_apply_feedback(
                    patch,
                    channel="git" if checkout is not None else "nogit",
                    tried_levels=list(landed.tried_levels),
                    stderr=detail,
                    framework_root=root,
                )
            )
            break
        if isinstance(landed, Present):
            already_present.append({"patch": str(patch), "check": PresenceCheck.GIT_REVERSE_APPLY.value})
        attempt.applied.append(patch)
    return _PatchSeries(patch_paths, errors, tuple(feedback), already_present)


def _install_artifacts(
    window: ChangeWindow, specs: list[_ArtifactSpec]
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Install each tuned artifact whole through the window: the record of each one now installed, in order, and
    one error record per artifact that could not be."""
    applied: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for spec in specs:
        try:
            window.install(spec.source, spec.target, spec.root)
        except OSError as exc:
            errors.append({"artifact": spec.rel_target, "error": repr(exc)})
            continue
        first = next((write for write in window.written(spec.root) if write.path == spec.rel_target), None)
        held = first is None or bool(first.pre.sha256)
        applied.append(
            {
                "target": str(spec.target),
                "rel_target": spec.rel_target,
                "root": str(spec.root),
                "kind": spec.kind,
                "existed": held,
                "backup": str(window.directory / first.pre_copy) if first is not None and first.pre_copy else None,
                "source": str(spec.source),
            }
        )
    return applied, errors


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


def _refuse_undeclared_setting(
    attempt: IntegrateAttempt, params: dict[str, Any], deliverable: _Deliverable
) -> dict[str, Any] | None:
    """The refusal of a patch that adds a numeric env setting it does not declare; None when the round may go on."""
    undeclared = _undeclared_setting_refusal(
        params, patch_paths=deliverable.patch_paths, tunable_settings=deliverable.tunable_settings
    )
    if not undeclared:
        return None
    reason = f"patch adds numeric env setting(s) it does not declare: {undeclared}"
    # As for an unswitched bridge: the re-author reads the refusal from retry_feedback.
    refusal = ApplyFeedback(
        patch=str(deliverable.patch_paths[0]),
        channel="tunable_setting_undeclared",
        stderr=f"Refused before benching: {reason}.\n{UNDECLARED_SETTING_ADVISORY}",
    )
    return _apply_failed(
        attempt,
        "tunable_setting_undeclared",
        reason,
        **_reauthor_fields(params, deliverable.patch_paths, feedback=(refusal,)),
    )


class ApplyStageMixin:
    """Open the mutation window, apply the patch series to the live tree, and refuse the attempt when it does not apply."""

    async def _stage_apply(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        extra: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Setup replay, patch/artifact apply, pending_integrate sentinel.

        Returns an early-exit result dict on failure/no-patches/already_present,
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
        attempt.switch_manifest, attempt.tunable_settings = deliverable.switch_manifest, deliverable.tunable_settings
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
        lever_refusal = _refuse_unswitched_bridge(attempt, params, deliverable) or _refuse_undeclared_setting(
            attempt, params, deliverable
        )
        if lever_refusal is not None:
            return lever_refusal

        if not (deliverable.patch_paths or _changes_beyond_patches(attempt, deliverable)):
            if params.get("enablement_launch_only"):
                # Launch-only mode: skip the no-patches early-return and fall through to bench.
                output_root = runs_dir(self.session_dir, _ACTION, attempt.specialist_task_id)
                output_root.mkdir(parents=True, exist_ok=True)
                attempt.output_root = output_root
                attempt.extra_envs_applied = dict(inherited_envs)
                attempt.extra_server_args_applied = inherited_args
                return None
            return _no_patches_result(attempt, deliverable, params)

        framework_root, root_refusal = await self._resolve_apply_root(attempt, params, deliverable.patch_paths)
        if root_refusal is not None:
            return root_refusal

        self._begin_mutation(attempt, deliverable, params, extra, framework_root=framework_root)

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
        return None

    async def _apply_deliverable(
        self,
        attempt: IntegrateAttempt,
        params: dict[str, Any],
        deliverable: _Deliverable,
    ) -> dict[str, Any] | None:
        """Apply the deliverable's patches and artifacts inside the open change window; a refusal on failure.

        The window keeps, per file, what the file held before the first write, so an artifact that overwrites a file
        a patch of this attempt created is still taken back to nothing.
        """
        if deliverable.patch_paths:
            series = await _apply_patch_series(attempt, deliverable.patch_paths)
            ended = self._end_patch_series(attempt, params, deliverable, series)
            if ended is not None:
                return ended

        if deliverable.artifact_specs:
            attempt.applied_artifacts, install_errors = _install_artifacts(attempt.window, deliverable.artifact_specs)
            if install_errors:
                return _apply_failed(
                    attempt,
                    "artifact_install_failed",
                    deliverable.artifact_resolve_errors + install_errors,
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
    ) -> None:
        """Open this attempt's workspace and change window, then set the checkout's uncommitted work aside.

        The window and the sentinel naming it are durable before any framework tree is written; the Coordinator
        clears the sentinel after promoting the final result. The candidate is measured on the checkout's HEAD, so
        work the operator left uncommitted is set aside through the window, which gives it back on every exit.

        A window that cannot be opened, or a sentinel that cannot be saved, raises with no tree touched and no
        sentinel left; uncommitted work that cannot be set aside raises with the window holding what was.
        """
        shared_state = attempt.shared_state
        task_runs = runs_dir(self.session_dir, _ACTION, attempt.task_id)
        output_root = Path(params.get("output_dir") or extra.get("workspace") or task_runs)
        output_root.mkdir(parents=True, exist_ok=True)
        attempt.output_root = output_root
        window = open_window(self.session_dir, _ACTION, attempt.task_id)
        attempt.pending = _pending_sentinel(
            attempt, deliverable, framework_root=framework_root, recovery={"window": window.id}
        )
        if shared_state is not None:
            shared_state.pending_integrate = attempt.pending
            try:
                shared_state.save(self.session_dir)
            except BaseException:
                # No tree was written yet, and a sentinel that is not on disk may not outlive the window it names.
                shared_state.pending_integrate = {}
                attempt.pending = {}
                window.undo()
                raise
        # ``__call__``'s undo has to be able to see the window before anything writes.
        attempt.window = window
        attempt.framework_root = framework_root

        checkout = checkout_of(framework_root) if framework_root is not None else None
        if checkout is not None:
            window.set_aside_uncommitted(checkout, exclude=(self.session_dir, output_root))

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
