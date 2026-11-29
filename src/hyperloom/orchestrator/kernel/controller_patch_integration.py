# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sequential Git and E2E integration of KernelForge Controller patches."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

from kernelforge.workflows.rewrite_controller import (
    ControllerLayout,
    load_task,
    operator_directory_name,
    published_operator_dirs,
)

from hyperloom_common.patch_apply import Change, Refusal, already_applied, compute_change, named_files
from hyperloom.orchestrator.actions.executors.patching.patch_conflict_merge import (
    STRATEGY_STRICT,
    LandingContext,
    Merged,
    MergeRefused,
    deployment_resolver,
    merge_onto,
)
from hyperloom.rounds.candidate_builds import CandidateBuilds, TreeBuildStatus
from hyperloom.rounds.stop_attribution import StoppedByTheRun
from hyperloom.orchestrator.delivery.change import ChangeWindow, Unsettled, open_window
from hyperloom.orchestrator.delivery.checkout import Checkout, checkout_of, dirty_paths, read_blob
from hyperloom.orchestrator.delivery.ledger import WrittenFile
from hyperloom.orchestrator.enablement.runtime.adapters import get_adapter
from hyperloom.orchestrator.source_snapshot import MANIFEST_NAME, SourceLayer, snapshot_source_layer

from .campaign_baseline import RepoBaseline
from .controller_publication import (
    ControllerPatchPublication,
    ControllerPublicationError,
    load_controller_publication,
)

log = logging.getLogger(__name__)

_CONTROLLER_SOURCE = "kernel_rewrite_controller"
_CONTROLLER_BACKEND = "forge"

#: The status of a publication whose patch its repository already holds: nothing was written, validated or kept.
ALREADY_PRESENT = "skipped_already_present"


@dataclass(frozen=True)
class PatchIntegrationResult:
    operator_id: str
    status: str
    reason: str = ""
    base_commit: str = ""
    best_commit: str = ""
    repo_root: str = ""
    integration_head_before: str = ""
    keep_commit: str = ""
    new_tput: float = 0.0
    gain_pct: float = 0.0
    #: How the patch reached the worktree; anything but ``strict`` was rebuilt
    #: against the KEEPs that landed ahead of it.
    merge_strategy: str = ""


@dataclass(frozen=True)
class ControllerIntegrationSummary:
    status: str
    results: tuple[PatchIntegrationResult, ...]
    kept_count: int
    reverted_count: int
    skipped_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "results": [asdict(result) for result in self.results],
            "kept_count": self.kept_count,
            "reverted_count": self.reverted_count,
            "skipped_count": self.skipped_count,
        }


def refusal_reasons(rows: Iterable[Any]) -> list[str]:
    """The reason of each row of a summary's ``results`` whose patch was refused before it was written: a skipped
    one, other than a patch its repository already holds, which asked nothing of the pass."""
    return [
        str(row.get("reason") or "")
        for row in rows
        if isinstance(row, dict)
        and str(row.get("status") or "").startswith("skipped")
        and row.get("status") != ALREADY_PRESENT
    ]


PatchValidator = Callable[[ControllerPatchPublication], Awaitable[dict[str, Any]]]

#: Records one validated KEEP into SharedState.
KeepRecorder = Callable[[dict[str, Any]], Awaitable[None]]

#: Given how many E2E rounds already ran, says why the next one cannot start, or ``None`` to start it.
RoundAdmission = Callable[[int], StoppedByTheRun | None]


@dataclass(frozen=True)
class KeepSession:
    """The session a Controller integration records its KEEPs into.

    Attributes:
        session_dir: The session whose state the KEEPs are recorded into.
        shared_state: The live session state, persisted after each recorded KEEP.
        record_keep: The session-owned writeback every KEEP is recorded through,
            so a promotion also lands on the stack ledger.
        native: The session's builds of its framework's server when it is built
            from source; a KEEP makes the build of its commit the one every later
            round runs.
    """

    session_dir: Path
    shared_state: Any
    record_keep: KeepRecorder
    native: CandidateBuilds | None = None


def _priority_ordered_patch_dirs(layout: ControllerLayout) -> tuple[Path, ...]:
    """Order publications by their original Controller task priority."""

    def key(patch_dir: Path) -> tuple[int, str]:
        parsed = load_task(layout.tasks_root / patch_dir.name, record_state=False)
        if parsed.task is None:
            return (2**31 - 1, patch_dir.name)
        return (parsed.task.priority, parsed.task.operator_id)

    return tuple(sorted(published_operator_dirs(layout), key=key))


def _head_against_base(repo: Path, base_commit: str) -> tuple[str, str]:
    """Return the integration HEAD and why patches built on ``base_commit`` cannot land on it (empty when they can)."""
    try:
        checkout = checkout_of(repo)
    except OSError as error:
        return "", f"could not read integration Git HEAD: {error}"
    if checkout is None:
        return "", f"could not read integration Git HEAD: {repo} is not a checkout with a commit"
    head = checkout.head.lower()
    if head != base_commit:
        return head, f"integration HEAD {head} does not match controller base {base_commit}"
    return head, ""


def _undo_note(window: ChangeWindow) -> str:
    """Take one publication's change back and render what could not be as a reason suffix."""
    outcome = window.undo()
    if isinstance(outcome, Unsettled):
        return f" (undo incomplete: {'; '.join(outcome.errors)})"
    return ""


def _settle_apply_manifest(validation: dict[str, Any], *, kept: bool) -> str:
    """Release the apply's backups now that the KEEP's fate is settled.

    Integrate defers this for a pre-applied publication because only the commit
    here makes it durable: finalizing earlier would delete the apply backups a
    failed commit still needs.
    """
    from ..actions.executors._kernel_agent_tool import _maybe_finalize_kernel_patch, _maybe_revert_kernel_patch

    apply_result = validation.get("apply_result")
    if not isinstance(apply_result, dict) or not apply_result.get("manifest_path"):
        return ""
    stage = "finalize" if kept else "revert"
    outcome = _maybe_finalize_kernel_patch(apply_result) if kept else _maybe_revert_kernel_patch(apply_result)
    if str(outcome.get("status") or "") in {"ok", "skipped"}:
        return ""
    return f" (patch {stage} incomplete: {outcome.get('error') or outcome.get('status')})"


def _accept_committed_build(native: CandidateBuilds, deploy_root: Path, touched: list[str]) -> None:
    """Make the build of the KEEP's commit, the tree its round measured, the one every later round runs."""
    checkout = Path(native.checkout).resolve()
    build = native.build_tree([str((deploy_root / path).resolve().relative_to(checkout)) for path in touched])
    if build.status is not TreeBuildStatus.BUILT:
        raise OSError(f"the committed tree did not build: {build.detail[-500:]}")
    native.accept(build)


def _keep_result(
    publication: ControllerPatchPublication,
    deploy_root: Path,
    validation: dict[str, Any],
    keep_commit: str,
) -> dict[str, Any]:
    """Preserve the validated measurement and committed source identity for writeback."""
    return {
        **validation,
        "kernel_id": publication.operator_id,
        "operator_id": publication.operator_id,
        "patch_path": str(publication.patch_path),
        "target_file": str(deploy_root / publication.kernel_path),
        # A Controller KEEP lands as a committed source layer, not a snapshot
        # overlay; ``scope`` is what the source-layer export keys on.
        "scope": "source_patch",
        "base_sha": publication.base_commit,
        "keep_commit": keep_commit,
        "source": _CONTROLLER_SOURCE,
        "backend": _CONTROLLER_BACKEND,
        "engine": _CONTROLLER_SOURCE,
    }


@dataclass(frozen=True)
class _Kept:
    """A validated rewrite as its repository holds it: the commit, and the files the change wrote."""

    commit: str
    files: tuple[WrittenFile, ...]


def _committed_source_layer(
    publication: ControllerPatchPublication,
    deploy_root: Path,
    kept: _Kept,
    session_dir: Path,
    framework: str,
) -> dict[str, Any]:
    """Snapshot the files the KEEP wrote, as deployed under ``deploy_root``, for a resume to reinstall."""
    operator_id = publication.operator_id
    handles: dict[str, Any] = {"framework_root": str(deploy_root), "source_layer_landed": True}
    try:
        import_root = get_adapter(framework).source_import_root(str(deploy_root))
        snap = snapshot_source_layer(
            SourceLayer(
                framework_root=deploy_root,
                base_sha=kept.commit,
                rel_paths=[file.path for file in kept.files],
                declared_ops={file.path: "delete" for file in kept.files if file.op == "delete"},
                import_root=import_root,
            ),
            dest_dir=session_dir / "optimization_stack" / "src" / operator_directory_name(operator_id),
            provenance=_CONTROLLER_SOURCE,
        )
    except OSError as error:
        log.warning("KEEP %s committed but its source snapshot could not be written: %s", operator_id, error)
        return handles
    if not snap:
        return handles
    return {
        **handles,
        "source_snapshot": snap["snapshot_dir"],
        "source_manifest": str(Path(snap["snapshot_dir"]) / MANIFEST_NAME),
        "source_snapshot_complete": bool(snap["complete"]),
        "source_import_root": snap["import_root"],
        "target_files": [str(row["rel"]) for row in snap["files"]],
    }


async def _default_validator(
    publication: ControllerPatchPublication,
    deploy_root: Path,
    *,
    session_dir: Path,
    native: CandidateBuilds | None,
) -> dict[str, Any]:
    from .request_handlers import integrate_handler

    return await integrate_handler(
        {
            "kernel_id": publication.operator_id,
            "patch_path": str(publication.patch_path),
            "target_file": str(deploy_root / publication.kernel_path),
            # The patched bytes are read from ``repo`` and deployed at the same relative paths under ``kernel_repo``.
            "repo": str(publication.repo_root),
            "kernel_repo": str(deploy_root),
        },
        session_dir=session_dir,
        preapplied_git_patch=True,
        native=native,
    )


def _refusal(
    publication: ControllerPatchPublication,
    status: str,
    reason: str,
    head_before: str = "",
    **fields: Any,
) -> PatchIntegrationResult:
    """A result carrying the publication's identity, however this run ended for it."""
    return PatchIntegrationResult(
        operator_id=publication.operator_id,
        status=status,
        reason=reason,
        base_commit=publication.base_commit,
        best_commit=publication.best_commit,
        repo_root=str(publication.repo_root),
        integration_head_before=head_before,
        **fields,
    )


@dataclass(frozen=True)
class _Landed:
    """One publication's patch as written into its repository, not yet validated."""

    window: ChangeWindow
    checkout: Checkout
    merge: Merged


class _ControllerIntegration:
    """One sequential pass over a Controller's published patches."""

    def __init__(
        self,
        session_dir: Path,
        validate: PatchValidator,
        persist_keep: Callable[[ControllerPatchPublication, dict[str, Any], _Kept], Awaitable[str]],
        admit_round: RoundAdmission,
        repositories: Mapping[str, RepoBaseline],
    ) -> None:
        self._session_dir = session_dir
        self._validate = validate
        self._persist_keep = persist_keep
        self._admit_round = admit_round
        self._repositories = repositories
        # One base commit, the head it was pinned against and the pin's error per
        # repository, rather than one repository per run.
        self._pins: dict[Path, tuple[str, str, str]] = {}
        # Patches already committed into each repository, so a merge can be held to
        # keeping what they added.
        self._landed: dict[Path, list[tuple[str, Path]]] = {}
        self._rounds_run = 0

    async def integrate(self, publication: ControllerPatchPublication) -> PatchIntegrationResult:
        """Refuse a repository the campaign did not seal, a stale base or uncommitted work on the patch's files,
        then land the patch."""
        repo = publication.repo_root
        declared = self._repositories.get(str(repo))
        if declared is None:
            reason = f"{repo} is not a repository this campaign sealed, so nothing deploys it to the server"
            return _refusal(publication, "skipped_undeclared_repository", reason)
        if repo not in self._pins:
            self._pins[repo] = (declared.commit, *_head_against_base(repo, declared.commit))
        base, pinned_head, pin_error = self._pins[repo]
        if pin_error:
            return _refusal(publication, "skipped_baseline_mismatch", pin_error, pinned_head)
        if publication.base_commit != base:
            reason = f"repository {repo} is pinned to controller base {base} for this integration"
            return _refusal(publication, "skipped_baseline_mismatch", reason)
        text = publication.patch_path.read_bytes().decode("utf-8", "surrogateescape")
        try:
            checkout = checkout_of(repo)
            if checkout is None:
                raise OSError(f"{repo} is not a checkout with a commit")
            # Before the patch is read against them: an edit of the operator's is not a reason the patch conflicts.
            dirty = dirty_paths(checkout, checkout.paths(named_files(repo, text)))
        except OSError as error:
            return _refusal(publication, "skipped_invalid", f"could not inspect integration repository: {error}")
        if dirty:
            reason = f"uncommitted work on the files this patch changes: {', '.join(dirty)}"
            return _refusal(publication, "skipped_dirty_worktree", reason, checkout.head.lower())
        if (stop := self._admit_round(self._rounds_run)) is not None:
            return PatchIntegrationResult(
                operator_id=publication.operator_id, status=stop.error_class, reason=stop.never_started
            )
        landed = await self._land(publication, checkout, text)
        if isinstance(landed, PatchIntegrationResult):
            return landed
        self._rounds_run += 1
        return await self._validate_and_settle(publication, landed)

    async def _change_onto_landed(
        self, publication: ControllerPatchPublication, checkout: Checkout, text: str, scratch: Path
    ) -> Merged | PatchIntegrationResult:
        """The change that lands one publication's patch in its repository, merged onto the patches already landed
        there where they moved its context; or why nothing of it is written. The repository is not written."""
        repo, head = publication.repo_root, checkout.head.lower()
        strict = compute_change(repo, text, scratch / "strict")
        if isinstance(strict, Change):
            return Merged(strict, STRATEGY_STRICT)
        if strict.reason is not Refusal.DOES_NOT_APPLY:
            return _refusal(publication, "reverted_apply_conflict", strict.detail, head)
        if already_applied(repo, text, scratch / "present"):
            return _refusal(publication, ALREADY_PRESENT, f"{repo} already holds this patch", head)
        # Lanes all diff against the pinned base, so every KEEP committed above
        # makes the diffs still queued stale on the files it touched.
        landed = self._landed.get(repo, [])
        merge = await merge_onto(
            repo,
            text,
            scratch / "merge",
            read_base=partial(read_blob, checkout),
            context=LandingContext(
                operator_id=publication.operator_id,
                landed_operator_ids=[operator for operator, _ in landed],
                landed_patches=[patch for _, patch in landed],
                intent=f"{publication.operator_name} in {publication.kernel_path}",
                resolver=deployment_resolver(),
            ),
        )
        if isinstance(merge, MergeRefused):
            return _refusal(publication, "reverted_apply_conflict", strict.detail + merge.note(), head)
        return merge

    async def _land(
        self, publication: ControllerPatchPublication, checkout: Checkout, text: str
    ) -> _Landed | PatchIntegrationResult:
        """Write one publication's patch into its repository through a change window of its own, or say why nothing
        of it is there."""
        repo, head = publication.repo_root, checkout.head.lower()
        with tempfile.TemporaryDirectory(prefix="hyperloom-landing-") as scratch:
            merge = await self._change_onto_landed(publication, checkout, text, Path(scratch))
            if isinstance(merge, PatchIntegrationResult):
                return merge
            if not merge.change.files:
                return _refusal(publication, ALREADY_PRESENT, f"{repo} already holds this patch", head)
            try:
                window = open_window(self._session_dir, _CONTROLLER_SOURCE, publication.operator_id)
            except OSError as error:
                return _refusal(publication, "reverted_apply_failed", f"no change window: {error}", head)
            try:
                window.place(repo, merge.change, merge.strategy, text, publication.operator_id)
            except OSError as error:
                return _refusal(publication, "reverted_apply_failed", str(error) + _undo_note(window), head)
        return _Landed(window, checkout, merge)

    async def _validate_and_settle(
        self, publication: ControllerPatchPublication, landed: _Landed
    ) -> PatchIntegrationResult:
        """Keep a landed patch as a validated commit, or take it back and say why."""
        window, head_before = landed.window, landed.checkout.head.lower()
        try:
            validation = await self._validate(publication)
        except Exception as error:  # isolation boundary: one publication's E2E validation
            log.warning("E2E validation raised for %s: %s", publication.operator_id, error, exc_info=True)
            reason = f"E2E validation raised: {error}" + _undo_note(window)
            return _refusal(publication, "reverted_e2e_failed", reason, head_before)
        except BaseException:
            window.undo()
            raise
        kept = (
            str(validation.get("status") or "ok").lower() == "ok" and str(validation.get("decision")).upper() == "KEEP"
        )
        if not kept:
            reason = str(validation.get("error") or validation.get("decision_reason") or "E2E did not KEEP")
            return _refusal(
                publication, "reverted_e2e_failed", reason + _undo_note(window), head_before, **_measured(validation)
            )

        try:
            keep_commit = _commit_kept_rewrite(window, landed.checkout, publication)
        except OSError as error:
            # Compiled artifacts and the JIT tree come back from the apply
            # manifest first; the local worktree is restored after, because its
            # own backup holds the patched bytes.
            settled = _settle_apply_manifest(validation, kept=False) + _undo_note(window)
            return _refusal(publication, "reverted_commit_failed", str(error) + settled, head_before)

        record_reason = await self._persist_keep(publication, validation, _Kept(keep_commit, window.written()))
        self._landed.setdefault(publication.repo_root, []).append((publication.operator_id, publication.patch_path))
        return _refusal(
            publication,
            "kept",
            record_reason + landed.merge.note() + _settle_apply_manifest(validation, kept=True),
            head_before,
            merge_strategy=landed.merge.strategy,
            keep_commit=keep_commit,
            **_measured(validation),
        )


def _commit_kept_rewrite(window: ChangeWindow, checkout: Checkout, publication: ControllerPatchPublication) -> str:
    """Commit a validated rewrite's files, close its window and return the commit.

    Raises:
        OSError: HEAD does not carry the KEEP; the message says why. The window is still to be undone.
    """
    committed = window.commit(checkout, f"hyperloom: keep KernelForge rewrite {publication.operator_id}")
    if not committed.commit:
        raise OSError("nothing to commit")
    window.accept()
    return committed.commit


def _measured(validation: dict[str, Any]) -> dict[str, float]:
    """The throughput the E2E run reported, as ``PatchIntegrationResult`` fields."""
    return {key: float(validation.get(key) or 0.0) for key in ("new_tput", "gain_pct")}


async def integrate_controller_patches(
    *,
    patches_root: str | Path,
    session: KeepSession,
    repositories: Mapping[str, RepoBaseline],
    validator: PatchValidator | None = None,
    admit_round: RoundAdmission = lambda _rounds_run: None,
) -> ControllerIntegrationSummary:
    """Apply and E2E-validate complete Controller patches in task-priority order.

    Args:
        patches_root: The Controller's published patch directory.
        session: The session every KEEP is recorded into.
        repositories: The sealed repositories by resolved root, the only ones a
            publication may name, each with its base commit and deploy root.
        validator: Runs the E2E decision for one publication; defaults to the
            optimizer's own integrate handler.
        admit_round: Asked before each patch is applied; a stop leaves the patch
            unapplied and unmeasured, recorded under the stop's class.
    """
    layout = ControllerLayout(Path(patches_root).resolve().parent.parent)

    def deploy_root(publication: ControllerPatchPublication) -> Path:
        return repositories[str(publication.repo_root)].deploy_root

    async def persist_keep(
        publication: ControllerPatchPublication,
        validation: dict[str, Any],
        kept: _Kept,
    ) -> str:
        try:
            layer = _committed_source_layer(
                publication,
                deploy_root(publication),
                kept,
                session.session_dir,
                str(session.shared_state.framework or ""),
            )
            keep = _keep_result(publication, deploy_root(publication), validation, kept.commit)
            if session.native is not None:
                _accept_committed_build(session.native, deploy_root(publication), [file.path for file in kept.files])
            await session.record_keep({**keep, **layer})
            session.shared_state.save(Path(session.session_dir))
        except OSError as error:
            log.warning("KEEP %s committed but recording it failed: %s", publication.operator_id, error, exc_info=True)
            return f"Git KEEP committed; SharedState recording failed: {error}"
        return ""

    run = _ControllerIntegration(
        Path(session.session_dir),
        validator
        or (
            lambda publication: _default_validator(
                publication, deploy_root(publication), session_dir=Path(session.session_dir), native=session.native
            )
        ),
        persist_keep,
        admit_round,
        repositories,
    )
    results: list[PatchIntegrationResult] = []
    for patch_dir in _priority_ordered_patch_dirs(layout):
        try:
            publication = load_controller_publication(patch_dir)
        except ControllerPublicationError as error:
            result = PatchIntegrationResult(patch_dir.name, "skipped_invalid", str(error))
        else:
            result = await run.integrate(publication)
        results.append(result)

    kept = sum(result.status == "kept" for result in results)
    reverted = sum(result.status.startswith("reverted_") for result in results)
    # "completed" says the loop ran, which is not the same as the loop having done anything; a patch the repository
    # already holds asked nothing of it.
    refused_any = any(result.status != ALREADY_PRESENT for result in results)
    admitted_nothing = refused_any and kept == 0 and reverted == 0
    return ControllerIntegrationSummary(
        status="no_patch_admitted" if admitted_nothing else "completed",
        results=tuple(results),
        kept_count=kept,
        reverted_count=reverted,
        skipped_count=len(results) - kept - reverted,
    )


__all__ = [
    "ControllerIntegrationSummary",
    "KeepSession",
    "PatchIntegrationResult",
    "integrate_controller_patches",
    "refusal_reasons",
]
