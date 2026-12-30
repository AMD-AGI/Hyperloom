# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The CLOSE exports: the Recipe KB write-back of the final choice, the session's knowledge and the session breakdown.

They read a blackboard that no longer changes. The write-back goes first, reading the patch and kernel files of the
chosen commit's recipe from the session's blob store, then the blackboard's knowledge steps (the search tree to the
archive, marking the replays of the champions PRELUDE prepared from another image), because the breakdown records both
outcomes next to the chosen commit's recipe and how FINAL chose it. A later CLOSE of a session whose
earlier CLOSE archived its tree (:func:`archived_before`), a resumed session's or a ``final-only``'s, runs none of these steps and reports each as :data:`ARCHIVED_BEFORE`; ``session_breakdown.json``, which also records how the session ended and counts how the merges went and how each met a
conflicting patch from the integrator's merge log, and the stop audit the knowledge steps write land in ``MB-reports/``.

The CLOSE of a session its leg handed over runs none of the knowledge steps either, and reports each as
:data:`NOT_ENDED`: the session goes on in its next leg, and the leg that ends it archives what the whole session
found. The archive keeps what one session wrote once, so a first leg that archived would leave the rest unwritten. So
does the CLOSE of a leg that ended for its time and failed, its stop having left something behind or its FINAL having
ended no step: once a person has seen to it the session can be taken up all the same.

The CLOSE of a leg a stop signal stopped, where a later leg can take the session up, runs none of them for the same
reason, and reports each as :data:`STOPPED_IN_A_LEG`: in a chain of jobs a signal is one more way a leg ends, and the
close that ends the session, a later leg's or a ``final-only``'s, archives what every leg found. Such a session that
nobody takes up is never archived.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from hyperloom_common.jsonio import read_jsonl
from hyperloom.contracts.recipe import RecipeError
from hyperloom.measure.compile import BlobError, BlobStore
from hyperloom_common.kb_store import KBStoreError
from hyperloom.recipe_kb.client import RemoteRecipeClient
from hyperloom.recipe_kb.models import RemoteRecipeValidationError, RemoteWriteResult
from hyperloom.contracts.blackboard.interfaces import Blackboard
from hyperloom.contracts.blackboard.records import BlackboardSnapshot
from hyperloom.contracts.blackboard.vocab import MergeOutcome
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.blackboard.codec import encode
from hyperloom.blackboard.knowledge.breakdown import (
    CloseOutcome,
    SessionEnding,
    SessionPlace,
    build_breakdown,
    write_breakdown,
)
from hyperloom.blackboard.knowledge.recipe_writeback import SKIPPED, BesideRoot, FinalRecipe, publish_final_recipe
from hyperloom.blackboard.knowledge.warm_start import WarmLead
from hyperloom.blackboard.rsi.archive import TreeArchive
from hyperloom.blackboard.rsi.archive import SKIPPED as STEP_SKIPPED
from hyperloom.blackboard.rsi.knowledge_close import CloseStep, CloseTargets, KnowledgeClose, close_knowledge
from hyperloom.scheduling.decisions import stage_reached, stopped_at
from hyperloom.scheduling.final import FinalChoice
from hyperloom.scheduling.integrator import ConflictLoss
from hyperloom.scheduling.prelude import baseline_decision
from hyperloom.session.layout import SessionLayout
from hyperloom.session.image import image_source
from hyperloom.scheduling.checkpoint_tally import CheckpointScope, CheckpointTally, checkpoint_tally
from hyperloom.session.manifest import read_manifest
from hyperloom.scheduling.stops import HANDED_OVER_REASONS, SessionStatus, SessionStopReason

#: CLOSE's Recipe KB status when no Recipe KB is configured.
KB_DISABLED = "disabled"
KB_FAILED = "failed"
#: Why a CLOSE writes no knowledge step: an earlier CLOSE of the session archived its search tree, and the archive and
#: the RSI pools keep what one session wrote once.
ARCHIVED_BEFORE = "an earlier CLOSE of this session archived its search tree"
#: Why the CLOSE of a session its leg handed over writes no knowledge step: the session has not ended.
NOT_ENDED = "the session has not ended: its leg handed it over, and the leg that ends it archives"
#: Why the CLOSE of a leg a stop signal stopped writes no knowledge step, where a later leg can take the session up.
STOPPED_IN_A_LEG = "a signal stopped the session in a leg: the close that ends the session archives"
#: The merge-log fields that name the patches a merge recovered a conflict with, by their key in
#: ``close.merges.conflicts``.
_RECOVERED_CONFLICTS = {"rebased": "rebased_patches", "replaced": "replaced_patches", "resolved": "resolved_patches"}


def knowledge_document(knowledge: KnowledgeClose) -> dict[str, object]:
    """The knowledge steps as JSON-ready data: ``close.knowledge`` of the breakdown and of the CLOSE report alike."""

    return {name: encode(step) for name, step in knowledge.steps().items()}


def step_lines(steps: Mapping[str, CloseStep]) -> list[str]:
    """The CLOSE report's line for each of ``steps``, labelled by its name in ``close.knowledge``, so the report lists
    every step the breakdown records."""

    return [
        f"{name.replace('_', ' ').capitalize()}: {step.status} {step.reason}".rstrip() for name, step in steps.items()
    ]


def archived_before(snapshot: BlackboardSnapshot) -> bool:
    """Whether the archive :data:`~hyperloom.blackboard.rsi.archive.ARCHIVE_ENV` names already holds the
    search tree of the session ``snapshot`` is of: an earlier CLOSE of the session archived it, whatever became of the
    rest of that CLOSE's exports."""

    archive = TreeArchive.from_env()
    return archive is not None and snapshot.profile is not None and archive.holds(snapshot.profile.session_id)


def _recovered_by(row: Mapping[str, Any]) -> tuple[str, ...]:
    """The keys of ``close.merges.conflicts`` the merge of merge-log ``row`` recovered a conflicting patch by."""

    return tuple(key for key, field in _RECOVERED_CONFLICTS.items() if row["detail"][field])


def _cross_image(leads: Sequence[WarmLead]) -> frozenset[str]:
    """The canonical ids of the champions among ``leads`` whose replay PRELUDE prepared from another image."""

    return frozenset(lead.canonical_id for lead in leads if lead.replay is not None and lead.replay.source_image)


def _merge_statistics(merge_log: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    """How the session's merges went, for ``close.merges``, from the integrator's merge log.

    ``attempts`` counts the merge attempts the log records by outcome; the replay of the Recipe KB's champion is no
    merge attempt. ``conflicts`` counts merges: ``seen`` those that met a conflicting patch, then by how it was met --
    a patch the three-way rebase settled (``rebased``), head patches taken out for a candidate's patch rewriting them
    (``replaced``), a patch the model rewrote (``resolved``) -- and those lost to a conflicting patch, by why
    (``lost``). One merge may recover in several ways, and a merge lost to the model may have rebased a patch first.
    """

    merges = [row for row in merge_log if "outcome" in row["detail"]]
    outcomes = Counter(MergeOutcome(row["detail"]["outcome"]) for row in merges)
    recovered = [_recovered_by(row) for row in merges]
    lost = [row["detail"]["lost_to"] for row in merges]
    return {
        "attempts": {outcome.value: outcomes[outcome] for outcome in MergeOutcome},
        "conflicts": {
            "seen": sum(1 for by, lost_to in zip(recovered, lost) if by or lost_to),
            **{key: sum(key in by for by in recovered) for key in _RECOVERED_CONFLICTS},
            "lost": {loss.value: lost.count(loss.value) for loss in ConflictLoss},
        },
    }


@dataclass(frozen=True)
class CloseExports:
    """What CLOSE handed on: the Recipe KB write-back, the knowledge steps, the breakdown file, and what the AgentX
    checkpoint did (``None`` in an InferenceX session)."""

    kb_write_back: RemoteWriteResult
    knowledge: KnowledgeClose
    breakdown: Path
    checkpoint: CheckpointTally | None = None

    def knowledge_steps(self) -> dict[str, CloseStep]:
        """The knowledge steps: the steps the CLOSE report lists."""

        return self.knowledge.steps()

    def knowledge_document(self) -> dict[str, object]:
        """The knowledge steps as JSON-ready data: ``close.knowledge`` of the breakdown and of the CLOSE report alike."""

        return knowledge_document(self.knowledge)


@dataclass(frozen=True)
class ExportSources:
    """What CLOSE exports from: the scheduler's blackboard handle, the repository and the blob store that hold the
    chosen commit's recipe and its files, PRELUDE's warm-start leads, none for a session that stopped before them, and
    an AgentX session's checkpoint (``None`` in an InferenceX session). ``stopped_in_leg`` says that a stop signal
    stopped the leg this run is and that a later leg can take the session up: the CLOSE of such a leg writes no
    knowledge step (:data:`STOPPED_IN_A_LEG`)."""

    blackboard: Blackboard
    repo: ExperimentRepo
    blobs: BlobStore
    warm_leads: tuple[WarmLead, ...]
    checkpoint: CheckpointScope | None = None
    stopped_in_leg: bool = False


class SessionExports:
    """Exports one stopped session into ``layout``.

    ``metric`` is the recorded-value metric and ``budget_seconds`` the session's budget. ``kb_client`` is the Recipe KB
    the final recipe is written back to, ``None`` when none is configured. The archive is the environment's.
    """

    def __init__(
        self,
        layout: SessionLayout,
        sources: ExportSources,
        metric: str,
        budget_seconds: float,
        kb_client: RemoteRecipeClient | None,
    ) -> None:
        self._layout = layout
        self._kb_client = kb_client
        self._blackboard = sources.blackboard
        self._repo = sources.repo
        self._blobs = sources.blobs
        self._warm_leads = sources.warm_leads
        self._checkpoint = sources.checkpoint
        self._stopped_in_leg = sources.stopped_in_leg
        self._metric = metric
        self._budget_seconds = budget_seconds

    async def export(
        self, final: FinalChoice | None, stop_reason: SessionStopReason, status: SessionStatus
    ) -> CloseExports:
        """Write the exports of the session that stopped for ``stop_reason`` and ended ``status``."""

        snapshot = await self._blackboard.snapshot()
        chosen = await self._final_recipe(final)
        kb_write_back = await self._publish(snapshot, chosen)
        decided = baseline_decision(read_jsonl(self._layout.decisions)) is not None
        left = stop_reason in HANDED_OVER_REASONS and chosen is None and decided
        skip = NOT_ENDED if left else await self._unwritten(snapshot)
        if skip is not None:
            skipped = CloseStep(STEP_SKIPPED, skip)
            knowledge = KnowledgeClose(**{step.name: skipped for step in fields(KnowledgeClose)})
        else:
            knowledge = await asyncio.to_thread(self._close_knowledge, snapshot)
        selection = encode(final) if final is not None else None
        stepped = knowledge_document(knowledge)
        merges = _merge_statistics(read_jsonl(self._layout.merges))
        manifest = read_manifest(self._layout.manifest)
        document = build_breakdown(
            snapshot,
            CloseOutcome(
                final=chosen,
                selection=selection,
                kb_write_back=kb_write_back,
                knowledge=stepped,
                merges=merges,
                metric=self._metric,
                ending=self._ending(final, stop_reason, status),
                benchmark_mode=manifest.settings.workload.benchmark_mode,
            ),
            SessionPlace(
                runner_dir=self._layout.logs,
                code_revision=manifest.code_version.git_sha or None,
                claw_session_id=manifest.claw_session_id,
                toolbox_dir=self._layout.toolbox,
                started_at=manifest.started_at,
            ),
        )
        breakdown = write_breakdown(self._layout.reports, document)
        checkpoint = None if self._checkpoint is None else checkpoint_tally(snapshot, self._checkpoint)
        return CloseExports(kb_write_back, knowledge, breakdown, checkpoint)

    async def _unwritten(self, snapshot: BlackboardSnapshot) -> str | None:
        """Why this CLOSE of a session that was not left for a later leg writes no knowledge step, ``None`` for one that
        writes them: an earlier CLOSE archived its tree, or a stop signal stopped the leg and a later leg can take the
        session up."""

        if await asyncio.to_thread(archived_before, snapshot):
            return ARCHIVED_BEFORE
        return STOPPED_IN_A_LEG if self._stopped_in_leg else None

    def _ending(
        self, final: FinalChoice | None, stop_reason: SessionStopReason, status: SessionStatus
    ) -> SessionEnding:
        """How the session ended, by the scheduler's decision log and FINAL's check of the commit it chose."""

        rows = read_jsonl(self._layout.decisions)
        ending = SessionEnding(stop_reason.value, status.value, stage_reached(rows), stopped_at(rows))
        if final is None or (check := final.chosen_check) is None:
            return ending
        return replace(
            ending,
            final_value=check.curve.get(final.primary_conc),
            final_gain_pct=check.gain_pct,
            final_root_value=None if final.root is None else final.root.value,
        )

    async def _final_recipe(self, final: FinalChoice | None) -> FinalRecipe | None:
        """The chosen commit's recipe, whose files the write-back reads from the blob store, with what FINAL measured
        of it beside the root."""

        if final is None or (check := final.chosen_check) is None:
            return None
        chosen, root, beside = check.candidate, final.root, None
        if root is not None and root.reference is not None:
            beside = BesideRoot(check.curve[final.primary_conc], root.reference)
        recipe = await self._repo.read_recipe(chosen.commit)
        source = await asyncio.to_thread(image_source, self._layout)
        return FinalRecipe(chosen.commit, recipe, self._metric, source, self._blobs, beside)

    async def _publish(self, snapshot: BlackboardSnapshot, final_recipe: FinalRecipe | None) -> RemoteWriteResult:
        if self._kb_client is None:
            return RemoteWriteResult(KB_DISABLED, "no Recipe KB client is configured")
        if final_recipe is None:
            return RemoteWriteResult(SKIPPED, "no final choice")
        rule_pack = read_manifest(self._layout.manifest).rule_pack
        try:
            return await asyncio.to_thread(publish_final_recipe, self._kb_client, snapshot, final_recipe, rule_pack)
        except (RecipeError, RemoteRecipeValidationError, KBStoreError, BlobError, OSError) as exc:
            return RemoteWriteResult(KB_FAILED, f"{type(exc).__name__}: {exc}")

    def _close_knowledge(self, snapshot: BlackboardSnapshot) -> KnowledgeClose:
        layout = self._layout
        return close_knowledge(
            snapshot,
            self._metric,
            budget_seconds=self._budget_seconds,
            targets=CloseTargets(receipts=layout.reports, blobs=layout.blobs),
            cross_image=_cross_image(self._warm_leads),
        )


__all__ = [
    "KB_DISABLED",
    "KB_FAILED",
    "ARCHIVED_BEFORE",
    "NOT_ENDED",
    "STOPPED_IN_A_LEG",
    "CloseExports",
    "ExportSources",
    "SessionExports",
    "archived_before",
    "step_lines",
]
