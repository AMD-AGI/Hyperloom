# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The CLOSE exports: the Recipe KB write-back of the final choice, the session's knowledge and the session breakdown.

They read a blackboard that no longer changes. The write-back goes first, reading the patch and kernel files of the
chosen commit's recipe from the session's blob store, then the blackboard's knowledge steps (the search tree to the
archive, marking the replays of the champions PRELUDE prepared from another image), because the breakdown records both
outcomes next to the chosen commit's recipe and how FINAL chose it; once the search tree is archived, the scheduler's
LLM proposes one change to the scheduling playbook into the pool beside the archive (:func:`author_playbook`) and
curates the RSI lesson pool the knowledge steps published the session's learnings to (:func:`curate_lessons`), steps
that never stop CLOSE; a CLOSE whose knowledge steps archived no tree asks neither. A later CLOSE of a session whose
earlier CLOSE archived its tree (:func:`archived_before`), a resumed session's or a ``final-only``'s, runs none of these steps and reports each as :data:`ARCHIVED_BEFORE`; ``session_breakdown.json``, which also records how the session ended and counts how the merges went and how each met a
conflicting patch from the integrator's merge log, and the knowledge steps' receipts land in ``MB-reports/``.

The CLOSE of a session its leg handed over runs none of the knowledge steps either, and reports each as
:data:`NOT_ENDED`: the session goes on in its next leg, and the leg that ends it archives what the whole session
found. The archive keeps what one session wrote once, so a first leg that archived would leave the rest unwritten.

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
from hyperloom.blackboard.knowledge.recipe_writeback import SKIPPED, FinalRecipe, publish_final_recipe
from hyperloom.blackboard.knowledge.warm_start import WarmLead
from hyperloom.blackboard.rsi.authoring import author_playbook
from hyperloom.blackboard.rsi.lesson_curation import curate_lessons
from hyperloom.blackboard.rsi.archive import ARCHIVED, TreeArchive
from hyperloom.blackboard.rsi.archive import SKIPPED as STEP_SKIPPED
from hyperloom.blackboard.rsi.knowledge_close import CloseStep, CloseTargets, KnowledgeClose, close_knowledge
from hyperloom.scheduling.decisions import stage_reached, stopped_at
from hyperloom.scheduling.final import FinalChoice
from hyperloom.scheduling.integrator import ConflictLoss
from hyperloom.session.layout import SessionLayout
from hyperloom.session.image import image_source
from hyperloom.contracts.llm import Completion
from hyperloom.scheduling.checkpoint_tally import CheckpointScope, CheckpointTally, checkpoint_tally
from hyperloom.session.manifest import read_manifest
from hyperloom.scheduling.stops import SessionStatus, SessionStopReason

#: CLOSE's Recipe KB status when no Recipe KB is configured.
KB_DISABLED = "disabled"
KB_FAILED = "failed"
#: Why a CLOSE writes no knowledge step: an earlier CLOSE of the session archived its search tree, and the archive, the
#: playbook trials and the RSI pools keep what one session wrote once.
ARCHIVED_BEFORE = "an earlier CLOSE of this session archived its search tree"
#: Why the CLOSE of a session its leg handed over writes no knowledge step: the session has not ended.
NOT_ENDED = "the session has not ended: its leg handed it over, and the leg that ends it archives"
#: Why the CLOSE of a leg a stop signal stopped writes no knowledge step, where a later leg can take the session up.
STOPPED_IN_A_LEG = "a signal stopped the session in a leg: the close that ends the session archives"
#: The merge-log fields that name the patches a merge recovered a conflict with, by their key in
#: ``close.merges.conflicts``.
_RECOVERED_CONFLICTS = {"rebased": "rebased_patches", "replaced": "replaced_patches", "resolved": "resolved_patches"}


def knowledge_steps(knowledge: KnowledgeClose, playbook: CloseStep, curation: CloseStep) -> dict[str, CloseStep]:
    """The knowledge steps, the playbook's step and the lesson pool's curation by their names in ``close.knowledge``:
    the steps of the breakdown and of the CLOSE report alike."""

    return {**knowledge.steps(), "playbook": playbook, "lesson_curation": curation}


def knowledge_document(knowledge: KnowledgeClose, playbook: CloseStep, curation: CloseStep) -> dict[str, object]:
    """The :func:`knowledge_steps` as JSON-ready data: ``close.knowledge`` of the breakdown and of the CLOSE report
    alike."""

    return {name: encode(step) for name, step in knowledge_steps(knowledge, playbook, curation).items()}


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
    """What CLOSE handed on: the Recipe KB write-back, the knowledge steps, the proposed change to the scheduling
    playbook, the breakdown file, the curation of the RSI lesson pool, and what the AgentX
    checkpoint did (``None`` in an InferenceX session)."""

    kb_write_back: RemoteWriteResult
    knowledge: KnowledgeClose
    playbook: CloseStep
    breakdown: Path
    curation: CloseStep
    checkpoint: CheckpointTally | None = None

    def knowledge_steps(self) -> dict[str, CloseStep]:
        """The knowledge steps, the playbook's step and the curation: the steps the CLOSE report lists."""

        return knowledge_steps(self.knowledge, self.playbook, self.curation)

    def knowledge_document(self) -> dict[str, object]:
        """The knowledge steps, the playbook's step and the curation as JSON-ready data: the breakdown's
        ``close.knowledge``."""

        return knowledge_document(self.knowledge, self.playbook, self.curation)


@dataclass(frozen=True)
class CloseAuthoring:
    """A completion CLOSE asks to write into the RSI pools, and ``model``, the model it runs on, which the provenance
    of what it writes names."""

    completion: Completion
    model: str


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


@dataclass(frozen=True)
class ExportServices:
    """What CLOSE calls out to: the Recipe KB the final recipe is written back to, ``None`` when none is configured,
    the LLM that proposes a change to the scheduling playbook, and the one that curates the RSI lesson pool, in the
    same shape."""

    kb_client: RemoteRecipeClient | None
    author: CloseAuthoring
    curator: CloseAuthoring


class SessionExports:
    """Exports one stopped session into ``layout``, through ``services``.

    ``metric`` is the recorded-value metric and ``budget_seconds`` the session's budget. The archive is the
    environment's.
    """

    def __init__(
        self,
        layout: SessionLayout,
        sources: ExportSources,
        metric: str,
        budget_seconds: float,
        services: ExportServices,
    ) -> None:
        self._layout = layout
        self._author = services.author
        self._curator = services.curator
        self._kb_client = services.kb_client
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
        skip = await self._unwritten(snapshot, status)
        if skip is not None:
            skipped = CloseStep(STEP_SKIPPED, skip)
            knowledge = KnowledgeClose(**{step.name: skipped for step in fields(KnowledgeClose)})
            playbook = curation = skipped
        else:
            knowledge = await asyncio.to_thread(self._close_knowledge, snapshot)
            if knowledge.archive.status == ARCHIVED:
                playbook = await author_playbook(snapshot, self._ask_author, model=self._author.model)
                curation = await self._curate(snapshot)
            else:
                # An unarchived tree leaves the author nothing to propose from and the curator no lesson of the session.
                playbook = curation = CloseStep(STEP_SKIPPED, knowledge.archive.reason)
        # The playbook author and the curator record their LLM spend after the first snapshot, so the breakdown reads a
        # fresh one, or ``spend.llm_usd`` would miss CLOSE's own calls.
        snapshot = await self._blackboard.snapshot()
        selection = encode(final) if final is not None else None
        stepped = knowledge_document(knowledge, playbook, curation)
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
                session_dir=self._layout.root,
                runner_dir=self._layout.logs,
                code_revision=manifest.code_version.git_sha or None,
                claw_session_id=manifest.claw_session_id,
                toolbox_dir=self._layout.toolbox,
                started_at=manifest.started_at,
            ),
        )
        breakdown = write_breakdown(self._layout.reports, document)
        checkpoint = None if self._checkpoint is None else checkpoint_tally(snapshot, self._checkpoint)
        return CloseExports(kb_write_back, knowledge, playbook, breakdown, curation, checkpoint)

    async def _unwritten(self, snapshot: BlackboardSnapshot, status: SessionStatus) -> str | None:
        """Why this CLOSE writes no knowledge step, ``None`` for one that writes them: the session was handed over,
        an earlier CLOSE archived its tree, or a stop signal stopped the leg and a later leg can take the session up."""

        if status is SessionStatus.HANDED_OVER:
            return NOT_ENDED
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
        return replace(ending, final_value=check.curve.get(final.primary_conc), final_gain_pct=check.gain_pct)

    async def _ask_author(self, system: str, user: str) -> str:
        return (await self._author.completion(system, user)).text

    async def _curate(self, snapshot: BlackboardSnapshot) -> CloseStep:
        """The lesson pool curated by the session's curator, after the knowledge steps published to it."""

        async def ask(system: str, user: str) -> str:
            return (await self._curator.completion(system, user)).text

        return await curate_lessons(snapshot, ask, model=self._curator.model)

    async def _final_recipe(self, final: FinalChoice | None) -> FinalRecipe | None:
        """The chosen commit's recipe, whose files the write-back reads from the blob store."""

        chosen = final.chosen if final is not None else None
        if chosen is None:
            return None
        recipe = await self._repo.read_recipe(chosen.commit)
        source = await asyncio.to_thread(image_source, self._layout)
        return FinalRecipe(chosen.commit, recipe, self._metric, source, self._blobs)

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
            targets=CloseTargets(receipts=layout.reports, judge_transcript=layout.judge, blobs=layout.blobs),
            cross_image=_cross_image(self._warm_leads),
        )


__all__ = [
    "KB_DISABLED",
    "KB_FAILED",
    "ARCHIVED_BEFORE",
    "NOT_ENDED",
    "STOPPED_IN_A_LEG",
    "CloseExports",
    "ExportServices",
    "CloseAuthoring",
    "ExportSources",
    "SessionExports",
    "archived_before",
    "knowledge_document",
    "knowledge_steps",
    "step_lines",
]
