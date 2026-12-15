# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Past sessions' learnings from the Experience KB, for a branch's next decision.

:func:`read_past_learnings` reads the Experience KB's ``multibranch-learning-v1`` schema with this session's conditions,
for the session's one learnings finder (:class:`~hyperloom.blackboard.rsi.lesson_recall.LessonRecall`). Each past learning says whether it was learnt under every one of them (model, GPU, framework,
TP, concurrency, sequence lengths, the compute-partition mode of the cards), whether tests backed it, and whether it
was learnt in the other kind of session:
an AgentX session queries no sequence lengths, so only that label tells it an InferenceX session's learning apart. Each query is read once a session, since a read plans
with an LLM; until some session has published learnings the service does not know the schema, and the read says it is
unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hyperloom_kb import ReadStatus
from hyperloom.contracts.blackboard.records import LearningRecord, SessionProfile
from hyperloom.blackboard.knowledge.experience import DATASET_KEY, PARTITION_KEY, experience_identity
from hyperloom.blackboard.knowledge.recall import (
    WORKLOAD_KEYS,
    ExperienceReader,
    IdentityIndex,
    classify,
    on_its_cards,
)

LEARNING_DECISION = "Choose the next step of one branch of a multi-branch LLM inference optimization session."
LEARNING_OBJECTIVE = "specialist_learning@v1"
LEARNING_CONDITIONS = ("model", "gpu", "framework", "tp", "conc", "isl", "osl", PARTITION_KEY, DATASET_KEY)
MEASURED = "measured"
CACHE_SIZE = 64
AGENTX_SESSION = "AgentX"
INFERENCEX_SESSION = "InferenceX"


@dataclass(frozen=True)
class PastLearning:
    """A past session's learning; ``workload`` names its kind of session when that is not this session's, and
    ``confirmations`` how often later sessions bore it out."""

    experience_id: str
    content: str
    measured: bool
    source_run_id: str
    differing: tuple[str, ...]
    workload: str = ""
    confirmations: int = 0

    def render(self) -> str:
        where = [f"{', '.join(self.differing)} differ"] if self.differing else []
        if self.workload:
            where.append(f"learnt in an {self.workload} session")
        backed = MEASURED if self.measured else "unmeasured"
        borne = f", borne out {self.confirmations} times" if self.confirmations else ""
        said = f"{', '.join(where) or 'same conditions'}, {backed}{borne}"
        return f"- [{self.source_run_id}, {said}] {self.content} [{self.experience_id}]"


def _session_kind(identity: Mapping[str, Any]) -> str:
    """The kind of session conditions were recorded in: an AgentX trace replay has no input length."""

    return INFERENCEX_SESSION if "isl" in identity else AGENTX_SESSION


@dataclass(frozen=True)
class PastLearnings:
    """One read of past sessions' learnings; ``status`` is the read's, ``disabled`` without a KB."""

    status: str
    read_id: str = ""
    items: tuple[PastLearning, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return self.status == ReadStatus.COMPLETED.value


def learning_conditions(profile: SessionProfile) -> dict[str, object]:
    """The conditions a past learning must share with this session to count as learnt under the same ones, the
    compute-partition mode of its cards among them: whole cards unless the session declares them divided."""

    identity = on_its_cards(experience_identity(profile))
    return {key: identity[key] for key in LEARNING_CONDITIONS if key in identity}


def learning_context(profile: SessionProfile, query: str) -> dict[str, Any]:
    """The read context. ``multibranch-learning-v1`` declares the sizes under identity and the read context's
    shape keeps them under workload; the read planner may source them from either, so both hold them."""

    identity = experience_identity(profile)
    return {
        "identity": dict(identity),
        "workload": {key: value for key, value in identity.items() if key in WORKLOAD_KEYS},
        "objective": {"id": LEARNING_OBJECTIVE},
        "observations": {"query": query} if query else {},
    }


def read_past_learnings(
    reader: ExperienceReader | None,
    profile: SessionProfile,
    query: str,
    *,
    limit: int,
    identities: IdentityIndex | None = None,
) -> PastLearnings:
    """Past sessions' learnings for ``query``, each marked by the conditions it differs in and, learnt in the other
    kind of session (AgentX or InferenceX), by that kind; this session's left out."""

    if reader is None:
        return PastLearnings(ReadStatus.DISABLED.value)
    result = reader.read(LEARNING_DECISION, learning_context(profile, query), limit=limit)
    conditions = learning_conditions(profile)
    ours = _session_kind(experience_identity(profile))
    items = []
    for item in result.experiences:
        recalled = classify(item, conditions, identities)
        if recalled.source_run_id == profile.session_id:
            continue
        identity = item.get("identity") or (identities.identity(recalled.experience_id) if identities else {})
        theirs = _session_kind(identity) if identity else ours
        items.append(
            PastLearning(
                recalled.experience_id,
                recalled.change_summary,
                recalled.decision == MEASURED,
                recalled.source_run_id,
                recalled.differing,
                theirs if theirs != ours else "",
            )
        )
    return PastLearnings(
        str(result.status), str(result.read_id), tuple(items), tuple(str(warning) for warning in result.warnings)
    )


@dataclass(frozen=True)
class Notes:
    """The notes that bear on a query in one list, best first, as ``lines``, each ``mine`` when it is this session's;
    which of them are this session's learnings (``here``) and which past sessions' (``past``)."""

    lines: tuple[str, ...] = ()
    here: tuple[LearningRecord, ...] = ()
    past: tuple[PastLearning, ...] = ()
    mine: tuple[bool, ...] = ()

    def logged(self) -> PastLearnings | None:
        """The past sessions' notes as a read the retrieval log records; ``None`` for none."""

        return PastLearnings(ReadStatus.COMPLETED.value, items=self.past) if self.past else None

    def __add__(self, other: Notes) -> Notes:
        return Notes(
            (*self.lines, *other.lines), (*self.here, *other.here), (*self.past, *other.past), (*self.mine, *other.mine)
        )


__all__ = [
    "AGENTX_SESSION",
    "CACHE_SIZE",
    "INFERENCEX_SESSION",
    "LEARNING_CONDITIONS",
    "LEARNING_DECISION",
    "LEARNING_OBJECTIVE",
    "Notes",
    "PastLearning",
    "PastLearnings",
    "learning_conditions",
    "learning_context",
    "read_past_learnings",
]
