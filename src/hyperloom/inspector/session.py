# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One ``hyperloom run`` session directory as the Inspector reads it, through the readers of the modules that write it.

Every path comes from :class:`~hyperloom_multibranch.scheduling.layout.SessionLayout`; the run's facts from
:func:`~hyperloom_multibranch.scheduling.manifest.read_manifest`; the blackboard from an observer handle on it, which can
write nothing; the scheduler's decisions and the judge's calls from their JSONL logs, tailed. What the page shows of the
blackboard is projected onto the small view models here. Nothing here writes into the session directory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from hyperloom_common.jsonio import read_json_strict
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.local.blackboard import CLAIMS_DIR, SEGMENTS_DIR
from hyperloom_multibranch.blackboard.local.segments import SEGMENT_SUFFIX
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import (
    BaselineRecord,
    BlackboardSnapshot,
    Claim,
    CommittedCommit,
    TestRecord,
)
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.manifest import SessionManifest, read_manifest

log = logging.getLogger(__name__)

#: The name the Inspector's observer handle on the blackboard reads as.
INSPECTOR = "inspector"


@dataclass
class JsonlTail:
    """Yields only complete, new JSONL records; restarts if the file shrinks. ``skipped`` counts the complete lines
    that were no JSON object, each logged once."""

    path: Path
    offset: int = 0
    skipped: int = 0

    def read_new(self) -> list[dict]:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return []
        if size < self.offset:
            self.offset = self.skipped = 0
        if size == self.offset:
            return []
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            chunk = fh.read(size - self.offset)
        end = chunk.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        out = []
        for line in chunk[: end + 1].splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                rec = None
            if isinstance(rec, dict):
                out.append(rec)
            else:
                self.skipped += 1
                log.warning("inspector: skipping a line of %s that is no JSON object", self.path)
        return out


class RequestState(str, Enum):
    """Where a test stands: requested and not yet measured, measured, judged by the gate, or withdrawn unmeasured."""

    IN_FLIGHT = "in_flight"
    MEASURED = "measured"
    JUDGED = "judged"
    WITHDRAWN = "withdrawn"

    @classmethod
    def of(cls, record: TestRecord) -> RequestState:
        if record.withdrawn_at is not None:
            return cls.WITHDRAWN
        if record.result is None:
            return cls.IN_FLIGHT
        return cls.MEASURED if record.judged_at is None else cls.JUDGED


@dataclass(frozen=True)
class TestEntry:
    """One test as the page lists it."""

    __test__ = False

    request_id: str
    branch: str
    kind: str
    purpose: str
    parent_commit: str
    state: RequestState
    requested_at: float
    measured_at: float | None
    judged_at: float | None
    withdrawn_at: float | None
    withdrawal_reason: str
    validity: str | None
    failure_reason: str | None
    conclusion: str | None
    commit_id: str | None

    @classmethod
    def of(cls, record: TestRecord) -> TestEntry:
        request, result = record.request, record.result
        return cls(
            request_id=record.request_id,
            branch=request.branch_id,
            kind=request.kind.value,
            purpose=request.purpose.value,
            parent_commit=request.parent_commit,
            state=RequestState.of(record),
            requested_at=record.requested_at,
            measured_at=record.measured_at,
            judged_at=record.judged_at,
            withdrawn_at=record.withdrawn_at,
            withdrawal_reason=record.withdrawal_reason,
            validity=None if result is None else result.validity.value,
            failure_reason=None if result is None else result.failure_reason,
            conclusion=None if record.conclusion is None else record.conclusion.value,
            commit_id=record.commit_id,
        )


@dataclass(frozen=True)
class ClaimEntry:
    """A claim in force as its holder sees it."""

    holder: str
    parent_commit: str
    status: str
    request_id: str | None
    acquired_at: float
    expires_at: float

    @classmethod
    def of(cls, claim: Claim) -> ClaimEntry:
        key, status = claim.key, claim.status.value
        return cls(claim.holder, key.parent_commit, status, claim.request_id, claim.acquired_at, claim.expires_at)


@dataclass(frozen=True)
class BoardView:
    """What the page shows of the blackboard as it stood at ``at``. ``claims`` is ``None`` for a view of the past: the
    claim files keep only each claim's current generation. Two views of the same facts are equal whenever they were
    taken."""

    at: float = field(compare=False)
    tests: tuple[TestEntry, ...]
    claims: tuple[ClaimEntry, ...] | None
    baseline: BaselineRecord | None
    commits: tuple[CommittedCommit, ...]
    llm_usd: float
    gpu_hours: float
    held_card_hours: float

    @classmethod
    def now(cls, snapshot: BlackboardSnapshot) -> BoardView:
        return cls._of(snapshot, tuple(ClaimEntry.of(claim) for claim in snapshot.claims))

    @classmethod
    def past(cls, snapshot: BlackboardSnapshot) -> BoardView:
        return cls._of(snapshot, None)

    @classmethod
    def _of(cls, snapshot: BlackboardSnapshot, claims: tuple[ClaimEntry, ...] | None) -> BoardView:
        return cls(
            at=snapshot.taken_at,
            tests=tuple(TestEntry.of(record) for record in snapshot.records),
            claims=claims,
            baseline=snapshot.baseline,
            commits=snapshot.committed,
            llm_usd=snapshot.llm_usd,
            gpu_hours=snapshot.gpu_hours,
            held_card_hours=snapshot.held_card_hours,
        )


class RunSession:
    """The readers of one session directory. Only one thread may use an instance: the blackboard handle's fold and its
    segment cache are not locked."""

    def __init__(self, root: Path) -> None:
        self.layout = SessionLayout(Path(root))
        self._board = LocalBlackboard(self.layout.blackboard, Writer(Role.OBSERVER, INSPECTOR))
        self._decisions = JsonlTail(self.layout.decisions)
        self._judge = JsonlTail(self.layout.judge)
        self._unreadable: dict[str, str] = {}

    def manifest(self) -> SessionManifest:
        """The run's manifest; raises as :func:`read_manifest` does."""

        return read_manifest(self.layout.manifest)

    def new_decisions(self) -> list[dict]:
        """The scheduler's decisions written since the last call."""

        return self._decisions.read_new()

    def new_judge_calls(self) -> list[dict]:
        """The judge's exchanges written since the last call."""

        return self._judge.read_new()

    def report(self) -> dict | None:
        """``MB-report.json`` once CLOSE has written it."""

        if not self.layout.report.is_file():
            return None
        return read_json_strict(self.layout.report, require_dict=True)

    def board_now(self) -> BoardView:
        """The blackboard as it stands, claims included."""

        return BoardView.now(asyncio.run(self._board.snapshot()))

    def board_at(self, at: float) -> BoardView:
        """The blackboard as it stood at ``at``."""

        return BoardView.past(asyncio.run(self._board.snapshot_at(at)))

    @property
    def board_last_entry_at(self) -> float | None:
        """When the blackboard's latest entry was written; ``None`` while it holds none."""

        return self._board.last_entry_at

    @property
    def skipped_rows(self) -> int:
        """Rows of the blackboard and of the two logs that could not be read and are not shown."""

        return self._board.skipped_rows + self._decisions.skipped + self._judge.skipped

    def unreadable(self) -> tuple[str, ...]:
        """Why parts of the blackboard cannot be read, one sentence per path, from opening every segment and listing the
        claims folder. The blackboard reads a segment it cannot open as empty and keeps that until the file changes, so
        a path once found stays reported for the life of this reader."""

        for error in _open_failures(self.layout.blackboard):
            self._unreadable.setdefault(
                str(error.filename),
                f"cannot read {error.filename}: {error.strerror}; what it holds is not shown. Fix its permissions and "
                "restart the Inspector.",
            )
        return tuple(self._unreadable.values())


def _open_failures(blackboard: Path) -> Iterator[OSError]:
    segments = blackboard / SEGMENTS_DIR
    try:
        names = sorted(name for name in os.listdir(segments) if name.endswith(SEGMENT_SUFFIX))
    except FileNotFoundError:
        names = []
    except OSError as exc:
        yield exc
        names = []
    for name in names:
        try:
            with (segments / name).open("rb"):
                pass
        except OSError as exc:
            yield exc
    try:
        os.listdir(blackboard / CLAIMS_DIR)
    except FileNotFoundError:
        return  # no claim has been taken yet
    except OSError as exc:
        yield exc


__all__ = ["INSPECTOR", "BoardView", "ClaimEntry", "JsonlTail", "RequestState", "RunSession", "TestEntry"]
