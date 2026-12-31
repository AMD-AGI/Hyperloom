# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The toolbox's submit log: what survives a restart.

An append-only JSON-lines file, flushed and fsynced per entry. A request is logged before the blackboard hears of it,
its outcome is logged before the blackboard is written, and the entry is settled once the blackboard holds it, so after a
crash every accepted request is in exactly one of three states: waiting to run, measured and waiting to be written, or
settled. Ids are UUID v5 of the campaign id and ``branch/sequence``; the sequence is per branch and is never reused (a submit that failed after it was logged still used its
number), so a restart hands out the numbers it would have.
A torn last line, the trace of a crash mid-write, is cut off the file when it is read back, so the next entry starts
a line of its own.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom_common.shared_storage import open_shared_append

ACCEPTED = "accepted"
OUTCOME = "outcome"
SETTLED = "settled"
ABORTED = "aborted"
RECIPE_DIGEST = "recipe_digest"
_UTF8 = "utf-8"


@dataclass
class LogEntry:
    """Everything the log knows of one request: its document, priority, outcome (once known) and settlement."""

    request_id: str
    branch: str
    sequence: int
    request: Mapping[str, object]
    priority: int
    queued_at: float
    outcome: Mapping[str, object] | None = None
    settled: bool = False
    aborted: bool = False
    #: The digest of the recipe the request measures; empty in an entry logged before it was recorded.
    recipe_digest: str = ""

    @property
    def waiting(self) -> bool:
        return self.outcome is None and not self.aborted

    @property
    def unwritten(self) -> bool:
        return self.outcome is not None and not self.settled and not self.aborted

    def mark(self, record: Mapping[str, object]) -> None:
        """Take what a line of the log after the entry's own says of it: its outcome, or that it is settled or
        aborted."""
        kind = record["type"]
        if kind == OUTCOME:
            self.outcome = record["outcome"]  # type: ignore[assignment]
        elif kind == SETTLED:
            self.settled = True
        elif kind == ABORTED:
            self.aborted = True


def append_line(path: Path, record: Mapping[str, object]) -> None:
    """Append ``record`` to the JSON-lines file ``path`` as one line, flushed and fsynced before this returns. A new
    file is ``664``: the run's next leg, maybe another account of the group, replays and appends to it."""
    with os.fdopen(open_shared_append(path, make_parents=True), "a", encoding=_UTF8) as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def complete_lines(path: Path) -> list[str]:
    """The complete lines of the JSON-lines file ``path``. A torn last line, a write a crash cut short and that was
    never acknowledged, is cut off the file, so the next :func:`append_line` starts a line of its own instead of
    running on into it."""
    with path.open("r+b") as handle:
        data = handle.read()
        end = data.rfind(b"\n") + 1
        if end < len(data):
            handle.truncate(end)
            handle.flush()
            os.fsync(handle.fileno())
    return data[:end].decode(_UTF8).splitlines()


@dataclass
class SubmissionLog:
    """The log in the file ``path`` of the campaign ``campaign_id``, read back when it is opened. Every change is in
    the file before the call that made it returns."""

    path: Path
    campaign_id: str
    _entries: dict[str, LogEntry] = field(default_factory=dict)
    _sequences: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.path.exists():
            self._replay()

    def request_id(self, branch: str, sequence: int) -> str:
        try:
            namespace = uuid.UUID(self.campaign_id)
        except ValueError:
            namespace = uuid.uuid5(uuid.NAMESPACE_URL, f"hyperloom-campaign:{self.campaign_id}")
        return str(uuid.uuid5(namespace, f"{branch}/{sequence}"))

    def next_sequence(self, branch: str) -> int:
        """Reserve the next number of ``branch``; a number is used the moment it is handed out."""

        self._sequences[branch] = self._sequences.get(branch, 0) + 1
        return self._sequences[branch]

    def get(self, request_id: str) -> LogEntry | None:
        return self._entries.get(request_id)

    def entries(self) -> list[LogEntry]:
        return sorted(self._entries.values(), key=lambda entry: entry.queued_at)

    def accept(self, entry: LogEntry) -> None:
        self._entries[entry.request_id] = entry
        record = {
            "type": ACCEPTED,
            "request_id": entry.request_id,
            "branch": entry.branch,
            "sequence": entry.sequence,
            "request": entry.request,
            "priority": entry.priority,
            "queued_at": entry.queued_at,
        }
        if entry.recipe_digest:
            record[RECIPE_DIGEST] = entry.recipe_digest
        append_line(self.path, record)

    def record_outcome(self, request_id: str, outcome: Mapping[str, object]) -> None:
        self._mark({"type": OUTCOME, "request_id": request_id, "outcome": outcome})

    def settle(self, request_id: str) -> None:
        self._mark({"type": SETTLED, "request_id": request_id})

    def abort(self, request_id: str) -> None:
        """The submit failed after it was logged: the id is consumed and nothing will run."""

        self._mark({"type": ABORTED, "request_id": request_id})

    def _mark(self, record: Mapping[str, object]) -> None:
        self._entries[str(record["request_id"])].mark(record)
        append_line(self.path, record)

    def _replay(self) -> None:
        for number, line in enumerate(complete_lines(self.path), start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn line an earlier append ran on into: neither half reads back
            kind, request_id = record["type"], str(record["request_id"])
            if kind == ACCEPTED:
                branch, sequence = str(record["branch"]), int(record["sequence"])
                self._sequences[branch] = max(self._sequences.get(branch, 0), sequence)
                self._entries[request_id] = LogEntry(
                    request_id,
                    branch,
                    sequence,
                    record["request"],
                    int(record["priority"]),
                    float(record["queued_at"]),
                    recipe_digest=str(record.get(RECIPE_DIGEST) or ""),
                )
            elif request_id in self._entries:
                self._entries[request_id].mark(record)
            else:
                raise ValueError(f"{self.path}:{number}: {kind} entry for the unlogged request {request_id}")
