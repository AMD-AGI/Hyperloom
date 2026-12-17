# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An autonomous agent's durable keep queue and deadline, including across a restart."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from hyperloom_common.shared_storage import write_shared_text
from hyperloom.specialist.agent_import import KeptChange, Retraction
from hyperloom.specialist.agent_onboarding import ENCODING


@dataclass
class KeepWatch:
    """What a run knows of the agent's keeps: ``root``, the workspace's git commit every keep is read against (the agent
    may commit on top of it); ``seq``, the keeps seen; ``mark``, what the keep file last said of them; ``base``, the
    keeps seen before the agent last started its count over; ``pending``, the latest keep read and not submitted yet;
    ``waiting``, the keeps read after it that go after it, in order: a later keep replaces the one before it unless
    either is a retraction, which goes alone; ``imported``, the request each keep was submitted as, by the keep;
    ``collected``, whether the workspace of an agent that signals no keep was taken ahead of the EXPLORE end; and
    what of the agent's launch the toolbox refused, which every later keep that still runs with it is imported
    without: ``refused_envs``, each variable with the value refused (``None``: the variable left unset), and
    ``refused_args``, server arguments refused as a whole; ``learnt``, for each finding of the agent's ledger the branch
    learnt, the learning it became and a digest of what it said; ``source_unkept``, why the preflight told the agent no
    change to its component's source can land, ``""`` when it told it none; ``submitted``, the keep last submitted while
    its import's outcome is not settled for a requeue, and ``requeue_at``, when its import that measured nothing goes
    again (0: not decided yet); ``requeued``, the keeps whose import went once more, and ``requeue_failures``, how many
    requeued imports in a row measured nothing again; ``until``, the absolute end of a shared slot (0: private cards).
    """

    root: str
    seq: int = 0
    mark: int | str | None = None
    base: int = 0
    pending: KeptChange | None = None
    waiting: list[KeptChange] = field(default_factory=list)
    imported: dict[str, str] = field(default_factory=dict)
    collected: bool = False
    refused_envs: dict[str, str | None] = field(default_factory=dict)
    refused_args: str | None = None
    learnt: dict[str, list[str]] = field(default_factory=dict)
    source_unkept: str = ""
    submitted: KeptChange | None = None
    requeue_at: float = 0.0
    requeued: list[int] = field(default_factory=list)
    requeue_failures: int = 0
    until: float = 0.0

    @classmethod
    def load(cls, path: Path) -> KeepWatch:
        document = json.loads(path.read_text(encoding=ENCODING))
        pending = _kept_from(document.pop("pending"))
        waiting = [_kept(kept) for kept in document.pop("waiting", [])]
        submitted = _kept_from(document.pop("submitted", None))
        return cls(**document, pending=pending, waiting=waiting, submitted=submitted)

    def save(self, path: Path) -> None:
        document = asdict(self)
        if not self.until:
            del document["until"]
        write_shared_text(path, json.dumps(document))

    def enqueue(self, kept: KeptChange) -> None:
        """A cumulative keep replaces the previous one unless either is a retraction. A retraction goes alone,
        measured on the agent's state it undoes a keep of, with no later change carried past the speed gate."""
        queue = [*([self.pending] if self.pending is not None else []), *self.waiting]
        if queue and queue[-1].retracts is None and kept.retracts is None:
            queue.pop()
        queue.append(kept)
        self.pending, self.waiting = queue[0], queue[1:]


def _kept_from(document: dict[str, object] | None) -> KeptChange | None:
    return None if document is None else _kept(document)


def _kept(document: dict[str, object]) -> KeptChange:
    retracts = document.pop("retracts", None)
    return KeptChange(**document, retracts=None if retracts is None else Retraction(**retracts))
