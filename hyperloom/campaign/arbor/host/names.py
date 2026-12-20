# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The contract's names as the reference client reads them, and how a call's keywords are held to their names.

A part of the reference client (``arbor.host``), which gives every name here back: import from there. Like the
rest of the client it needs the Python standard library alone and imports nothing of Arbor's outside this folder.
"""

from __future__ import annotations



#: An exit's reason and its outcome, as the contract's exit table names them.
_REFUSED = "refused"
_RESUMABLE = "resumable"
_UTF8 = "utf-8"

# The contract's names, as this client reads them (Arbor's tests hold each to the contract).
EXIT_RECORD, EXIT_ALIAS = "exit.json", "component_exit.json"
REFUSED_RECORD, REFUSED_ALIAS = "refused.json", "component_refused.json"
#: How a master or worker command ended its side (arbor.role_exit/3), and the command each outcome is followed by.
ROLE_EXIT = "role_exit.json"
ROLE_NEXT = {("master", "ordered"): "worker", ("worker", "reported"): "master"}
#: The review gate's record and the document a person reads (arbor.review/1), and the record's statuses: a decision is
#: awaited (the first), it was decided (the next two), or no review is held (the last two).
REVIEW_RECORD, REVIEW_DOC = "review.json", "REVIEW.md"
#: A session's checkpoints (arbor.checkpoint/2): the directory, the file that names the newest by its number, and
#: the session's own state, whose iteration a checkpoint is held against.
CHECKPOINTS, CHECKPOINT_LATEST, STATE = "checkpoints", "LATEST", "session.json"
REVIEW_STATUSES = ("pending", "approved", "rejected", "host", "skipped")
HEARTBEAT = "heartbeat.json"
JOURNAL = "lifecycle.jsonl"
INBOX, DONE = "inbox", "done"
OUTBOX, LATEST, KEEP_FILE = "keeps", "LATEST", "keep.json"
#: What each KEEP snapshot holds beside its keep.json.
KEEP_FILES = ("change.patch", "served.patch", "config.json")
MESSAGE_SCHEMA, KEEP_SCHEMA = "arbor.message/1", "arbor.keep/1"
KINDS = ("stop", "pause", "cancel", "note", "verdict", "deadline", "review", "conflict", "clear")
#: The answers that settle a message; ``pending`` says it was read and waits for its moment.
FINAL = ("applied", "refused", "expired")
#: The outcomes that end the campaign itself (an ``end`` with another outcome ends one command of it).
CAMPAIGN_ENDS = ("finished", "broken", "needs_person")
EXIT_CODES = {"ended": 0, "refused": 2, "unreachable": 3, "stuck": 70, "lease_held": 73, "handed_off": 75,
              "paused": 76, "roll_config": 78}
#: The ends that write no exit record, by their code: (end, outcome, resumable).
UNRECORDED: dict[int, tuple[str, str, bool]] = {70: ("stuck", _RESUMABLE, True), 73: ("lease_held", _RESUMABLE, True),
                                                78: ("roll_config", _REFUSED, False)}
#: An end whose record is missing, by its code; any other code (or none) is a crash's.
BY_CODE: dict[int, tuple[str, str, bool]] = {2: (_REFUSED, _REFUSED, False), 3: ("unreachable", _RESUMABLE, True),
                                             75: ("handed_off", "handed_over", False), 76: ("paused", "paused", True)}
CRASH: tuple[str, str, bool] = ("crash", _RESUMABLE, True)
#: How often the heartbeat's thread rewrites it; twice that without a write, and the process is gone.
HEARTBEAT_S = 300


def _by_keyword(function: str, takes: type, given: dict):
    """The keyword-only arguments of ``function`` as a host gave them: ``takes``, the frozen dataclass of their
    names and defaults, made from ``given``. A name the function does not have is refused in the words Python
    itself uses for it, so a misspelt keyword is no more silent than it was when the names stood in the
    signature. For the functions a host calls, and no other."""
    for name in given:
        if name not in takes.__dataclass_fields__:
            raise TypeError(f"{function}() got an unexpected keyword argument {name!r}")
    return takes(**given)
