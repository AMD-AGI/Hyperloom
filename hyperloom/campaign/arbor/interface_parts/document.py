# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract: the records a host reads and writes, and the tables of the contract's document.

A part of ``arbor.interface`` (``arbor/interface.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

from arbor.interface_parts.names import (
    ACCOUNT_SCHEMA,
    CHECKPOINT_SCHEMA,
    DECISION_SCHEMA,
    EVENT_SCHEMA,
    EXIT_SCHEMA,
    HEARTBEAT_SCHEMA,
    KEEP_SCHEMA,
    MESSAGE_SCHEMA,
    METRIC_SCHEMA,
    REFUSED_SCHEMA,
    REVIEW_SCHEMA,
    _EXIT_RECORD,
    _REFUSED_RECORD,
)
from arbor.interface_parts.tables import attribution, caller, client, dealing, lanes, launch, skills, timing
from arbor.interface_parts.rows import session
from arbor.interface_parts.validation import schemas


def _host_records_last() -> list:
    """The last of the records a host reads (the list is cut in three for its length alone)."""
    from arbor import checkpoints
    from arbor import component
    from arbor.records import inbox
    from arbor.cli import review

    return [
        (
            f"{component.OUTBOX}/NNNN/{component.KEEP_FILE}",
            KEEP_SCHEMA,
            "keep",
            f"each KEEP; {component.OUTBOX}/{component.LATEST} names the newest",
            [component.COMPONENT],
        ),
        (
            f"{inbox.INBOX}/*.json",
            MESSAGE_SCHEMA,
            "message",
            f"by a host or a person (`arbor send`), each moved to {inbox.INBOX}/{inbox.DONE}/<id>.json once answered",
            list(component.MODES),
        ),
        (
            review.REVIEW_FILE,
            REVIEW_SCHEMA,
            "review",
            f"a new session reaches its review gate: pending while a person's decision is awaited ({review.REVIEW_DOC} "
            "beside it is the document to read), then approved or rejected; host or skipped when no review is held",
            list(component.MODES),
        ),
        (
            f"{checkpoints.DIR}/NNNN.json",
            CHECKPOINT_SCHEMA,
            "checkpoint",
            f"after every pass and every round end, NNNN the iteration; {checkpoints.DIR}/{checkpoints.LATEST} holds "
            "the newest's number. What the next job of a campaign that goes from job to job continues from",
            list(component.MODES),
        ),
    ]


def _host_records_next() -> list:
    """The next of the records a host reads (the list is cut in three for its length alone)."""
    from arbor.records import account
    from arbor import component
    from arbor.records import decisions
    from arbor import lifecycle
    from arbor import metrics

    return [
        (
            component.HEARTBEAT_FILE,
            HEARTBEAT_SCHEMA,
            "heartbeat",
            f"every {component.HEARTBEAT_S} s by a thread, and by the loop at each phase",
            list(component.MODES),
        ),
        (lifecycle.JOURNAL, EVENT_SCHEMA, "event", "each entry, one a line", list(component.MODES)),
        (
            metrics.FILE,
            METRIC_SCHEMA,
            "metric",
            "each record, one a line, as Arbor learns a number: what a turn "
            "spent, and more as the registry grows (`python3 -m arbor metrics --names`)",
            list(component.MODES),
        ),
        (
            account.FILE,
            ACCOUNT_SCHEMA,
            "account",
            "each agent turn's end, one line a turn: every text block the "
            "agent said in it, whole, and nothing of its tools",
            list(component.MODES),
        ),
        (
            decisions.FILE,
            DECISION_SCHEMA,
            "decision",
            "once a pass, after its rows are saved: each choice a turn "
            "declared (`CHOICE:`), and a line of the harness's where a turn that owed one declared none",
            list(component.MODES),
        ),
    ]


def _host_records() -> list:
    """The records a host reads in a session: (file, schema, schema's name, when it is written)."""
    from arbor import component

    return [
        (
            component.EXIT_RECORD,
            EXIT_SCHEMA,
            _EXIT_RECORD,
            "the run ends: every end the exit table names a record for",
            list(component.MODES),
        ),
        (
            component.EXIT_FILE,
            EXIT_SCHEMA,
            _EXIT_RECORD,
            "the same record under a host, its alias",
            [component.COMPONENT],
        ),
        (
            component.REFUSED_RECORD,
            REFUSED_SCHEMA,
            _REFUSED_RECORD,
            "a start is refused (a config that names a session)",
            list(component.MODES),
        ),
        (
            component.REFUSED_FILE,
            REFUSED_SCHEMA,
            _REFUSED_RECORD,
            "the same record under a host, its alias",
            [component.COMPONENT],
        ),
        *_host_records_next(),
        *_host_records_last(),
    ]


def _other_records_last() -> list:
    """The last of the records beside a host's (the list is cut in three for its length alone)."""
    from arbor import directions
    from arbor.collect import kb
    from arbor.collect.kb import layout

    return [
        (directions.FILE, None, None, "the map: its directions, open and closed (a dossier pass's ends `mapped`)"),
        (
            "subfloor.json",
            None,
            None,
            "a campaign that keeps a sub-floor bundle (`subfloor_bundle_pct`): an entry joins for each idea closed "
            "`below_floor` with a `SUBFLOOR` line (the agent's estimate) and for each kernel lane rewrite that served "
            "faster and under the bar, by more than the noise band (`measured: true`); the iteration that serves the "
            "bundle marks the entries it "
            "carried `served`",
        ),
        (
            "knowledge/queries.jsonl",
            None,
            None,
            "each call of the knowledge search made in the session, one a line: `ts`, `iteration`, `chapter` and `turn` "
            "(where it was made from), `verb` (`find`, `get`, `ask`), `query`, `chars` and `seconds`; a `find`'s "
            "`sources`, `hits` and `not_synced`; a `get`'s `cut`; an `ask`'s own fields; `refused` for a call past "
            "the budget; `failed` and `error` for one that returned nothing",
        ),
        (
            "runs/<skill>.json",
            None,
            None,
            "a run skill's last turn in a chapter: `skill`, `chapter`, `iteration`, `status` (`done`, `incomplete`), "
            "`reuse`, `outputs`, `missing`, `seconds`, and `lookups` ({owed, calls, cited, state}) where its turn owed "
            "a knowledge lookup",
        ),
        (
            f"collector/kb/{kb.DOCUMENT}",
            layout.FORMAT,
            None,
            "by `python3 -m arbor.collect kb` (by hand, or an `end` callback): each gated iteration as an Experience",
        ),
    ]


def _other_records_next() -> list:
    """The next of the records beside a host's (the list is cut in three for its length alone)."""
    from arbor.measure import host_platform
    from arbor import objective
    from arbor.cli import payload

    return [
        (
            "workers/<order id>/dropped.json",
            "arbor.dropped/3",
            "dropped",
            "a person says a round's dealt work is dropped (`arbor launch --drop-round`): the launcher marks each of "
            "the round's orders, and the master reads the mark when it takes the round in again",
        ),
        (objective.FILE, None, None, "every start: what the campaign optimizes"),
        (
            host_platform.FILE,
            None,
            None,
            "every start: the host it ran on and how it was tuned, with `wanted` naming each way the host is not "
            "configured as a benchmark wants it",
        ),
        (
            f"{payload.RECORDS_DIR}/NNNN-<command>.json",
            payload.RECORD_SCHEMA,
            None,
            "each command's start, in order: how it was asked for, the command that started it (`by`), who ran it "
            "(`caller`), and, for a command that starts a campaign, `launch`: who launched it (`launcher`) and the "
            "makeup it started with. A command that steers a run (`send`, `pause`, `restore`, `checkpoint`, `review`, "
            "`conflicts`, `repin`) writes one too, once it has acted",
        ),
        (payload.RECORD, payload.RECORD_SCHEMA, None, "the record of the last command that starts work, a copy"),
    ]


def _other_records() -> list:
    """The records beside a host's: (file, schema, when it is written)."""
    from arbor import roles

    return [
        (roles.ORDER_FILE, roles.ORDER_SCHEMA, "work_order", "the master hands a stretch to a worker"),
        (roles.REPORT_FILE, roles.REPORT_SCHEMA, "worker_report", "a worker's stretch ends"),
        (roles.EXIT_FILE, roles.EXIT_SCHEMA, "role_exit", "a master or worker command ends"),
        (
            "integrate/round-<n>/integration.json",
            None,
            "integration",
            "a round's integration (`run --split workers`): each worker's kept tree as it is merged and measured",
        ),
        (
            "integrate/round-<n>/delivered.json",
            "arbor.deliveries/3",
            "deliveries",
            "a launcher gives a round it dealt back to the master (`master --delivered`), once its workers have ended",
        ),
        *_other_records_next(),
        *_other_records_last(),
    ]


def _contract_tables() -> dict:
    """The contract's tables that are each a function of their own: the schemas, the timing, the client, the skills, the lanes, the dealing, the attribution, the session's rows, a launch, a caller, and the metrics."""
    from arbor import metrics

    return {
        "schemas": schemas(),
        "timing": timing(),
        "client": client(),
        "skills": skills(),
        "lanes": lanes(),
        "dealing": dealing(),
        "attribution": attribution(),
        "session": session(),
        "launch": launch(),
        "caller": caller(),
        "metrics": {
            "file": metrics.FILE,
            "schema": METRIC_SCHEMA,
            "kinds": list(metrics.KINDS),
            "units": dict(metrics.UNITS),
            "labels": dict(metrics.LABELS),
            "record": dict(metrics.RECORD),
            "rule": metrics.RULE,
            "registry": "python3 -m arbor metrics --names --json: every metric this Arbor writes, with its "
            "kind, unit, labels and the contract version that first wrote it. The names are not "
            "the contract's vocabulary: a launcher skill does not cite one",
            "reader": "python3 -m arbor metrics --session D [--name N] [--json]: it reads only",
        },
    }


def _journal_says() -> dict:
    """What the contract says of the journal a host follows: its file, its schema and its kinds."""
    from arbor import lifecycle

    return {
        "file": lifecycle.JOURNAL,
        "schema": EVENT_SCHEMA,
        "kinds": list(lifecycle.KINDS),
        "seq": "each entry's line number in the journal, from 1, taken under a lock by every process that "
        "writes it: a host keeps the last it read as its watermark, and reads the lines after it. "
        "An entry written before 2.6 has no `seq`; its line number is its seq.",
    }
