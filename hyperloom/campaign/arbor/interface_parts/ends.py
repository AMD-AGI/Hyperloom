# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract: how a run ends: the outcomes, the exit table, and what a host does at each.

A part of ``arbor.interface`` (``arbor/interface.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

from arbor.interface_parts.names import _EXIT_RECORD, _REFUSED_RECORD


# ── what kind of end ──────────────────────────────────────────────────────────

FINISHED, HANDED_OVER, BROKEN, NEEDS_PERSON, RESUMABLE, PAUSED, REFUSED = (
    "finished",
    "handed_over",
    "broken",
    "needs_person",
    "resumable",
    "paused",
    "refused",
)
OUTCOMES: dict[str, str] = {
    FINISHED: "the run ended as it should: take its results",
    HANDED_OVER: "the run did its part and hands the next step on: to the host, a worker or a successor job",
    BROKEN: "the harness stopped itself: what it kept stands, but it did not finish; never read it as finished",
    NEEDS_PERSON: "a person decides before anything continues",
    RESUMABLE: "start the same command again, a bounded number of times: it continues the same session",
    PAUSED: "someone paused it: it continues when asked, never on its own",
    REFUSED: "it never started: fix what it names, and never start it again unchanged",
}

#: Two ends are named as their outcome is: a paused run, a refused start.
_PAUSED_END, _REFUSED_END = PAUSED, REFUSED

#: Every end: (end, exit code or None for any other, outcome, resumable, the record that says it, what a host does).
#: The reasons of the exit record are ``component.REASONS``; the other ends have a code and no reason of their own.
_EXIT = (
    ("done", 0, FINISHED, False, _EXIT_RECORD, "finish the run: a STOP file or --max-iters ended it"),
    (
        "deadline",
        0,
        FINISHED,
        False,
        _EXIT_RECORD,
        "finish the run: the next iteration would not end before the deadline",
    ),
    (
        "map_exhausted",
        0,
        FINISHED,
        False,
        _EXIT_RECORD,
        "finish the run: the map is explored and its update round does not fit",
    ),
    (
        "sigterm",
        0,
        FINISHED,
        False,
        _EXIT_RECORD,
        "it was stopped (a host's SIGTERM, a scheduler's cancel, a person's kill; in both modes): the iteration in flight "
        "is booked NOT MEASURED, the unmeasured streak held; a later start of the session takes its change out of the "
        "tree and queues it for the revisit",
    ),
    ("review_rejected", 0, FINISHED, False, _EXIT_RECORD, "finish the run: the review gate's reviewer rejected it"),
    ("mapped", 0, HANDED_OVER, False, _EXIT_RECORD, "take directions.json and the dossier: a dossier pass set its map"),
    ("ordered", 0, HANDED_OVER, False, _EXIT_RECORD, "run the work order's worker (role_exit.json names it)"),
    (
        "reported",
        0,
        HANDED_OVER,
        False,
        _EXIT_RECORD,
        "fold worker_report.json into the master; after `run --exit-at-handover`, deal it, then start the same command "
        "again",
    ),
    (
        "aborted",
        0,
        BROKEN,
        False,
        _EXIT_RECORD,
        "say it broke, with the record's detail, and its `cause` and `by` when it has them (ABORTED.md has the rest); "
        "never read it as finished. When `another_node` is true, start the same command on another node: it continues "
        "there. `clearable` says whether a `clear` message applies: true, a person puts the cause right, sends "
        "`clear` with what was put right (`python3 -m arbor send --kind clear`), and starts the same command, which "
        "continues; false, the stop has its own way back, which the detail names (`arbor repin` for a moved "
        "validator). A launcher never sends `clear` by itself",
    ),
    (
        "retraction_conflict",
        0,
        NEEDS_PERSON,
        False,
        _EXIT_RECORD,
        "do not import the retracted KEEP; a person resolves RETRACTION_CONFLICT.md",
    ),
    (
        "unreachable",
        "unreachable",
        RESUMABLE,
        True,
        _EXIT_RECORD,
        "the agent's model could not be reached, or from 2.85 answered and refused the agent (a 401, a 403): start "
        "the same command again once it answers (a standalone run exits 0, its record says resumable)",
    ),
    (
        _PAUSED_END,
        _PAUSED_END,
        PAUSED,
        True,
        _EXIT_RECORD,
        "never start it again by itself: the same command continues it when someone asks",
    ),
    (
        _REFUSED_END,
        _REFUSED_END,
        REFUSED,
        False,
        _REFUSED_RECORD,
        "fix what the record and stderr name: the config, or, standalone, a workspace that does not hold the tree the "
        "session kept (`arbor restore` puts it back)",
    ),
    (
        "lease_held",
        "lease_held",
        RESUMABLE,
        True,
        None,
        "another driver holds the session (its session lock, held for a driver's life; or a rolling job's lease): "
        "make sure the other has ended, then start the same command again",
    ),
    (
        "handed_off",
        "handed_off",
        HANDED_OVER,
        False,
        _EXIT_RECORD,
        "the campaign goes on in the next job. Under a host, the hand-off time it gave (`component.handoff`) stopped "
        "the next iteration: in the next job, check the session's latest checkpoint, restore it (`arbor restore`), "
        "then start the same command with that job's hand-off time; Arbor starts no job itself. Standalone, a rolling "
        "job: its successor job continues",
    ),
    (
        "roll_config",
        "roll_config",
        REFUSED,
        False,
        None,
        "a rolling job without its variables (ARBOR_ROLL_*, SLURM_JOB_ID): set them, or do not roll",
    ),
    (
        "stuck",
        "stuck",
        RESUMABLE,
        True,
        None,
        "the phase watchdog ended it: a phase ran past its deadline, its cap plus phase_grace_s (the heartbeat's phase "
        "stuck says which). Treat it as a crash: start the same command again, a bounded number of times; the iteration "
        "in flight is booked NOT MEASURED at that start",
    ),
    (
        "crash",
        None,
        RESUMABLE,
        True,
        None,
        "any other code, or none (a kill, a lost node): start the same command again, a bounded number of times, with a "
        "pause between; an iteration that committed its change and got no verdict is booked NOT MEASURED at that start",
    ),
)


def exit_codes() -> dict[str, int]:
    """Every exit code a run ends with, by name (0: an ending the exit record names)."""
    from arbor import checkpoints, component

    return {
        "ended": 0,
        "refused": component.EXIT_REFUSED,
        "unreachable": component.EXIT_UNREACHABLE,
        "lease_held": component.EXIT_LEASE_HELD,
        "handed_off": component.EXIT_HANDOFF,
        "paused": checkpoints.EXIT_PAUSED,
        "roll_config": component.EXIT_ROLL_CONFIG,
        "stuck": component.EXIT_STUCK,
    }


#: The ends a standalone run exits with another code than a host's run: a model that could not be reached ends a
#: standalone run with 0, its exit record saying it is resumable.
_STANDALONE_CODES = {"unreachable": 0}
#: The exit record's reasons beside a host's (``component.REASONS``): none since 2.41, when ``handed_off`` became a
#: host's too (its hand-off time).
STANDALONE_REASONS: tuple[str, ...] = ()
#: The outcomes that end the campaign itself. Every start that fired ``session_start`` fires ``end``; a reader that
#: waits for the campaign's end (the KB export, arbor/collect/kb; a trigger skill on ``end``) takes only these, and an
#: ``end`` written before 2.3, which has no outcome (``campaign_ended``).
CAMPAIGN_ENDS = (FINISHED, BROKEN, NEEDS_PERSON)


def exit_table() -> list[dict]:
    """``_EXIT`` with each code resolved, and where its record is written."""
    from arbor import component

    codes = exit_codes()
    files = {"exit": component.EXIT_RECORD, "refused": component.REFUSED_RECORD}
    out = []
    for end, code, outcome, resumable, rec, host in _EXIT:
        code = codes[code] if isinstance(code, str) else code
        out.append(
            {
                "end": end,
                "code": code,
                "standalone_code": _STANDALONE_CODES.get(end, code),
                "reason": end if end in component.REASONS or end in STANDALONE_REASONS else None,
                "outcome": outcome,
                "resumable": resumable,
                "record": files.get(rec),
                "host": host,
            }
        )
    return out


_ENDS: dict[str, dict] = {}


def end_of(reason: str) -> dict:
    """The exit table's row for ``reason``; a crash's for a reason the table does not name. Read once per process
    (``component.Run.start`` reads it early): a SIGTERM handler writes the exit record from it."""
    if not _ENDS:
        _ENDS.update((row["end"], row) for row in exit_table())
    return dict(_ENDS.get(reason) or _ENDS["crash"])


def campaign_ended(end: dict) -> bool:
    """An ``end`` event (or an exit record) that ends the campaign: its outcome is one of ``CAMPAIGN_ENDS``, or it has
    none (written before 2.3, when ``end`` fired at the campaign's end only)."""
    outcome = end.get("outcome")
    return outcome is None or outcome in CAMPAIGN_ENDS
