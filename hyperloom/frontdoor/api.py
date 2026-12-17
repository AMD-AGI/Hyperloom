# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One campaign, as a call: for code that arranges campaigns, such as a workflow.

``campaign(argv)`` runs what ``hyperloom optimize <argv>`` runs, in this process, and returns where the session is
and how it ended. It never raises for a run that was refused and never exits the process: the lines a command line
would have printed are in the result.

A caller reads a session through this module and not through its files, whose layout is the front door's own:
``Run.result()`` is the campaign's result in short (``reports/final.json``), ``Run.breakdown()`` the whole record
(``session_breakdown.json``), ``Run.lessons()`` what each iteration tried and what became of it, and
``Run.directions()`` the campaign's map at its end.

``reading(session_dir)`` measures one round of a session's tree with one of its launches and changes nothing, and
``pair(session_dir)`` is two of them: what the campaign began with, then what it kept, and
``readings(session_dir, concs=[...])`` is one launch at several concurrencies on one server
(``hyperloom.frontdoor.reading``). ``sweep(session_dir, concs=...)`` reads those two at each concurrency of a
ladder and leaves the comparison in the session's reports (``hyperloom.frontdoor.sweep``); ``sweep_steps``
lists a sweep's steps and ``sweep_step`` runs one, for a caller that runs each as a job.
``accuracy(session_dir)`` scores those two with the bench's eval and leaves a verdict there
(``hyperloom.frontdoor.accuracy``); ``accuracy_steps`` and ``accuracy_step`` are its steps, as the sweep's.

``merge(onto, add, session_dir=...)`` merges what one finished campaign kept onto what another kept, in a session
of its own that reads as a campaign's at its end (``hyperloom.frontdoor.merge``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, deliver, engine, optimize, session
from hyperloom.frontdoor.accuracy import Accuracy, accuracy
from hyperloom.frontdoor.accuracy import step as accuracy_step
from hyperloom.frontdoor.accuracy import steps as accuracy_steps
from hyperloom.frontdoor.merge import Merge, merge
from hyperloom.frontdoor.reading import Pair, Reading, pair, reading, readings
from hyperloom.frontdoor.sweep import Sweep, sweep
from hyperloom.frontdoor.sweep import step as sweep_step
from hyperloom.frontdoor.sweep import steps as sweep_steps


@dataclass(frozen=True)
class Run:
    """How one campaign ended. ``exit_code`` has ``hyperloom optimize``'s meanings: 0 finished, 1 failed or stopped
    before its end, 2 refused, 3 another process holds the session, 75 handed over at its job's hand-off time."""

    exit_code: int
    #: The session the campaign ran in; ``None`` when the run was refused before a session was made.
    session_dir: Path | None = None
    #: Why the run was refused, one line each; empty when it ran.
    refused: tuple[str, ...] = ()

    @property
    def finished(self) -> bool:
        """Whether the campaign ran to its own end."""
        return self.exit_code == engine.COMPLETED

    @property
    def handed_over(self) -> bool:
        """Whether the campaign was handed over at its job's hand-off time (``hyperloom.frontdoor.jobs``): it has
        not ended, and the same call with ``--resume-from`` carries it on in the next job."""
        return self.exit_code == engine.HANDED_OVER

    def _document(self, name: str) -> dict[str, Any] | None:
        if self.session_dir is None:
            return None
        try:
            document = json.loads((self.session_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return document if isinstance(document, dict) else None

    def result(self) -> dict[str, Any] | None:
        """The campaign's result in short: the baseline, the kept launch's figure and gain, how it stopped. ``None``
        when there is no session, or it left no result."""
        return self._document(deliver.FINAL_JSON)

    def breakdown(self) -> dict[str, Any] | None:
        """The session's whole record, in Hyperloom 1.x's breakdown schema; ``None`` as for ``result``."""
        return self._document(deliver.BREAKDOWN)

    def lessons(self) -> list[dict[str, Any]]:
        """What each iteration tried and what became of it, in order. Each has ``iteration``, ``decision``
        (``KEEP``, ``REVERT``, ``PROBE`` or ``INVALID``), ``change`` and ``reason`` in the agent's own words,
        ``findings``, ``tier``, and ``output_throughput_per_gpu`` (``None`` when nothing was measured). Empty when
        there is no session."""
        return deliver.Records(self.session_dir).lessons() if self.session_dir is not None else []

    def directions(self) -> list[dict[str, Any]]:
        """The campaign's map at its end: each direction with its ``id``, ``title``, ``kind``, ``tier``, ``status``
        (``open``, ``done``, or the word it was closed with), ``why`` it was closed, the ``keeps`` made in it, and its
        ``ceiling`` (the most it could give, in the campaign's words; ``measured`` when made on a profile, with its
        ``rank``).
        Empty when there is no session, or the campaign ended before it made a map."""
        return deliver.Records(self.session_dir).directions() if self.session_dir is not None else []


def has_session(directory: Path | str) -> bool:
    """Whether ``directory`` holds a session of Hyperloom 2.0: one a campaign there would resume, and a new one
    would be refused for."""
    try:
        document = json.loads((Path(directory) / session.MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(document, dict) and document.get("schema") == session.MANIFEST_SCHEMA


def prepare(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> Run:
    """Make the session a campaign from ``argv`` would run in, and run no campaign: its base launch resolved, its
    served tree taken, its configs written. For readings before any campaign (a control and its variants of the start
    launch), and for a campaign started on it later with ``--resume-from``.

    The result is as ``campaign``'s: ``exit_code`` 0 and the session when it was made, 2 and the lines when it was
    refused. Nothing was measured, so ``result()`` is ``None`` and ``lessons()`` is empty.
    """
    try:
        return Run(exit_code=engine.COMPLETED, session_dir=optimize.prepare(list(argv), environ))
    except Refused as refused:
        return Run(exit_code=engine.INVALID, refused=tuple(refused.lines))
    except SystemExit as stopped:
        code = stopped.code if isinstance(stopped.code, int) else engine.INVALID
        return Run(exit_code=code, refused=("the command line was not understood",) if code else ())


def campaign(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> Run:
    """Run one campaign from ``argv``, the arguments of ``hyperloom optimize``, and return how it ended.

    ``environ`` stands for the process's environment when given. A resume is the same call with ``--resume-from``.
    """
    try:
        exit_code, session_dir = optimize.start(list(argv), environ)
    except Refused as refused:
        return Run(exit_code=engine.INVALID, refused=tuple(refused.lines))
    except SystemExit as stopped:  # the parser's own error: a flag Hyperloom never had, or a value it cannot read
        code = stopped.code if isinstance(stopped.code, int) else engine.INVALID
        return Run(exit_code=code, refused=("the command line was not understood",) if code else ())
    return Run(exit_code=exit_code, session_dir=session_dir)


__all__ = [
    "Accuracy", "Merge", "Pair", "Reading", "Run", "Sweep", "accuracy", "accuracy_step", "accuracy_steps", "campaign",
    "has_session", "merge", "pair", "prepare",
    "reading", "readings", "sweep", "sweep_step", "sweep_steps",
]  # fmt: skip
