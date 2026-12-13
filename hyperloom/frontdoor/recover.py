# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom recover``: write a session's reports again after a run that ended badly, and say how to go on.

Hyperloom 1.x's command rebuilt the breakdown of a session whose process was killed before it closed. 2.0's is the
same command with the same lines: it says how the session stands, does nothing to one that already looks
complete (``--force`` rebuilds it anyway), and else writes the deliverables again through the front door's own
writer, from the engine's records. Nothing is measured again.

Three lines are 2.0's own, after 1.x's: how the campaign stands, the hours it has run and has left, and the
command that carries it on when it can go on.

1.x's command had a second use: an operator's word that a dead run's processes were gone (``--confirm-stopped``,
``--confirm-scope-gone``, ``--confirmation-reason``), recorded in its task ledger so that a refused resume could go
on. 2.0 keeps no such ledger, and its resume needs no such word: a job that was killed is taken as gone after a
quarter of an hour without a word from it. The three options are refused by name, in one line, before anything is
read.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from hyperloom.frontdoor import deliver, engine, jobs, state
from hyperloom.frontdoor.session import ENGINE_DIR, MANIFEST

#: 1.x's options that record an operator's word in its task ledger, which 2.0 does not keep.
CONFIRMATIONS = ("--confirm-stopped", "--confirm-scope-gone", "--confirmation-reason")
RESUME = "hyperloom optimize --resume-from"
#: 1.x's line for a session it leaves as it is.
COMPLETE = "  -> already complete (close sequence done and breakdown built); pass --force to rebuild anyway."


def refusal(options: list[str]) -> str:
    """The one line that refuses ``options``, 1.x's confirmations a command line gave."""
    named = options[0] if len(options) == 1 else f"{', '.join(options[:-1])} and {options[-1]}"
    return (
        f"hyperloom recover: {named} {'is' if len(options) == 1 else 'are'} not in Hyperloom 2.0, which keeps no "
        f"task ledger: a job that was killed is taken as gone after {jobs.GONE_S / 60:.0f} minutes without a word "
        f"from it, and `{RESUME}` then goes on by itself"
    )


@dataclass(frozen=True)
class Status:
    """How a session stands, as ``hyperloom recover`` finds it."""

    #: The engine wrote the end of the session's last run.
    close_done: bool
    breakdown_exists: bool
    #: The breakdown is there and is not older than that end.
    breakdown_current: bool
    #: How the campaign's last job stands (``jobs.state``); ``None`` before the engine's first launch.
    run: str | None
    outcome: str | None
    reason: str | None

    @property
    def looks_complete(self) -> bool:
        return self.close_done and self.breakdown_current

    def campaign(self) -> tuple[str, bool]:
        """How the campaign stands, in words, and whether it can go on."""
        if self.run == jobs.RUNNING:
            return "its job still runs", False
        if self.run == jobs.HANDED_OVER:
            return "handed over, not ended: the next job carries it on", True
        if self.run == jobs.GONE:
            return f"its last job is gone: it wrote no end, and nothing for {jobs.GONE_S / 60:.0f} minutes", True
        if self.close_done:
            return f"ended: {self.outcome}{f' ({self.reason})' if self.reason else ''}", self.outcome != engine.FINISHED
        if self.run is None:
            return "not started: no job of it has run", True
        return "its last job ended and wrote no end", True


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def status(session_dir: Path, now: float | None = None) -> Status:
    records = deliver.Records(session_dir)
    engine_session = session_dir / ENGINE_DIR
    written, ended = _mtime(session_dir / deliver.BREAKDOWN), _mtime(engine_session / engine.EXIT_FILE)
    # While the job runs, an end the engine wrote is one of its commands', not the job's (``state.end``).
    wrote, standing = state.end(records, now)
    return Status(
        close_done=bool(wrote),
        breakdown_exists=written is not None,
        breakdown_current=written is not None and (not wrote or ended is None or written >= ended),
        run=standing,
        outcome=wrote.get("outcome"),
        reason=wrote.get("reason"),
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="hyperloom recover",
        description="Write a session's reports again after a run that ended badly, and say how its campaign stands. "
        "Exit codes: 0 success, 1 the rebuild failed, 2 invalid arguments.",
    )
    parser.add_argument("--session-dir", default=None, help=state.SESSION_HELP)
    parser.add_argument("--force", action="store_true", help="Rebuild even when the session already looks complete.")
    parser.add_argument("--verbose", "-v", action="count", default=0, help="Taken for 1.x's command line")
    for option in CONFIRMATIONS:
        parser.add_argument(option, default=None, metavar="TEXT", help="Hyperloom 1.x's; refused: 2.0 keeps no ledger")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    given = [option for option in CONFIRMATIONS if getattr(args, option[2:].replace("-", "_")) is not None]
    if given:
        print(refusal(given), file=sys.stderr)
        return 2
    named = state.named_session(args.session_dir, "hyperloom recover")
    if named is None:
        return 2
    session_dir = Path(named).expanduser().resolve()
    if not session_dir.is_dir():
        print(f"ERROR: session dir not found: {session_dir}", file=sys.stderr)
        return 2
    if not (session_dir / MANIFEST).is_file():
        print(f"ERROR: {session_dir} holds no session (no {MANIFEST})", file=sys.stderr)
        return 2

    found = status(session_dir)
    print(f"recover           : {session_dir}")
    print(f"  close_sequence_done={found.close_done} breakdown_exists={found.breakdown_exists}")
    code = 0
    if found.run == jobs.RUNNING and not args.force:
        print("  -> its job still runs and writes the reports at its end; pass --force to write them as it stands now.")
    elif found.looks_complete and not args.force:
        print(COMPLETE)
    else:
        try:
            breakdown, *others = deliver.write(session_dir)
        except Exception as error:  # noqa: BLE001 - 1.x's answer to a rebuild that failed: exit code 1
            print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
            code = 1
        else:
            print(f"  rebuilt breakdown : {breakdown}")
            for path in others:
                print(f"  wrote             : {path}")
    standing, goes_on = found.campaign()
    given, ran, left = state.hours(deliver.Records(session_dir))
    print(f"  campaign          : {standing}")
    # A campaign whose hours are run ends at once when it is carried on, unless it is given more.
    more = "; --extend-hours H on a resume gives it more" if goes_on and left <= 0 else ""
    print(f"  its hours         : {ran:.1f} run of {given:g}, {left:.1f} left{more}")
    if goes_on:
        print(f"  to carry it on    : {RESUME} {session_dir}")
    return code


if __name__ == "__main__":
    sys.exit(main())
