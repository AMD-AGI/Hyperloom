# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom session state``: where a session stands, in the lines Hyperloom 1.x printed.

1.x summarized its coordinator's ``state.json``. 2.0 has no such file: the engine keeps the session's records under
``engine/``, and this reads them. The lines keep 1.x's keys, their order and their ``key: value`` form, so that
what read them still does. A key 2.0 has no fact for is printed as ``None``, which is what 1.x printed for a value
that was missing. Six lines follow that are 2.0's own (``run``, ``outcome``, ``iteration``, ``keeps``,
``hours_run``, ``hours_left``), and then the journal's last events under 1.x's own heading.

It reads the session and writes nothing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import deliver, flags, jobs
from hyperloom.frontdoor.session import ENGINE_DIR, MANIFEST

#: The engine's journal: one JSON object a line, in the order things happened.
JOURNAL = "lifecycle.jsonl"
#: How many of the journal's last entries are printed, as in 1.x.
LIFECYCLE_LIMIT = 12
#: The phase of a session whose engine wrote its end, as the final report names it.
CLOSED = "CLOSED"
_DETAIL_CHARS = 80
#: The help of a command's session directory, which may be left out.
SESSION_HELP = f"The session directory. Defaults to ${deliver.ENV_SESSION}."


def named_session(given: str | None, command: str) -> str | None:
    """The session directory ``command`` was given, else the one Hyperloom 1.x's launcher pinned in the
    environment, for a script that still sets it. ``None``, with one line said, when neither names one."""
    named = given or os.environ.get(deliver.ENV_SESSION, "").strip()
    if not named:
        print(f"{command}: name the session directory (or set ${deliver.ENV_SESSION})", file=sys.stderr)
        return None
    return named


def _read(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def journal(engine_session: Path) -> list[dict[str, Any]]:
    """The journal's entries that read, in order. A line that is no JSON object is passed over: a line being
    written while this reads is half a line."""
    try:
        text = (engine_session / JOURNAL).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    entries = []
    for line in text.split("\n"):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def standing(entry: dict[str, Any]) -> Any:
    """How the thing a journal entry speaks of stands: its status, its decision or how it ended. ``None`` for an
    entry that only says something happened."""
    return entry.get("status") or entry.get("decision") or entry.get("outcome") or None


def event_line(entry: dict[str, Any], number: int) -> str:
    """One journal entry as 1.x printed a lifecycle event:
    ``#<seq> <label> [<phase>] <status>[ [<detail>]][ -> key=value ...]``."""
    seq = entry.get("seq", number)
    line = f"#{seq} {entry.get('name')} [{entry.get('kind')}] {standing(entry) or '-'}"
    detail = entry.get("detail")
    if detail:
        line += f" [{str(detail)[:_DETAIL_CHARS]}]"
    facts = [f"{key}={entry[key]}" for key in ("iteration", "reason", "metric", "code") if entry.get(key) is not None]
    return line + (f" -> {' '.join(facts)}" if facts else "")


def _current_best(records: deliver.Records) -> dict[str, Any] | None:
    """The tree the campaign stands on, under the names of the final report; ``None`` before any measurement."""
    if not records.session.get("baseline"):
        return None
    final = records.final()
    return {
        "throughput": final.get(records.graded_on),
        "accuracy": final.get("accuracy"),
        "gain_pct": records.gain_pct(),
    }


def run(engine_session: Path, ended: bool, now: float | None = None) -> str | None:
    """How the campaign's last job stands (``jobs.state``) in a session whose engine wrote its end or did not
    (``ended``). ``None`` before the engine's first launch, when there is no job to speak of."""
    launched = ended or (engine_session / jobs.LAUNCHER / jobs.RECORD).is_file()
    return jobs.state(engine_session, now) if launched else None


def hours(records: deliver.Records) -> tuple[float, float, float]:
    """The campaign's hours: what it was given (its ``--max-hours`` and each grant of ``--extend-hours`` since),
    what it has run, and what is left. They are counted in the time the campaign runs, as a resume counts them."""
    manifest = records.manifest
    grants = [grant for grant in manifest.get("extended") or [] if isinstance(grant, dict)]
    given = float((manifest.get("campaign") or {}).get("max_hours") or flags.DEFAULT_MAX_HOURS)
    given += sum(float(grant.get("hours") or 0.0) for grant in grants)
    ran = jobs.ran_s(records.engine) / 3600.0
    return given, ran, max(0.0, given - ran)


def end(records: deliver.Records, now: float | None = None) -> tuple[dict[str, Any], str | None]:
    """The end the engine wrote of the campaign's last job, and how that job stands (``run``).

    A job runs several of the engine's commands, one after the other, and each writes its own end before the next
    starts. While the job runs, such a record is a command's and not the job's: none is given, and the session is
    not closed."""
    standing = run(records.engine, bool(records.exit), now)
    return ({} if standing == jobs.RUNNING else records.exit), standing


def lines(session_dir: Path, shown_as: str, lifecycle_limit: int = LIFECYCLE_LIMIT) -> list[str]:
    """The lines of ``hyperloom session state`` for ``session_dir``, which is printed as ``shown_as``."""
    records = deliver.Records(session_dir)
    engine_session = session_dir / ENGINE_DIR
    heartbeat = _read(engine_session / jobs.HEARTBEAT)
    wrote, standing = end(records)
    ended = bool(wrote)
    out = []
    if records.manifest:
        out.append(f"session_id: {records.manifest.get('session_id')}")
    out.append(f"session_dir: {shown_as}")
    out.append(f"stop_reason: {wrote.get('reason')}")
    out.append(f"baseline_tput: {records.baseline().get('output_throughput') if records.session else None}")
    # 2.0 runs no validation round after the campaign: the final report says the same.
    out.append("cumulative_gain_validated: None")
    out.append(f"current_best: {_current_best(records)}")
    out.append("last_trace_analyze: None")
    out.append("explore_last_round: None")
    out.append(f"phase: {CLOSED if ended else heartbeat.get('phase')}")
    # 2.0's own: how the campaign's last job stands, and how far the campaign is.
    out.append(f"run: {standing}")
    out.append(f"outcome: {wrote.get('outcome')}")
    iteration = records.session.get("iteration")
    out.append(f"iteration: {heartbeat.get('iteration') if iteration is None else iteration}")
    out.append(f"keeps: {len(records.keeps())}")
    _given, ran, left = hours(records)
    out.append(f"hours_run: {ran:.2f}")
    out.append(f"hours_left: {left:.2f}")
    entries = journal(engine_session)
    limit = max(0, lifecycle_limit)
    shown = entries[-limit:] if limit else []
    out.append("")
    out.append(f"--- lifecycle (last {len(shown)} of {len(entries)}) ---")
    first = len(entries) - len(shown) + 1
    out += [event_line(entry, first + index) for index, entry in enumerate(shown)]
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="hyperloom session state", description="Summarize where a session stands, from the engine's records."
    )
    parser.add_argument("session_dir", nargs="?", default=None, help=SESSION_HELP)
    parser.add_argument(
        "--lifecycle-limit",
        type=int,
        default=LIFECYCLE_LIMIT,
        help=f"Number of recent journal events to print (default: {LIFECYCLE_LIMIT}).",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    named = named_session(args.session_dir, "hyperloom session state")
    if named is None:
        return 2
    session_dir = Path(named).expanduser()
    if not (session_dir / MANIFEST).is_file():
        print(f"hyperloom session state: {session_dir} holds no session (no {MANIFEST})", file=sys.stderr)
        return 2
    print("\n".join(lines(session_dir, named, args.lifecycle_limit)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
