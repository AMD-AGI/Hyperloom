# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom session events``: what a session's journal holds, counted, as one JSON object.

Hyperloom 1.x counted the requests and the responses in its coordinator's database, which is how a run that stood
still was seen: many requests, few responses. 2.0 has no such database. The engine keeps a journal, one entry a
thing that happened, and this counts the entries by what they are:

- ``<kind>:<name>`` for an entry that only says something happened (an iteration started, a change was kept);
- ``<kind>:<name>:<state>`` for one that says how a thing stands (its status, its decision, how it ended).

A run that stands still shows as it did: starts that have no end beside them. The command, its flags and the form
of what it prints are 1.x's; the categories are 2.0's own.

It reads the session and writes nothing.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import state
from hyperloom.frontdoor.session import ENGINE_DIR

#: How many of the journal's last entries are counted, as in 1.x.
WINDOW = 500


def category(entry: dict[str, Any]) -> str:
    """What ``entry`` is counted as."""
    parts = [str(entry.get("kind")), str(entry.get("name"))]
    standing = state.standing(entry)
    if standing is not None:
        parts.append(str(standing))
    return ":".join(parts)


def counts(entries: list[dict[str, Any]], window: int | None = WINDOW) -> dict[str, int]:
    """The count of each category over the last ``window`` of ``entries``; over all of them for ``None``."""
    if window is not None:
        entries = entries[-window:] if window > 0 else []
    return dict(Counter(category(entry) for entry in entries))


def _window(text: str) -> int:
    import argparse

    try:
        window = int(text)
    except ValueError:
        window = -1
    if window < 0:
        raise argparse.ArgumentTypeError(f"a number of entries, 0 or more: {text!r}")
    return window


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="hyperloom session events", description="Count what a session's journal holds, as one JSON object."
    )
    parser.add_argument("session_dir", nargs="?", default=None, help=state.SESSION_HELP)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Count the whole journal (no window).")
    group.add_argument(
        "--limit", type=_window, default=WINDOW, help=f"Count the journal's last N entries (default: {WINDOW})."
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    named = state.named_session(args.session_dir, "hyperloom session events")
    if named is None:
        return 2
    journal = Path(named).expanduser() / ENGINE_DIR / state.JOURNAL
    if not journal.is_file():
        print(f"hyperloom session events: {state.JOURNAL} not found at {journal}", file=sys.stderr)
        return 2
    counted = counts(state.journal(journal.parent), None if args.all else args.limit)
    print(json.dumps(counted, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
