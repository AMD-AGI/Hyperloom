# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor status (--session D | --config C)`` (``arbor.host`` 2.7): where a session is, as one JSON line
(``arbor.status/1``, ``FIELDS``), read from its records. It takes no lock but a test of the session lock's, let go at
once, and changes nothing: a host or a dashboard asks it as often as it likes.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA = "arbor.status/1"
#: What a status says (the contract's ``queries.status``).
FIELDS: dict[str, str] = {
    "running": "a driver holds the session lock now",
    "held_by": "that driver, as it wrote itself (`host pid driver`), or null",
    "mode": "standalone or component, as the session started",
    "iteration": "the last iteration with a verdict (session.json)",
    "keeps": "the KEEPs booked",
    "phase": "the heartbeat's phase: what the run does, `exit` once it ended, `stuck` once the phase watchdog fired",
    "in_flight": "the heartbeat's iteration: the one the phase belongs to",
    "pid": "the driver's process, from the heartbeat",
    "heartbeat_age_s": "seconds since the heartbeat was written (the thread's, every heartbeat_s)",
    "loop_age_s": "seconds since the loop itself last marked a phase",
    "phase_deadline": "past it the phase is stuck (epoch seconds), or null",
    "stuck": "the phase watchdog fired, or a running phase is past its deadline",
    "seq": "the journal's last entry: a host's watermark",
    "messages": "the ids of the inbox's messages still waiting",
    "end": "the last end's exit record (reason, code, outcome, resumable, detail, ts, and cause, by and another_node "
    "when it has them), or null; a start clears it",
    "refused": "the last refused start's reasons, or null",
}


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def status(session_dir, now: float | None = None) -> dict:
    """Where the session is (``FIELDS``)."""
    from arbor import checkpoints, component, interface, lifecycle
    from arbor.records import inbox
    from arbor.version import provenance

    session = Path(session_dir)
    now = time.time() if now is None else now
    beat = component._read_json(session / component.HEARTBEAT_FILE) or {}
    state = component._read_json(session / "session.json") or {}
    lessons = state.get("lessons") if isinstance(state.get("lessons"), list) else []
    holder = checkpoints.driver_holding(session)
    end = component.read_exit(session)
    refused = component._read_json(session / component.REFUSED_RECORD)
    deadline = beat.get("phase_deadline")

    def age(key: str) -> float | None:
        value = beat.get(key)
        return round(now - value, 1) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    stuck = beat.get("phase") == "stuck" or bool(
        holder is not None and isinstance(deadline, (int, float)) and now > deadline
    )
    return {
        "schema": SCHEMA,
        "session": str(session),
        "at": _iso(now),
        "running": holder is not None,
        "held_by": holder,
        "mode": state.get("mode"),
        "iteration": state.get("iteration"),
        "keeps": component.keep_count(lessons),
        "phase": beat.get("phase"),
        "in_flight": beat.get("iteration"),
        "pid": beat.get("pid"),
        "heartbeat_age_s": age("epoch"),
        "loop_age_s": age("loop_epoch"),
        "phase_deadline": deadline,
        "stuck": stuck,
        "seq": lifecycle.last_seq(session),
        "messages": [m["id"] for m in inbox.read(session)[0]],
        "end": (
            {
                k: end.get(k)
                for k in ("reason", "code", "outcome", "resumable", "detail", "ts", "cause", "by", "another_node")
                if k in end
            }
            if isinstance(end, dict)
            else None
        ),
        "refused": refused.get("reasons") if isinstance(refused, dict) else None,
        "interface": interface.ID,
        "arbor": provenance(),
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m arbor status", description="Where a session is, as one JSON line, read from its records."
    )
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--session", help="the session directory")
    where.add_argument("--config", help="the campaign config whose session it is")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    session = args.session
    if session is None:
        from arbor.master import session_of

        try:
            session = session_of(args.config)
        except Exception as exc:  # a config that does not load names no session
            log.debug("the config's session could not be told", exc_info=True)
            print(f"[arbor] status: {exc}", file=sys.stderr)
            return 2
    if not Path(session).is_dir():
        print(f"[arbor] status: no session at {session}", file=sys.stderr)
        return 2
    print(json.dumps(status(session)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
