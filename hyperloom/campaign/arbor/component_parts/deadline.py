# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: a run's deadline and its hand-off time, parsed, resolved and moved.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from arbor.component_parts.names import COMPONENT, DEADLINE, HANDOFF, NO_DEADLINE, STATE_FILE, _SESSION_FILE
from arbor.component_parts.config import _read_json, _write_json, block, iso, keeps_by, log, no_deadline


def parse_deadline(value) -> float:
    """An absolute deadline: epoch seconds (a number or a numeric string), or ISO 8601
    with a timezone ("2030-01-01T00:00:00Z"). ValueError otherwise: a deadline with no
    timezone is read differently on every host."""
    if isinstance(value, bool):
        raise ValueError(f"deadline {value!r} is not a time")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        pass
    if s[-1:] in ("Z", "z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        raise ValueError(f"deadline {value!r} is neither epoch seconds nor ISO 8601") from None
    if dt.tzinfo is None:
        raise ValueError(f"deadline {value!r} has no timezone (end it with Z or +hh:mm)")
    return dt.timestamp()


def _positive(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _seconds(b: dict):
    """``component.seconds`` as a bound, or None. MB writes ``"seconds": 0`` for "no end"
    (its agent_onboarding.py), so 0 is no bound, and the run still needs a deadline."""
    s = b.get("seconds")
    return None if s is None or (s == 0 and not isinstance(s, bool)) else s


# ── the deadline ───────────────────────────────────────────────────────────────


def _handoff(b: dict) -> float | None:
    """``component.handoff`` as epoch seconds; None when the block has none, or it does not parse (``config_errors``
    says that)."""
    if b.get("handoff") is None:
        return None
    try:
        return parse_deadline(b["handoff"])
    except ValueError:
        return None


def _first_start(session: Path, rec: dict, now: float) -> float:
    """The first launch's clock: component.json's, else session.json's start, else now."""
    first = rec.get("first_start")
    if not isinstance(first, (int, float)):
        state = _read_json(session / _SESSION_FILE) or {}
        first = state.get("start_epoch") if isinstance(state.get("start_epoch"), (int, float)) else now
    return float(first)


def _config_deadline(config, b: dict, first: float) -> tuple[float | None, str]:
    """The config's own deadline and where it comes from: the earlier of ``deadline`` and ``seconds`` from the
    first start; ``(None, NO_DEADLINE)`` for a run whose host says it has none."""
    candidates = []
    none = no_deadline(config)
    if b.get("deadline") is not None and not none:
        candidates.append((parse_deadline(b["deadline"]), DEADLINE))
    if _seconds(b) is not None:
        candidates.append((first + float(b["seconds"]), f"first start + {float(b['seconds']):.0f} s"))
    if not candidates and not none:
        raise ValueError("component mode needs component.deadline or component.seconds")
    return min(candidates) if candidates else (None, NO_DEADLINE)


def _moved_by_message(rec: dict, config_deadline) -> dict | None:
    """A host's deadline message that still holds: the config's own deadline is the one it moved."""
    moved = rec.get("moved") if isinstance(rec.get("moved"), dict) else None
    was_config = moved.get("config_deadline") if moved else None
    same = (was_config is None and config_deadline is None) or (
        isinstance(was_config, (int, float))
        and config_deadline is not None
        and abs(float(was_config) - config_deadline) <= 1
    )
    if moved and isinstance(moved.get("epoch"), (int, float)) and same:
        return moved
    return None


def resolve_deadline(config, session_dir, now: float | None = None) -> dict:
    """The run's absolute deadline, from the first launch's clock; written to component.json.

    ``deadline`` is absolute. ``seconds`` runs from the FIRST launch, kept in
    component.json, so a resumed run (MB resumes a crash) does not restart the clock;
    with both, the earlier wins. A session whose component.json is gone falls back to
    session.json's start, never to now.

    A run whose host says it has none (``NO_DEADLINE``) has ``deadline_epoch`` and ``deadline`` null, and the
    source ``none``. A host's ``deadline`` message gives such a run one, which holds across a restart as any
    moved deadline does.
    """
    session = Path(session_dir)
    now = time.time() if now is None else now
    b = block(config)
    rec = _read_json(session / STATE_FILE) or {}
    first = _first_start(session, rec, now)
    deadline, source = _config_deadline(config, b, first)
    config_deadline = deadline
    # A host's deadline message (arbor/records/inbox.py, ``move_deadline``) holds across a restart while the config's own
    # deadline is the one it moved; a config that names another deadline since wins.
    moved = _moved_by_message(rec, config_deadline)
    if moved:
        deadline, source = float(moved["epoch"]), f"message {moved.get('by')} (moved from the config's)"
    was = rec.get("deadline_epoch")
    out = {
        "mode": COMPONENT,
        "host": b.get("host", ""),
        "keeps": keeps_by(config),
        "first_start": first,
        "first_start_iso": iso(first),
        "deadline_epoch": deadline,
        "deadline": iso(deadline),
        "source": source,
        "config_deadline_epoch": config_deadline,
        "updated": iso(now),
    }
    if moved:
        out["moved"] = moved
    # The host's hand-off time is this start's own: each job gives its own, and a start without one has none.
    handoff = _handoff(b)
    if handoff is not None:
        out["handoff_epoch"], out["handoff"] = handoff, iso(handoff)
    _write_json(session / STATE_FILE, out)
    if isinstance(was, (int, float)) and deadline is not None and abs(float(was) - deadline) > 1:
        log(f"deadline moved {iso(was)} -> {iso(deadline)} (the config changed; the first start {iso(first)} stands)")
    return out


def move_deadline(session_dir, epoch: float, by: str, now: float | None = None) -> dict:
    """A host's ``deadline`` message (arbor/records/inbox.py): the run's deadline is ``epoch`` from now on, in component.json,
    where every phase cap reads it; ``resolve_deadline`` keeps it across a restart until the config's own deadline
    changes. The record."""
    session = Path(session_dir)
    rec = _read_json(session / STATE_FILE) or {}
    config_deadline = rec.get("config_deadline_epoch", rec.get("deadline_epoch"))
    now = time.time() if now is None else now
    rec.update(
        deadline_epoch=float(epoch),
        deadline=iso(epoch),
        source=f"message {by}",
        updated=iso(now),
        moved={"epoch": float(epoch), "by": by, "at": iso(now), "config_deadline": config_deadline},
    )
    _write_json(session / STATE_FILE, rec)
    log(f"deadline moved to {iso(epoch)} by message {by}")
    return rec


def deadline_of(session_dir) -> float | None:
    rec = _read_json(Path(session_dir) / STATE_FILE) or {}
    v = rec.get("deadline_epoch")
    return float(v) if isinstance(v, (int, float)) else None


def handoff_of(session_dir) -> float | None:
    """The host's hand-off time for this start (``component.handoff``), epoch seconds; None when it gave none."""
    rec = _read_json(Path(session_dir) / STATE_FILE) or {}
    v = rec.get("handoff_epoch")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def earlier(deadline: float | None, handoff: float | None) -> tuple[float | None, str | None]:
    """The time bound that binds, and which: the hand-off time when it comes before the deadline (or there is no
    deadline), else the deadline. A hand-off at or after the deadline never binds. (None, None) without either."""
    if handoff is not None and (deadline is None or handoff < deadline):
        return handoff, HANDOFF
    return deadline, (DEADLINE if deadline is not None else None)


def bound_of(session_dir) -> tuple[float | None, str | None]:
    """The session's binding time bound now, and its name, ``deadline`` or ``handoff`` (``earlier``). The campaign's
    own end is always ``deadline_of``: what plans the campaign's last iterations reads that, never this."""
    return earlier(deadline_of(session_dir), handoff_of(session_dir))
