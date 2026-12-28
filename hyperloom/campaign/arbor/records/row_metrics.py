# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a session booked, as metrics: the registry's ``campaign.*``, ``map.*`` and ``time.iteration.*``
(arbor/metrics.py), read from the session's saved state.

Nothing is emitted where a row is booked. A row passes through several hands before it is final (the classifier,
the kept point, the revisit), some rows never pass through the one funnel, and a process that dies between a
booking and its save would leave a metric for a row that was never booked. So ``emit_rows`` reads what is on disk,
``session.json``, and emits each verdict row it has not emitted yet. It keeps its place in a file of its own beside
the metrics (``MARK``), so it can be called as often as anyone likes: at the end of a driver's pass, after an
integration, and once more where a command writes its exit record, which catches a row booked by a path nobody
listed.

- **Each session emits what it books.** A dealt worker's session is its own, and its REVERTs and its iterations
  that were not measured reach the campaign's session only as one row for the stretch. Its records carry ``order``.
- **The campaign's own numbers come from the campaign's session alone** (the master's, or the one process's): the
  bar, the compounded gain, the baseline, the objective, the map. A worker's KEEP is a row in its session and the
  integration's verdict in the master's, and counting both would count it twice.
- **Readings are said as booked,** on the node that measured them. A gain against the baseline goes through the
  row's ``scale`` (arbor/measure/rebaseline.py), which puts it on the scale the baseline was set on, and a ``min``
  objective turns its sign: a gain is positive when the reading is better.
- **The map's counts** are the campaign's map's (``component.map_counts``), also during a kernel stretch, when the
  session's file holds a rewrite's items. Three of them: open, waiting to start, closed. Whether the map is
  exhausted is not a count but a yes or no, which the three say (none open, none waiting, some closed). They are
  written with a row, so a map that changes between two rows is said at the next one: on a real campaign the
  round began 37 s after its map's row, and the file said so 44 minutes later, at the next iteration's row.

- **A row's gain is the same whenever it is emitted.** It is taken against the baseline in force when the row
  was booked, found by walking the rows in order: the BASELINE row's reading, then each confirmed round end's base
  (its ``ROUND_AB`` row, where the baseline and the scale start again). A row emitted late, by a first call on an
  older session or at the exit record, is not set against a baseline from after it. A session with no BASELINE
  row has its first KEEP's reading for one, from that row on: a row before it has no gain, and that KEEP's is 0.
- **The file and the mark travel together.** A checkpoint keeps the metrics file's length, as it does the
  journal's, and the mark's content, as it does the state's (arbor/checkpoints/ ``LOGS``, ``STATE_FILES``): a
  fork gets the file cut back to its checkpoint with the mark of that moment, so it neither repeats a row nor
  skips one. A restore in place leaves the file as it is: iterations run again are new rows with a new time, and
  the file then holds both runs of those iteration numbers, told apart by ``at``.
- **A row amended after it was emitted is not emitted again.** Nothing changes a saved verdict row's decision,
  cause or reading today.

Nothing here changes a row, a verdict or the state, and nothing here raises.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from arbor import metrics, rawline

#: Whether this process has said that its row metrics could not be written: it is said once.
_FAILED = {"said": False}
#: The word of a kept iteration's decision and of its verdict in a row (VERDICTS maps the one to the other).
_KEEP = "KEEP"
_UTF8 = "utf-8"

#: Beside ``metrics.jsonl``: what ``emit_rows`` has emitted, so a row is emitted once.
MARK = "metrics.rows.json"
LOCK = "metrics.rows.lock"
#: The rows that are an iteration's verdict, and how a reader names each. ``INVALID`` is the row's word for an
#: iteration that was not measured.
VERDICTS = {"KEEP": _KEEP, "REVERT": "REVERT", "PROBE": "PROBE", "INVALID": "NOT_MEASURED"}
#: The decisions whose ``metric`` is a reading of the gate's, when it is not zero: a PROBE that served and read
#: neutral books its reading, and one that did not serve books 0.
MEASURED = (_KEEP, "REVERT", "PROBE")
#: How many row keys the mark keeps: a campaign's rows are thousands at most. Past it the oldest keys go, and a row
#: whose key went is written once more, since the session's state still holds it.
KEPT_KEYS = 20000
#: The cause written for a retraction: the row is a KEEP that takes an earlier KEEP back and claims no reading
#: (arbor/state.py ``record_retraction``), and has no cause of its own.
RETRACTION = "retraction"


def order_of(session_dir) -> str | None:
    """The order whose worker this session is (``<master session>/workers/<order id>/session``); None for the
    campaign's own session."""
    path = Path(session_dir)
    return path.parent.name if path.name == "session" and path.parent.parent.name == "workers" else None


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _gain(value: float, base: float, direction: str) -> float | None:
    """``value`` against ``base`` in percent, positive when better; None when ``base`` cannot be divided by."""
    if not base:
        return None
    pct = (base - value) / abs(base) * 100.0 if direction == "min" else (value - base) / abs(base) * 100.0
    return round(pct, 3)


def _key(row: dict) -> str:
    return f"{row.get('iteration')}|{row.get('decision')}|{row.get('ts')}"


def _read(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding=_UTF8))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _in_force(row: dict, in_force: float | None) -> float | None:
    """The baseline in force once ``row`` is read: the BASELINE row's reading, a confirmed round end's base, or,
    where there was none yet, the first KEEP's reading; else the one that was in force. It writes nothing and calls
    no logger: an exit record reads the rows through it."""
    from arbor.measure import rebaseline

    decision = row.get("decision")
    if decision == "BASELINE" and _number(row.get("metric")) is not None:
        return _number(row["metric"])
    if decision == "ROUND_AB" and row.get("verdict") != "reading" and _number(row.get("base_mean")) is not None:
        return _number(row["base_mean"])  # a confirmed round end: the base tree's reading
    if (
        in_force is None
        and decision == _KEEP
        and not isinstance(row.get("retracts"), dict)
        and _number(row.get("metric"))
    ):
        # A session with no baseline row takes its first KEEP's reading as its baseline (arbor/state.py
        # ``_record_keep``): from that row on, and not for a row before it. The state's baseline now is not
        # asked: a later round end has moved it, and a row emitted late would be set against that.
        return rebaseline.on_first_scale(_number(row["metric"]), _number(row.get("scale")) or 1.0)
    return in_force


class _Session(NamedTuple):
    """What every record of a session's rows carries: the order whose worker the session is, and the metric's unit
    and direction."""

    order: str | None
    unit: str | None
    direction: str


def _records(row: dict, baseline: float | None, of: _Session) -> list[tuple]:
    """One verdict row's records: its verdict, its cause and who decided, its reading with its gain against the
    baseline in force, and its wall time. It writes nothing and calls no logger."""
    from arbor.measure import rebaseline

    chapter = row.get("chapter") if isinstance(row.get("chapter"), str) else None
    labels = {
        "iteration": row.get("iteration") if isinstance(row.get("iteration"), int) else None,
        "order": of.order,
        "chapter": chapter,
    }
    out = [("campaign.verdict", VERDICTS[row["decision"]], labels)]
    retraction = isinstance(row.get("retracts"), dict)
    if retraction:
        out.append(("campaign.cause", RETRACTION, labels))
    for name, key in (("campaign.cause", "cause"), ("campaign.by", "by")):
        if isinstance(row.get(key), str) and row[key] and not (retraction and key == "cause"):
            out.append((name, row[key][:200], labels))
    reading = _number(row.get("metric"))
    if row["decision"] in MEASURED and reading:
        out.append(("campaign.metric", reading, labels, of.unit))
        scaled = rebaseline.on_first_scale(reading, _number(row.get("scale")) or 1.0)
        gain = _gain(scaled, baseline, of.direction) if baseline is not None and scaled is not None else None
        if gain is not None:
            out.append(("campaign.gain_baseline_pct", gain, labels))
    wall = _number(row.get("wall_s"))
    if wall is not None and wall >= 0:
        out.append(("time.iteration.wall_s", wall, labels))
    return out


def rows(state: dict, mark: dict, order: str | None) -> tuple[list[tuple], list[str]]:
    """The records for the verdict rows of ``state`` that ``mark`` has not seen, and those rows' keys."""
    seen, out, keys = set(mark.get("rows") or []), [], []
    of = _Session(order, str(state.get("metric_unit") or "") or None, str(state.get("metric_direction") or "max"))
    in_force = None  # the baseline in force at the row being read
    for row in state.get("lessons") or []:
        if not isinstance(row, dict):
            continue
        in_force = _in_force(row, in_force)
        if row.get("decision") not in VERDICTS or _key(row) in seen:
            continue
        keys.append(_key(row))
        seen.add(_key(row))  # two rows with one key are one row, in one call as across two
        out += _records(row, in_force, of)
    return out, keys


def _changed(said: dict, name: str, value) -> bool:
    """Whether ``value`` is news under ``name``: it is something, and not what was last said. It is then what was
    last said (``said``, which the mark keeps)."""
    if value is None or said.get(name) == value:
        return False
    said[name] = value
    return True


def _map_records(counts: dict | None, said: dict) -> list[tuple]:
    """The map's directions by state, when the counts changed since they were last said."""
    if not counts:
        return []
    now = {k: counts.get(k) for k in ("open", "pending", "closed")}
    if not _changed(said, "map", {**now, "round": counts.get("round")}):
        return []
    labels = {"round": counts.get("round") if isinstance(counts.get("round"), int) else None}
    return [
        (f"map.directions.{k}_count", int(v), labels)
        for k, v in now.items()
        if isinstance(v, int) and not isinstance(v, bool)
    ]


def campaign(session_dir, state: dict, mark: dict) -> list[tuple]:
    """The campaign's own records, for the campaign's session: each is written when it is learned and again when it
    changes (``mark`` holds the last said)."""
    from arbor import component
    from arbor.measure import rebaseline

    said, out = mark.setdefault("said", {}), []
    unit = str(state.get("metric_unit") or "") or None
    direction = str(state.get("metric_direction") or "max")
    at = {"iteration": state.get("iteration") if isinstance(state.get("iteration"), int) else None}

    objective = str(state.get("metric_name") or "")
    if objective and _changed(said, "campaign.objective", objective[:200]):
        out.append(("campaign.objective", objective[:200], {}))
    baseline, best = _number(state.get("baseline")), _number(state.get("best_metric"))
    if _changed(said, "campaign.baseline", baseline):
        out.append(("campaign.baseline", baseline, {}, unit))
    if _changed(said, "campaign.best", best):
        out.append(("campaign.best", best, {}, unit))
        scaled = rebaseline.on_first_scale(best, rebaseline.current(state.get("lessons") or [])[0])
        gain = _gain(scaled, baseline, direction) if baseline is not None and scaled is not None else None
        if gain is not None:
            out.append(("campaign.compounded_gain_pct", gain, at))
    return out + _map_records(component.map_counts(session_dir), said)


def emit_rows(session_dir) -> int:
    """Emit what the session has booked and not yet emitted; how many records were written. Never raises: a
    session with no state, a state that does not read, or a mark that cannot be written emits nothing more than
    once. What it cannot do at all it says in one line on standard error, once in a process."""
    from arbor import lifecycle

    try:
        session = Path(session_dir)
        if not (session / "session.json").is_file():
            return 0
        # Two commands can end at once on one session (a driver and a trigger skill's turn): the mark is read and
        # written under a lock, so neither emits what the other just did.
        with (session / LOCK).open("a", encoding=_UTF8) as held:
            locked = lifecycle._lock(held.fileno())
            try:
                state = _read(session / "session.json")
                mark = _read(session / MARK)
                order = order_of(session)
                records, keys = rows(state, mark, order)
                if order is None:
                    records += campaign(session, state, mark)
                if not records:
                    return 0
                # The mark first: a record written twice is worse than one that a crash here leaves unwritten,
                # which the state still holds for whoever reads it.
                mark["rows"] = [*(mark.get("rows") or []), *keys][-KEPT_KEYS:]
                tmp = session / (MARK + ".tmp")
                tmp.write_text(json.dumps(mark) + "\n", encoding=_UTF8)
                tmp.replace(session / MARK)
                return metrics.emit_many(session, records)
            finally:
                if locked:
                    lifecycle._unlock(held.fileno())
    except Exception as exc:  # noqa: BLE001 - a session's metrics never fail what booked them
        # No logger: an exit record ends with this call, and SIGTERM's handler writes one (arbor/rawline.py).
        if not _FAILED["said"]:
            _FAILED["said"] = True
            rawline.write(
                "a session's rows could not be written as metrics; this never fails a run, and is said once",
                prefix="metrics: ",
                exc_info=exc,
                err=True,
            )
        return 0
