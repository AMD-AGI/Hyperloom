# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: how long the next iteration takes, and whether it starts.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

from arbor.component_parts.names import (
    DEADLINE,
    DEADLINE_MARGIN_S,
    HANDED_OFF,
    HANDOFF,
    _CONFIG_ATTR,
    _DEADLINE_REASON,
    _HOUR_MIN,
    _ITERATION,
    _MINUTE_S,
    _MINUTE_S_FLOAT,
    _QUARTER_HOUR_MIN,
)
from arbor.component_parts.config import _raw_log, iso
from arbor.component_parts.deadline import earlier


#: Never used in a signal handler or in the watchdog's last step: there ``_raw_log`` writes, with no lock.
# The entry's name, as before the module was a package: a part's own would be another logger.
_logger = logging.getLogger("arbor.component")


# ── the iteration gate ─────────────────────────────────────────────────────────

#: How long the next iteration is taken to be: with nothing measured, a default; else a quantile of the last
#: iterations of its kind times a factor, never under a floor. An overrun loses the iteration; an early stop only
#: idles. A rolling chain's settings start from these (arbor/cluster/handoff.py).
ESTIMATOR = {
    "est_default_min": _HOUR_MIN,
    "est_floor_min": _QUARTER_HOUR_MIN,
    "est_window": 8,
    "est_quantile": 0.75,
    "est_factor": 1.15,
}


def nearest_rank(xs: list[float], q: float) -> float:
    """The ``q`` quantile of ``xs``, by the nearest rank."""
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def _estimator() -> dict:
    """The iteration estimator's settings."""
    return dict(ESTIMATOR)


#: The kinds of iteration an estimate tells apart: a chapter's own (its skills run in turns of their own: the
#: dossier, the map, a round's end), one that carries a kernel lane's forge (arbor/forge.py), and any other.
CHAPTER_KIND, ITERATION_KIND, FORGE_KIND = "chapter", _ITERATION, "forge"
#: A forge's iteration with none measured, in minutes: a forge's own default bound and an ordinary iteration's.
FORGE_FIRST_MIN = 180.0
#: A forge shorter than this, in seconds, is no sample of a forge: it read a result it already had (a rewrite's S3
#: after its S2, with the default forge), or ended before it began.
FORGE_SAMPLE_S = 600.0
#: The basis of a forge's estimate with none measured. It is not ``default``: a guessed iteration refuses no
#: start, and a forge's bound is no guess. Started with less time than its bound, a forge spends a card and its
#: model use and keeps no kernel.
FORGE_BASIS = "the forge's bound and a turn"


def chapter_row(row: dict) -> bool:
    """Whether a row is a chapter's own iteration: it says so (``chapter``), and one written before that field
    says it in its change (``chapter map: ...``)."""
    return bool(row.get("chapter")) or str(row.get("change") or "").startswith("chapter ")


def forge_row(row: dict) -> bool:
    """Whether a row is an iteration a forge worked in (its ``forge`` says how it ended, and for how long): hours,
    where the lane's other iterations are an agent's turn long. One whose forge says it only read a result is not,
    whatever its length; nor is one that took under ``FORGE_SAMPLE_S``, the rule for a row written before the
    forge could say so."""
    note = row.get("forge")
    if (
        not isinstance(note, dict)
        or note.get("status") not in ("done", "failed", "timeout", "stuck")
        or note.get("pinned") is not None
        or note.get("read") is True
    ):
        return False  # it read a result: a pinned one, or its command says it ran no campaign (``read``)
    seconds = note.get("seconds")
    return not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds >= FORGE_SAMPLE_S


def kind_of(row: dict) -> str:
    """A row's kind for the estimate."""
    return CHAPTER_KIND if chapter_row(row) else FORGE_KIND if forge_row(row) else ITERATION_KIND


def iteration_walls(lessons, kind: str | None = None) -> list[float]:
    """Iteration wall times in seconds, oldest first: each gate row's ``wall_s`` (arbor/state.py). ``kind``: only
    the iterations of that kind (``kind_of``); every one without."""
    rows = [
        l
        for l in lessons or []
        if isinstance(l, dict)
        and isinstance(l.get("wall_s"), (int, float))
        and not isinstance(l.get("wall_s"), bool)
        and l["wall_s"] > 0
        and (kind is None or kind_of(l) == kind)
    ]
    rows.sort(key=lambda l: l.get("ts") or 0)
    return [float(l["wall_s"]) for l in rows]


def forge_first_s(lessons, config: dict | None = None) -> float:
    """A forge's iteration with none measured, in seconds: the forge's own bound (the config's ``forge.minutes``,
    arbor/forge.py; its default without a config) and one ordinary iteration by the session's estimate. With the
    default bound and no ordinary iteration measured that is ``FORGE_FIRST_MIN``. A fixed three hours held a forge
    of two back with 176 minutes left, in a session whose turns took twenty."""
    turn = estimate(lessons, ITERATION_KIND)[0]
    try:
        from arbor import forge

        return _MINUTE_S_FLOAT * float(forge.settings(config or {})["minutes"]) + turn
    except Exception:  # without the forge's settings, the default bound
        _logger.debug("the forge's settings could not be read for an estimate", exc_info=True)
        return (FORGE_FIRST_MIN - _estimator()["est_default_min"]) * _MINUTE_S_FLOAT + turn


def estimate(lessons, kind: str | None = None, config: dict | None = None) -> tuple[float, str]:
    """The next iteration's length: the 75th percentile of the last 8 iterations x 1.15,
    at least 15 minutes; 60 minutes with none measured (the rolling handoff's rule).

    ``kind``: the kind of the next iteration (``next_kind``); the sample is then the iterations of that kind. A
    dossier's own iteration takes hours and the ones after it minutes: taken as one sample, a session whose only
    iteration was its dossier's read every next one as hours long. Every check that an iteration fits asks by kind:
    a host's deadline and its hand-off time (``gate``), a standalone run's budget, a rolling job's wall, a revisit.
    An iteration that carries a forge is a kind too: with none measured, the forge's bound and one ordinary
    iteration (``forge_first_s``; ``config``: the campaign's, for the bound it states)."""
    cfg = _estimator()
    xs = iteration_walls(lessons, kind)[-cfg["est_window"] :]
    if not xs:
        if kind == FORGE_KIND:
            return forge_first_s(lessons, config), FORGE_BASIS
        return cfg["est_default_min"] * _MINUTE_S_FLOAT, "default"
    q = nearest_rank(xs, cfg["est_quantile"])
    est = max(cfg["est_floor_min"] * _MINUTE_S_FLOAT, cfg["est_factor"] * q)
    basis = f"q{int(cfg['est_quantile'] * 100)} of {len(xs)} x{cfg['est_factor']}"
    if kind == FORGE_KIND:
        # A forge that ended early (it kept nothing, or was cut) makes the sample short, and the next one would
        # be started with as little, under the length at which a forge does anything. It is never taken for
        # shorter than the least a forge starts with.
        least = forge_least_s(lessons, config)
        if least > est:
            return least, f"{basis}, held to the forge's least"
    return est, basis


def forge_least_s(lessons, config: dict | None = None) -> float:
    """The shortest an iteration that carries a forge can be, in seconds: the least bound a forge starts with
    (arbor/forge.py ``least_seconds``) and one ordinary iteration by the session's estimate; 0 when the campaign's
    forge has no least, or when the caller did not say which campaign's forge it is."""
    if config is None:
        return 0.0
    try:
        from arbor import forge

        least = float(forge.least_seconds(config))
    except Exception:  # a least that cannot be read holds nothing back
        _logger.debug("the forge's least time could not be read", exc_info=True)
        return 0.0
    return least + estimate(lessons, ITERATION_KIND)[0] if least > 0 else 0.0


def next_kind(campaign, state, session_dir, arbor_root) -> str | None:
    """Whether the next iteration is a chapter's own (``CHAPTER_KIND``), one that carries a kernel lane's forge
    (``FORGE_KIND``: the lane's next item is the forge's, arbor/stages/ ``forge_item``) or an ordinary one
    (``ITERATION_KIND``), for its estimate; None when it cannot be told, and the estimate is then from every iteration.

    A map that waits to start (``pending``) starts at the next iteration's begin, so that iteration is the round's
    first: an ordinary one, whatever the phase still says. Else it is the chapter of the map's phase, when that
    chapter's skills run in turns of their own."""
    try:
        from arbor import chapters, directions, lifecycle

        doc = directions.load(session_dir)[0]
        if doc and doc.get("pending"):
            return ITERATION_KIND
        chapter = lifecycle.chapter_of(campaign, state)
        own = chapter != lifecycle.ITERATE and chapters.turn_runs(campaign, chapter, arbor_root)
        if own:
            return CHAPTER_KIND
        from arbor import stages

        item, agent_does = stages.forge_item(campaign, state, doc)
        if not item and not agent_does and doc and not directions.is_lane(doc):
            # The campaign's own map: a stretch that starts with the next iteration is not on the map yet, and its
            # turn may be a forge's. Asked as an ordinary iteration, a wave was started with 55 minutes left.
            from arbor import stretch

            ahead = stretch.next_forge(campaign, state, session_dir, doc, int(getattr(state, _ITERATION, 0)) + 1)
            return FORGE_KIND if ahead else ITERATION_KIND
        if not item or agent_does:
            return ITERATION_KIND
        # A turn that reads a pinned result, and a forge that will only read a result it already has
        # (arbor/forge.py ``reads``), are a turn long.
        if stages.forge_pinned(session_dir, item["id"]):
            return ITERATION_KIND
        from arbor import forge

        reads = getattr(forge, "reads", None)
        config = getattr(campaign, _CONFIG_ATTR, None) or {}
        return ITERATION_KIND if reads and reads(config, session_dir, item) else FORGE_KIND
    except Exception:  # an estimate is not worth a crash
        _logger.debug("the kind of the next iteration could not be told", exc_info=True)
        return None


def map_counts(session_dir) -> dict | None:
    """The session's map (directions.json) as counts, or None when it has none. During a kernel stretch
    (arbor/stretch/) the file holds a rewrite's items with the campaign's map parked in it: the counts are the
    campaign's map's, which is what a reader of the campaign's state means.

    ``pending``: the directions of a map that is written and waits to start (the dossier's first map before its
    first iteration works it, an update round's before it takes effect). Without it a run that ended between
    the dossier and the first iteration read ``open: 0``, a finished campaign with nothing left, while its
    whole map was waiting."""
    try:
        from arbor import directions, stretch

        doc, err = directions.load(session_dir)
    except Exception as exc:  # noqa: BLE001 - an exit record must not fail on the map
        # No logger: SIGTERM's handler writes an exit record too (``exit_record``), and this runs inside it.
        _raw_log("the map could not be loaded for an exit record", exc_info=exc)
        return None
    if not doc or err:
        return None
    doc = stretch.campaign_map(doc)
    dirs = doc.get("directions") or []
    waiting = doc.get("pending") if isinstance(doc.get("pending"), dict) else {}
    return {
        "open": sum(1 for d in dirs if d.get("status") == directions.OPEN),
        "pending": len(waiting.get("directions") or []),
        "closed": sum(1 for d in dirs if d.get("status") in directions.CLOSED),
        "exhausted": directions.exhausted(doc),
        "round": doc.get("map_round"),
        "phase": doc.get("phase"),
    }


@dataclass(frozen=True)
class NextStart:
    """What ``gate`` is told of the next iteration's start beyond the deadline.

    ``handoff``: the host's hand-off time for this job, the other bound. ``kind``: the next iteration's
    (``next_kind``), for its estimate; ``config``: the campaign's, for a forge's bound.

    ``guess_starts``: where the campaign owns its KEEPs (``host_gates`` is false). With no iteration of the next
    one's kind measured the estimate is the default hour, a guess: it then refuses no start while time is left, as
    a standalone run's budget refuses none, and the bound still cuts the iteration's phases. Under a host that
    gates, the hour must fit, as it always had to: an iteration cut at the deadline lands nothing there."""

    handoff: float | None = None
    kind: str | None = None
    guess_starts: bool = False
    config: dict | None = None


def gate(
    session_dir, lessons, deadline: float | None, now: float | None = None, start: NextStart | None = None
) -> tuple[bool, str | None, str]:
    """Whether the next iteration may start: (ok, exit reason or None, the log line). ``start``: what is known
    of that start beyond the deadline (``NextStart``).

    It may when its estimate ends by the earlier of the deadline and the host's hand-off time (``earlier``), less
    the margin. When the hand-off time is what stops it, the reason is ``handed_off``, whatever the map says: the
    campaign goes on in the host's next job. When the deadline is, the reason is ``map_exhausted`` if the map has
    closed every direction (its update round does not fit: decision 1), else ``deadline``.
    """
    start = NextStart() if start is None else start
    now = time.time() if now is None else now
    bound, name = earlier(deadline, start.handoff)
    if bound is None:
        return True, None, "no deadline"
    est, basis = estimate(lessons, start.kind, start.config)
    end_by = bound - DEADLINE_MARGIN_S
    what = "the hand-off time" if name == HANDOFF else DEADLINE
    line = (
        f"next iteration est {est / _MINUTE_S:.0f} min ({basis}) would end {iso(now + est)}; "
        f"iterations end by {iso(end_by)} ({what} {iso(bound)} less {DEADLINE_MARGIN_S} s)"
    )
    if now + est <= end_by:
        return True, None, line
    if start.guess_starts and basis == "default" and now < end_by:
        return (
            True,
            None,
            line
            + (
                "; the estimate is a guess (no iteration of its kind is measured yet) and the "
                "campaign owns its KEEPs: it starts, bounded by " + what
            ),
        )
    if name == HANDOFF:
        return False, HANDED_OFF, line
    m = map_counts(session_dir)
    return False, ("map_exhausted" if m and m.get("exhausted") else _DEADLINE_REASON), line


def last_that_fits(lessons, deadline: float | None, now: float | None = None, kind: str | None = None) -> dict | None:
    """The ``deadline_near`` event's fields when the iteration about to start is the last that fits ``deadline``: by
    the estimate (``gate``'s) it ends by the deadline less the margin, and a second one after it would not. None
    otherwise, and without a deadline."""
    if deadline is None:
        return None
    now = time.time() if now is None else now
    est, _basis = estimate(lessons, kind)
    end_by = deadline - DEADLINE_MARGIN_S
    if now + est <= end_by < now + 2 * est:
        return {"deadline": iso(deadline), "estimate_s": round(est), "ends": iso(now + est)}
    return None
