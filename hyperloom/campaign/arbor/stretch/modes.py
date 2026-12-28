# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stretch: modes.

A part of ``arbor.stretch``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from arbor import directions


# The entry's name, as before the module was a package: a part's own would be another logger.
_logger = logging.getLogger("arbor.stretch")

#: The knob, the record's key and the folder of a kernel lane are one word.
_KERNEL_LANE = "kernel_lane"
#: Who asked for a kernel lane: the config, or the pack.
_BY_CONFIG = "config"
_BY_PACK = "pack"
#: The map's phase in which its directions are worked.
_ACTIVE = "active"
#: Statuses of a direction or of a lane's item.
_PLAN_STATUS = "plan"
_DONE = "done"
_BELOW_FLOOR = "below_floor"
#: The decision of a kept iteration's row.
_KEEP = "KEEP"
#: The state's file in a session.
_SESSION_FILE = "session.json"
#: Attributes of a campaign and of a state, read where either may be absent.
_CONFIG_ATTR = "config"
_LESSONS_ATTR = "lessons"
#: The forge's function that says whether it reads an item; a forge that reads none has no such name.
_READS_ATTR = "reads"
#: Seconds in a minute.
_MINUTE_S = 60

KNOB, ITERATIONS, EVERY = _KERNEL_LANE, "kernel_lane_iterations", "kernel_lane_every"
OFF, TURNS = "off", "turns"
MODES = (OFF, TURNS)
DEFAULTS = {ITERATIONS: 4, EVERY: 8}
#: The campaign's map's own record of its stretches: ``{"last_end": iteration, "count": n, "owed": source}``.
#: ``owed``: what a new map with no open increment would have done when the lane took over (``updating``: a fresh
#: start; ``fresh``: the rewrite round after one), done once no planned rewrite is ready.
RECORD = _KERNEL_LANE
#: The pace counters a stretch saves and puts back (arbor/state.py). Not ``invalid_streak``.
COUNTERS = ("null_streak", "probe_streak", "tier_iters", "barren_streak", "secondary_only_streak")
#: What a booked KEEP resets among them.
KEEP_RESETS = ("null_streak", "probe_streak", "barren_streak")
LANE_KIND = "kernel-plan"
#: ``<session>/kernel_lane/<rewrite>.json``: what the lane has found for a rewrite, kept between stretches.
FOUND_DIR = _KERNEL_LANE


#: Whether this process's master deals its map to workers with sessions of their own (``arbor master --deal``,
#: ``arbor run --split workers``, a launcher's shares): set by the master at its start (``dealing``).
_DEALS = [False]

#: The run a stretch is taken in: the campaign, its state, and the session's folder. It is the run a map is kept
#: for, one class under both names, so that a stretch hands the map's own steps the run it was given.
Run = directions.Run


@dataclass(frozen=True)
class _Ended:
    """A stretch as it ended: the rewrite's status and why, the iterations it ran from and to, the iterations of
    it that booked a KEEP, and whether none of it ran."""

    status: str
    said: str
    started: int
    ended: int
    kept: tuple = ()
    unrun: bool = False


@dataclass(frozen=True)
class _Asked:
    """The stretch that is to start: the rewrite it is on, the iteration it starts at, its limit of iterations
    (None: none), and whether it is a group's turn."""

    rewrite: dict
    nxt: int
    limit: int | None
    turn: bool = False


def dealing(deals: bool) -> None:
    """Tell the lane whether this run's master deals its map (arbor/master/, at a start)."""
    _DEALS[0] = bool(deals)


def _said(source) -> str | None:
    """The knob as a policy states it: ``off`` or ``turns``, ``off`` for a value that is neither, None when the
    policy does not state it."""
    value = source.get(KNOB) if isinstance(source, dict) else getattr(source, KNOB, None)
    if value is None:
        return None
    value = str(value).strip().lower()
    return value if value in MODES else OFF


def config_mode(campaign) -> str | None:
    """What the campaign's own config asks for (its ``policy.kernel_lane``); None when it does not say."""
    return _said((getattr(campaign, _CONFIG_ATTR, None) or {}).get("policy"))


def pack_mode(campaign) -> str | None:
    """What the pack's policy asks for; None when it does not say."""
    return _said(getattr(getattr(campaign, "pack", None), "policy", None))


def mode(campaign, state=None) -> str:
    """``off`` or ``turns``. The config's own ``policy.kernel_lane`` decides where it states one. Else the pack's
    does, and only for a run that can carry a lane out without having asked for one: a campaign that owns its
    KEEPs (a standalone run, or one under a host that only drives it, ``component.keeps: "campaign"``) and whose
    master does not deal its map. A pack's default reaches every run on the pack, so under a host that gates every
    KEEP, or with a dealing master, it reads as ``off`` (``pack_off`` says why): there a lane is the config's to
    ask for."""
    own = config_mode(campaign)
    if own is not None:
        return own
    if pack_off(campaign):
        return OFF
    return pack_mode(campaign) or OFF


def pack_off(campaign, deals: bool | None = None) -> str | None:
    """Why the pack's ``kernel_lane: turns`` does not apply to this run, for the log; None when it applies, or when
    the pack does not ask for it, or the config states the knob itself. ``deals``: whether the run's master deals
    its map, for a caller that is not that run (``arbor check --split workers``); this process's own when None."""
    from arbor import component

    if config_mode(campaign) is not None or pack_mode(campaign) != TURNS:
        return None
    # Who owns the KEEPs decides, not who drives the run (``component.host_gates``): a host that gates and merges
    # every KEEP decided nothing about a lane, while a launcher under which the campaign's KEEPs are its own
    # drives a person's campaign, which the pack's default is for.
    if component.host_gates(campaign):
        return (
            f"the pack's kernel lane is off: this run's host gates every KEEP, and there a lane is asked for "
            f"in the config's own policy (`{KNOB}: {TURNS}`)"
        )
    if _DEALS[0] if deals is None else deals:
        return "the pack's kernel lane is off: this master deals its map to workers of their own"
    return None


def count(name: str, campaign, state=None) -> int:
    value = directions.policy_value(name, campaign, state, int, DEFAULTS[name])
    return value if value >= 1 else DEFAULTS[name]


def refusal(campaign, deals: bool = False) -> str | None:
    """Why a start with the kernel lane on is refused, or None. ``deals``: the master deals its map to workers with
    sessions of their own (``arbor master --deal``, ``arbor run --split workers``). A dealt worker takes its order's
    directions as a lane with no stage records and no pinned plan, so a stretch's items would run there without
    their gates; until an order carries them, the lane runs only where the worker's passes are in the master's
    session. Refused only when the campaign's own config asks for the lane: a pack's default is off for such a run
    (``pack_off``)."""
    if not deals or config_mode(campaign) != TURNS:
        return None  # a pack's default is not a request of this run's: with a dealing master it is off
    return (
        f"policy `{KNOB}: {TURNS}` with a master that deals its map to workers of their own: a kernel lane's "
        f"stages are judged in the campaign's own session, and a dealt worker has none of them. Run without "
        f"`--deal` (the loop, `--split processes`, or a launcher with one worker), or set `{KNOB}: {OFF}`"
    )


#: In the campaign map's record: the rewrites that take their stages before the tree together (``_members``).
GROUP = "group"
#: The stages a group's rewrites take together, a turn each a round: the reference and the two a forge does.
GROUP_STAGES = ("S1", "S2", "S3")


def _forge_mode(campaign) -> str:
    """Whether the lane's S2 and S3 are a forge's (arbor/forge.py): the policy's ``kernel_forge``, ``off`` or ``auto``."""
    from arbor import forge

    return forge.mode(campaign)


#: What holds for a stretch on a rewrite with a design past S3, as the plan states it (``bounds.kernel_lane``'s
#: ``past_s3``): it runs until the rewrite's items are judged. A word, so another rule has a place beside it.
UNTIL_JUDGED = "until_judged"


#: ``bounds.kernel_lane.started``: with a forge, a rewrite the lane has started is due at once while it gets on
#: (``keeps_lane``); without one it waits the cadence, as does a rewrite whose stage went back to the agent.
AT_ONCE, PACED = "at_once", "paced"
#: How many lane iterations in a row a started rewrite may spend without closing an item before it is paced again.
IDLE_TURNS = 2
