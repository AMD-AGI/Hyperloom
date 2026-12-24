# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: the session a master drives, its knowledge base, and the cluster's hand.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from arbor import checkpoints, component, directions, lifecycle, triggers
from arbor.launcher import rounds
from arbor.policy.claude_loop import KNOWLEDGE_SKILL
from arbor.state import CampaignState

from arbor.master.layout import _DEADLINE_ATTR, _DONE_REASON, _EVENT_KIND, _MINUTE_S
from arbor.master.clock import _bound, _now, _resolve_target, _target_gain

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.master")


# ── the session the loop carries ──────────────────────────────────────────────


@dataclass
class Session:
    """One run of a session, as ``prepare`` sets it up and the loop carries it."""

    args: argparse.Namespace
    held: dict
    config_path: str
    arbor_root: str
    campaign: object
    session_dir: Path
    state_path: Path
    roll: object
    comp: object
    start_time: float
    metric_name: str
    config_target: float | None
    direction: str
    time_budget: float | None
    unit: str
    exit_reason: str = _DONE_REASON
    exit_detail: str = ""
    # The mode the session was last run in, when this start took it over from the other one (component
    # ``may_change_hands``); None otherwise. On ``session_start`` as ``changed_from``.
    changed_from: str | None = None
    fired_map: dict = field(default_factory=lambda: {"round": None, "exhausted": None})
    # The iteration deadline_near last fired for, so a pass begun again does not announce it twice.
    fired_near: dict = field(default_factory=lambda: {"iteration": None})
    # The last pass's failure, and how many passes running failed that same way (driver._same_failure).
    failures: dict = field(default_factory=lambda: {"last": "", "count": 0})
    # The session's wall clock: its time budget and time left are read on it (a test's moves on at once).
    clock: object = time.time

    def fire(self, event: str, at: int | None = None, budget_s: float | None = None, **detail) -> None:
        """The lifecycle's events (arbor/triggers.py): journaled for a host, the pack's trigger skills started and the
        host's callbacks called, none of them holding the loop up but a blocking skill, which the time left bounds
        (``budget_s``, when given: less)."""
        triggers.fire(self.scene, event, at, budget_s=self.time_left() if budget_s is None else budget_s, **detail)

    @property
    def scene(self) -> lifecycle.Scene:
        """Where this session's campaign runs, for an event or a work order (arbor/lifecycle/__init__.py)."""
        return lifecycle.Scene(self.campaign, self.session_dir, self.arbor_root, self.config_path)

    def time_left(self) -> float | None:
        """Seconds before the run must stop: a host's deadline or this job's hand-off time, whichever is earlier,
        less the margin; or the time budget's end. None without any."""
        ends = []
        bound = _bound(self.comp, getattr(self, "session_dir", None))[0] if self.comp else None
        if bound:
            ends.append(bound - component.DEADLINE_MARGIN_S)
        if self.time_budget:
            ends.append(self.start_time + self.time_budget * _MINUTE_S)
        return min(ends) - _now(self) if ends else None

    def campaign_left(self) -> float | None:
        """Seconds before the campaign itself must stop, this job's hand-off time left out: a host's deadline less
        the margin, or the time budget's end. None without either: only a job's time bounds the run then."""
        ends = []
        deadline = getattr(self.comp, _DEADLINE_ATTR, None) if self.comp else None
        if deadline:
            ends.append(deadline - component.DEADLINE_MARGIN_S)
        if self.time_budget:
            ends.append(self.start_time + self.time_budget * _MINUTE_S)
        return min(ends) - _now(self) if ends else None

    def map_set(self) -> None:
        """``map_set``, once per map round in the session: a round already announced, in the journal, is not again, by
        this process or by the next command of a split run. Then ``map_exhausted``, likewise."""
        doc, _ = directions.load(self.session_dir)
        if self.fired_map["round"] is None:
            self.fired_map["round"] = (lifecycle.last(self.session_dir, _EVENT_KIND, "map_set") or {}).get("map_round")
        if doc and doc.get("phase") == "active" and doc.get("map_round") != self.fired_map["round"]:
            self.fired_map["round"] = doc.get("map_round")
            self.fire(
                "map_set",
                map_round=doc.get("map_round"),
                open=[d.get("id") for d in doc.get("directions") or [] if d.get("status") == "open"],
            )
        self.map_exhausted(doc)

    def map_exhausted(self, doc: dict | None = None) -> None:
        """``map_exhausted``, once per map round that closed every direction: the round's MAP_ROUND ``exhausted``
        annotation in session.json, not yet in the journal."""
        try:
            lessons = CampaignState.load(self.state_path).lessons
        except (OSError, ValueError):
            return
        closed = [
            r.get("map_round")
            for r in lessons or []
            if isinstance(r, dict) and r.get("decision") == "MAP_ROUND" and r.get("phase") == "exhausted"
        ]
        if not closed:
            return
        if self.fired_map.get("exhausted") is None:
            self.fired_map["exhausted"] = (lifecycle.last(self.session_dir, _EVENT_KIND, "map_exhausted") or {}).get(
                "map_round"
            )
        if closed[-1] != self.fired_map["exhausted"]:
            self.fired_map["exhausted"] = closed[-1]
            if doc is None:
                doc, _ = directions.load(self.session_dir)
            self.fire("map_exhausted", map_round=closed[-1], phase=(doc or {}).get("phase"))

    def target(self):
        """The target a confirmed round-end A/B set, else the config's: its number, or its gain over the
        session's baseline once that is measured (read from the session's state, where the root baseline is
        kept)."""
        fixed = rounds.target(self.session_dir, self.metric_name) or self.config_target
        asked = (getattr(self.campaign, "config", None) or {}).get("target")
        if fixed is not None or _target_gain(asked) is None:
            return fixed
        try:
            baseline = CampaignState.load(self.state_path).baseline
        except Exception:  # a state that cannot be read has no baseline to raise
            _logger.debug("the state was not read for the target's baseline", exc_info=True)
            baseline = None
        return _resolve_target(asked, self.metric_name, baseline, self.direction)

    def limits(self) -> dict:
        """What bounds the run, for a work order (arbor/roles.py)."""
        from arbor.launcher.worker import iso

        return {
            "max_iters": self.args.max_iters or None,
            "time_budget_minutes": self.time_budget,
            "started": iso(self.start_time),
            "deadline": iso(getattr(self.comp, _DEADLINE_ATTR, None)) if self.comp else None,
        }


def sync_knowledge(campaign, arbor_root) -> bool:
    """Knowledge search (arbor/knowledge/): a pack that loads its skill gets the campaign's sources synced at their
    pins before anything runs, into ARBOR_KNOWLEDGE_CACHE (the user's cache by default). It is small, and a pin already
    synced is skipped. A source that cannot be synced is logged, and the verbs say they did not search it; nothing
    here stops the campaign. True when the pack loads the skill."""
    plan = lifecycle.declared(campaign)
    if plan is None or KNOWLEDGE_SKILL not in plan.load:
        return False
    try:
        from arbor.knowledge import cache as knowledge_cache

        knowledge_cache.sync_campaign(campaign.config, Path(arbor_root))
    except Exception as e:  # noqa: BLE001 - search is an aid; the campaign runs without it
        # A source is fetched with git, whose words can hold a url's credential: the traceback is recorded only
        # through the engine's own redaction (which a linter does not read as recorded: the mark stays).
        _logger.debug("the knowledge sources were not synced: %s", checkpoints.redact(traceback.format_exc()))
        print(f"[arbor] knowledge: not synced ({type(e).__name__}: {str(e)[:200]})")
    return True


def start_kb(campaign) -> None:
    """The run's own Experience KB records (arbor/collect/kb/service.py), when the config's ``kb`` has it on: said in
    one line, and, when this tree carries Hyperloom-KB's client and the global KB's URL and token are both set, the
    campaign's ``end`` given the callback that collects it into the global KB, unless the config's own callbacks
    already do. The callback goes in ``_callbacks``, a key of the loaded config's own that its digest leaves out.
    Nothing here stops the campaign."""
    from arbor.collect.kb import install as kb_install
    from arbor.collect.kb import service as kb_service

    try:
        if not kb_service.enabled(campaign):
            return
        if not kb_install.carried():
            print("[arbor] kb: not shared; this tree does not carry Hyperloom-KB's client (arbor/collect/kb/vendor/)")
            return
        if not kb_service.shared():
            print(f"[arbor] kb: not shared; {' and '.join(kb_service.GLOBAL)} are not set")
            return
        print("[arbor] kb: this campaign's records go to the global KB at its end")
        if not kb_service.collects_at_end(campaign):
            pack_dir = getattr(getattr(campaign, "pack", None), "pack_dir", None)
            campaign.config.setdefault("_callbacks", {}).setdefault("end", []).append(
                kb_service.end_callback(Path(pack_dir).parent if pack_dir else None)
            )
    except Exception as e:  # noqa: BLE001 - the KB is an aid; the campaign runs without it
        # The knowledge base's client is given a credential: the traceback goes through the engine's own redaction.
        _logger.debug("the knowledge base was not started: %s", checkpoints.redact(traceback.format_exc()))
        print(f"[arbor] kb: unavailable: {type(e).__name__}: {str(e)[:200]}; this campaign runs without it")


def _cluster():
    """The cluster hand-over (arbor/cluster/handoff.py), or None in a copy of Arbor that does not carry it. A
    hand-over that is there and cannot import a module of its own is a fault, and is raised."""
    try:
        from arbor.cluster import handoff
    except ModuleNotFoundError as exc:
        if exc.name not in ("arbor.cluster", "arbor.cluster.handoff"):
            raise
        return None
    return handoff


def rolling_chain(campaign, session_dir):
    """The rolling chain's start, which a launcher asks for with ARBOR_ROLL=1: (the roll, None), or (None, the
    exit code the start ends with). A copy of Arbor that does not carry the chain refuses, and says so."""
    chain = _cluster()
    if chain is None:
        print(
            "[arbor] ARBOR_ROLL=1 asks for the rolling chain, which this copy of Arbor does not carry "
            f"(arbor/cluster): exit {component.EXIT_ROLL_CONFIG}",
            file=sys.stderr,
            flush=True,
        )
        return None, component.EXIT_ROLL_CONFIG
    return chain.start(campaign.config, session_dir)


# ── the start, in stages ──────────────────────────────────────────────────────
#
# The setup before the loop is a line of stages (``START``), which ``prepare`` walks: each takes what the
# stages share (``Start``) and answers an exit code when the run ends there, else nothing.


@dataclass
class Start:
    """What a start's stages share, made before the first: the command's arguments and what the driver holds for
    the run (``held``). Every other field is written by one stage for the ones after it, and holds its default
    until that stage has run:

    - ``config_path``, ``arbor_root``, ``session_dir``, ``launch``: the campaign's stage. ``campaign``: that
      stage, and again the reviewed one's, which loads the files a person approved.
    - ``roll``: the trees' stage. ``state_path`` and ``reviewed`` (a person approved the campaign in this
      start): the review's.
    - ``start_time``, ``metric_name``, ``config_target``, ``direction``, ``time_budget``, ``unit``, ``comp``:
      the clock's.
    - ``session``: the last stage; the walker takes it."""

    args: argparse.Namespace
    held: dict
    config_path: str = ""
    arbor_root: str = ""
    campaign: object = None
    session_dir: Path | None = None
    launch: dict | None = None
    roll: object = None
    state_path: Path | None = None
    reviewed: bool = False
    start_time: float = 0.0
    metric_name: str = ""
    config_target: float | None = None
    direction: str = ""
    time_budget: object = None
    unit: str = ""
    comp: object = None
    session: Session | None = None
