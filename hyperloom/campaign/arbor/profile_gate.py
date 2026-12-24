# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""No direction map without a profile of the served config: measure before map.

A set map starts (``directions._start_set``) only when a profile of what is served now exists: a directory
``<session>/profiles/<name>/`` with a ``PROFILE.md`` (the profiler skill's convention) whose stamp matches the served
config and whose capture record passes. Otherwise the map stays pending, the program asks for a profile, and the
phase's iteration count goes on as before, so a campaign that never profiles still ends at ``no_map`` with the reason
said.

**The stamp** (``profiles/<name>/arbor_profile.json``, ``arbor.profile/2``): the served config a profile measured: the
scope (``arbor/measure/scope.py``: image, concurrency, ISL, OSL, TP), the kept point's heads (``kept.json``) and a hash
of the configured launch (``server_flags``, ``server_env``). The profiler writes it when it records its capture
(below), with what is served then. A profile Arbor finds without one is stamped with the served config of the
iteration just ended, and waits for its capture record.

- **A stamp is never moved to another config.** A record written later keeps what the stamp says: the earliest
  reading is the nearest to the capture, and a later one would let an old capture pass for a newer tree.
- **What the stamp does not record cannot be matched.** The image and the tree say which served stack a profile
  measured; a stamp without one of them does not match a config where it is known (:func:`difference`). The gate
  reads the image itself where no bench has recorded it yet. Capture again where the campaign's container and
  session are reachable.

**A set map that waits too long stops the campaign for a person** (``map_profile_wait_iters`` passes,
arbor/directions/), with the missing profile as the reason: a campaign that never profiles does not run on
without a map.

**The capture record** (the stamp's ``capture``), which the profiler writes once its capture is done::

    python3 -m arbor.profile_gate record NAME --window START:END --running N --steady-running M

- ``window``: the capture's window, in seconds on the client's phase clock. ``--birdeye DIR`` takes it instead from
  the birdeye report the profile was read with (the window its ``--window`` resolved to, and the steps in it), so the
  record and the report describe the same steps.
- ``running``: the mean number of requests in flight inside the window; ``steady-running``: the same in the measured
  phase of an untraced run. A window that held under ``STEADY_MIN`` of the steady count caught the ramp, and does not
  count. Where no steady count can be had, ``--steady-reason`` says why the window is steady, and is recorded.
- ``candidate``: the workspace had changes not kept when it was recorded. A profile of a candidate is evidence for its
  iteration, never for a map. Where that cannot be told (git did not reach the workspace), the profile does not
  count either: record it where the campaign's container and workspace are reachable.

``python3 -m arbor.profile_gate show`` lists a session's profiles and whether each counts for what is served now.

**Under a host** the host's profile (``component.profile``) counts as the root's: the first map starts on it while the
kept point is still the root. Its content is the host's, and is not checked.

**A lane's map is not gated here** (:func:`lane_note`): a lane is a share or an item of a map made elsewhere, and
the gate is its maker's (a master's map, a parallel round's map step, a host's plan). A plan seeded by hand has no
maker to answer for it, and its record says so. **A map handed to a fork** (``arbor fork --directions``) is a set
map like any other: it waits for a profile of what the fork serves (``directions.hand_in``).

**The opt-out:** ``profile_before_map: false`` in the pack or the config, with ``profile_before_map_reason``. A
``false`` without a reason is refused at the start (:func:`refusals`).

**Unmeasured directions** (``arbor/directions/``): a direction ranked without measured evidence carries
``"measured": false``; every direction of a map that started without a profile does. :func:`arrived` names a profile
of the served config that came after the round's start, on which the map asks for them to be ranked again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

log = logging.getLogger(__name__)

PROFILES = "profiles"
REPORT = "PROFILE.md"
STAMP = "arbor_profile.json"
SCHEMA = "arbor.profile/2"
KEY, REASON = "profile_before_map", "profile_before_map_reason"
SCOPE_KEYS = ("image", "concurrency", "isl", "osl", "tp")
#: The scope keys that say which served stack a profile measured: one a stamp does not record does not match a known
#: one. The others (the lengths a bench refines later) compare only where both sides know them.
IDENTITY_KEYS = ("image",)
#: A capture window counts as steady when it held at least this share of the steady-state requests in flight.
STEADY_MIN = 0.8
#: What a lane's map records of the gate, by who made the map the lane is a part of (:func:`lane_note`).
LANE_NOTES = {
    "host-plan": "a host's plan (component.plan): the host answers for the profile it was ranked on; not checked here",
    "work-order": "a share of a master's map: the gate held or passed that map before it was dealt",
    "parallel": "a lane of a parallel round, whose map step profiles before it maps",
    "seeded": "a plan seeded by hand (arbor.stages seed): handed in, and no profile was checked",
}
RECORD = "python3 -m arbor.profile_gate record"
RECORD_SYNTAX = RECORD + " <name> --window START:END --running N --steady-running M"
_RECORD_CMD = "record"
#: Why a stamp is not of what is served now: it is of another config, or it does not record what would tell.
_OTHER, _UNKNOWN = "other", "unknown"
#: The gate checks; the suite turns it off where the map, not the gate, is the subject (arbor/tests/conftest.py), as
#: it does the review gate. A campaign opts out with KEY and REASON, never with this.
ENFORCE = True


def lane_note(made_by: str) -> dict:
    """A lane's ``profile_gate`` record: who answers for the profile its map was ranked on (:data:`LANE_NOTES`)."""
    return {"lane": LANE_NOTES.get(made_by, LANE_NOTES["seeded"])}


def _setting(campaign) -> tuple[bool | None, str]:
    """The opt-out as asked: the config's over the pack's; (None, "") when neither says."""
    config = getattr(campaign, "config", None) or {}
    pack = getattr(campaign, "pack", None)
    if KEY in config:
        return config.get(KEY), str(config.get(REASON) or "").strip()
    asked = getattr(pack, "profile_before_map", None)
    return asked, str(getattr(pack, "profile_before_map_reason", "") or "").strip()


def required(campaign) -> bool:
    """Whether a set map waits for a profile: yes unless the pack or the config opts out (with a reason)."""
    asked, _ = _setting(campaign)
    return asked is not False


def refusals(campaign) -> list[str]:
    """Why a start is refused: an opt-out without its reason, or a value that is not a boolean."""
    asked, reason = _setting(campaign)
    if asked is None or asked is True:
        return []
    if asked is not False:
        return [f"{KEY} is {asked!r}: true or false"]
    if not reason:
        return [
            f"{KEY}: false needs {REASON}, saying why this campaign maps without a profile "
            "(measure before map, unless a pack cannot profile)"
        ]
    return []


def launch_hash(config: dict) -> str:
    flags = str(config.get("server_flags") or "")
    env = config.get("server_env") or {}
    text = json.dumps({"flags": flags, "env": {str(k): str(v) for k, v in sorted(env.items())}}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _scope(session_dir: Path, iteration: int, config: dict) -> dict:
    """The served scope: the latest recorded ``iter_N/scope.json`` at or before ``iteration``, else the config's
    operating point with the container's image as docker reads it now (no bench has recorded a scope before the
    first one; None where docker cannot read it)."""
    for n in range(iteration, 0, -1):
        p = session_dir / f"iter_{n}" / "scope.json"
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            return {k: doc.get(k) for k in SCOPE_KEYS}
    op, image = {}, None
    try:
        from arbor.measure import scope

        op = scope.operating_point(config)
        image = scope.image_of(config)
    except Exception:  # an unreadable operating point is unknown, not an error
        log.debug("the scope that is served could not be read", exc_info=True)
    return {"image": image, **{k: op.get(k) for k in SCOPE_KEYS[1:]}}


def _heads(session_dir: Path) -> dict | None:
    from arbor.execute import kept

    doc = kept.load(session_dir)
    if not doc:
        return None
    return {"workspace": doc.get("workspace"), "trees": doc.get("trees") or {}}


def _iteration(state) -> int:
    """The iteration ``state`` is at; 0 when it says none."""
    return int(getattr(state, "iteration", 0) or 0)


def served(campaign, state, session_dir) -> dict:
    """What is served now, as a stamp compares it; ``tree`` says whether the campaign has a workspace of its own,
    which a capture can be a candidate of."""
    session_dir = Path(session_dir)
    config = getattr(campaign, "config", None) or {}
    iteration = _iteration(state)
    return {
        "scope": _scope(session_dir, iteration, config),
        "heads": _heads(session_dir),
        "launch": launch_hash(config),
        "tree": bool(config.get("workspace_root")),
    }


def difference(stamp: dict, now: dict) -> tuple[str, str] | None:
    """Why a stamp is not of what is served now, or None when it measured it: ``("other", what)`` for another
    config, ``("unknown", what)`` when the stamp does not record what would tell.

    The launch is the same. The heads and the image are the same, and one the stamp does not record does not match
    one known now: it cannot be told to be the same stack. A side of ``now`` that is unknown (no kept point yet, an
    image docker cannot read now) compares nothing. The other scope keys are equal where both sides know them."""
    if not isinstance(stamp, dict):
        return _OTHER, "no stamp"
    if stamp.get("launch") != now.get("launch"):
        return _OTHER, "another launch"
    a, b = stamp.get("heads"), now.get("heads")
    if b:
        if not a:
            return _UNKNOWN, "the tree it measured"
        if a.get("workspace") != b.get("workspace") or (a.get("trees") or {}) != (b.get("trees") or {}):
            return _OTHER, "another tree"
    sa, sb = stamp.get("scope") or {}, now.get("scope") or {}
    for k in SCOPE_KEYS:
        if sb.get(k) is None:
            continue
        if sa.get(k) is None:
            if k in IDENTITY_KEYS:
                return _UNKNOWN, f"the {k} it measured"
            continue
        if sa.get(k) != sb.get(k):
            return _OTHER, f"another {k}"
    return None


def matches(stamp: dict, now: dict) -> bool:
    """A stamp measured what is served now (:func:`difference`)."""
    return difference(stamp, now) is None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def content_problem(stamp: dict, tree: bool | None = None) -> str | None:
    """Why a stamped profile's content does not pass, or None when it does: a capture of the served tree (not a
    candidate), with its window and the requests in flight inside it, at steady state. ``tree`` is whether the
    campaign has a workspace of its own, for a stamp from before stamps said so; unknown reads as yes."""
    if stamp.get("candidate"):
        return "it was captured on a tree with changes that were not kept (a candidate), not on the served tree"
    cap = stamp.get("capture")
    if not isinstance(cap, dict):
        return "it has no capture record (its window, and the requests in flight inside it)"
    win = cap.get("window_s")
    if not (isinstance(win, list) and len(win) == 2 and all(_num(x) for x in win) and win[1] > win[0] >= 0):
        return "its capture record has no window (START:END, seconds on the client's phase clock)"
    run, steady = cap.get("running"), cap.get("steady_running")
    if not _num(run) or run <= 0:
        return "its capture record does not say how many requests were in flight inside the window"
    if _num(steady) and steady > 0:
        if run < STEADY_MIN * steady:
            return (
                f"its window held {run:g} requests in flight against {steady:g} at steady state (under "
                f"{STEADY_MIN:.0%}): it caught the ramp, not the measured load"
            )
    elif not str(cap.get("steady_reason") or "").strip():
        return (
            "its capture record gives neither the requests in flight at steady state (--steady-running) nor "
            "why the window is steady (--steady-reason)"
        )
    # The capture itself passes. Whether its tree was the served one must be known too.
    has_tree = stamp["tree"] if isinstance(stamp.get("tree"), bool) else (True if tree is None else tree)
    if stamp.get("candidate") is None and has_tree:
        return (
            "it cannot be told whether the tree had changes that were not kept when its capture was recorded "
            "(git did not reach the workspace): record it where the campaign's container and workspace are "
            "reachable"
        )
    return None


def profiles(session_dir) -> list[Path]:
    root = Path(session_dir) / PROFILES
    return sorted(p for p in root.glob("*") if (p / REPORT).is_file()) if root.is_dir() else []


def _stamp(p: Path) -> dict | None:
    try:
        doc = json.loads((p / STAMP).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def stamp_new(campaign, state, session_dir) -> list[str]:
    """Stamp each profile that has no stamp with what is served now; the names stamped. Never raises."""
    done: list[str] = []
    try:
        now = None
        for p in profiles(session_dir):
            if (p / STAMP).exists():
                continue
            now = now or served(campaign, state, session_dir)
            doc = dict(
                now,
                schema=SCHEMA,
                source="found",
                iteration=_iteration(state),
                ts=time.time(),
                note="the served config when Arbor first found this profile; it has no capture record yet",
            )
            (p / STAMP).write_text(json.dumps(doc, indent=1) + "\n")
            done.append(p.name)
    except OSError:  # the names stamped so far are the answer
        pass
    return done


def _candidate(config: dict, session_dir) -> bool | None:
    """Whether the workspace differs from the kept point: tracked files changed, or another commit checked out. False
    for a campaign with no workspace of its own (there is no tree to change); None when it cannot be told (git did
    not reach the workspace)."""
    ws = config.get("workspace_root")
    if not ws:
        return False
    try:
        from arbor.execute import kept, workspace

        container = config.get("docker_container", "")
        if workspace.git(container, ws, *workspace.STATUS, "--untracked-files=no").strip():
            return True
        point = kept.load(session_dir) or {}
        return bool(point.get("workspace")) and workspace.git(container, ws, "rev-parse", "HEAD").strip() != point.get(
            "workspace"
        )
    except Exception:  # unknown, not a candidate
        log.debug("whether the workspace holds a candidate could not be told", exc_info=True)
        return None


#: REPORT.md's header, as birdeye writes it for a report cut with --window.
_REPORT_WINDOW = re.compile(
    r"the (\d+) steps that start in the window .{0,80}?\(\s*(-?[\d.]+(?:e[-+]?\d+)?) to "
    r"(-?[\d.]+(?:e[-+]?\d+)?) s after the\s+first engine step\)",
    re.S | re.I,
)


def birdeye_window(path) -> dict:
    """The window a birdeye report was cut to: ``{"window_s": [start, end], "steps_in_window", "steps"?, "from"}``,
    the seconds counted from the first engine step. ``path`` is the report's directory, or a file holding what the
    birdeye command printed. In a directory the window is read from ``birdeye.json`` (its ``window``, where the
    report's birdeye wrote one), else from what the command printed, saved as ``birdeye.out``, else from
    ``REPORT.md``'s header. ValueError when none holds a window: a report over the whole capture has none."""
    p = Path(path)
    for c in [p / "birdeye.json", p / "birdeye.out", p / "REPORT.md"] if p.is_dir() else [p]:
        try:
            text = c.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        start = text.find("{")
        if start >= 0 and c.name != "REPORT.md":
            try:
                doc, _ = json.JSONDecoder().raw_decode(text[start:])
            except ValueError:
                doc = None
            w = doc.get("window") if isinstance(doc, dict) else None
            span = w.get("from_first_step_s") if isinstance(w, dict) else None
            if isinstance(span, list) and len(span) == 2 and all(_num(x) for x in span):
                return {
                    "window_s": [float(span[0]), float(span[1])],
                    "steps_in_window": w.get("steps_in_window"),
                    "steps": w.get("steps"),
                    "from": c.name,
                }
        m = _REPORT_WINDOW.search(text)
        if m:
            return {"window_s": [float(m[2]), float(m[3])], "steps_in_window": int(m[1]), "from": c.name}
    raise ValueError(
        f"no window in {path}: the report covers the whole capture, or is not birdeye's. Read the "
        "measured window with birdeye's --window, or give --window START:END"
    )


@dataclass(frozen=True)
class Capture:
    """What the profiler says of a capture: its ``window`` (START, END, in seconds on the client's phase clock) and
    the requests ``running`` inside it; the same count in an untraced run's measured phase (``steady_running``), or
    why the window is steady (``steady_reason``); how it was captured (``mode``). ``birdeye`` is
    :func:`birdeye_window`'s, in place of ``window``."""

    window: tuple | list | None
    running: float
    steady_running: float | None = None
    steady_reason: str = ""
    mode: str = ""
    birdeye: dict | None = None


def record(session_dir, config: dict, name: str, capture: Capture, iteration: int = 0) -> dict:
    """Write a profile's capture record into its stamp, and the stamp itself when the profile has none: the served
    config then, and whether the tree was a candidate. A stamp the profile already has keeps the config it says:
    it is never moved to what is served now. A steady count that is not positive is no count. The stamp, as
    written."""
    window, running, birdeye = capture.window, capture.running, capture.birdeye
    steady_running, steady_reason, mode = capture.steady_running, capture.steady_reason, capture.mode
    if birdeye:
        window = birdeye["window_s"]
    session_dir = Path(session_dir)
    p = session_dir / PROFILES / name
    p.mkdir(parents=True, exist_ok=True)
    doc = _stamp(p)
    if doc is None:
        doc = dict(
            served(SimpleNamespace(config=config), SimpleNamespace(iteration=iteration), session_dir),
            schema=SCHEMA,
            source="profiler",
            iteration=iteration,
            ts=time.time(),
        )
    else:
        doc.update(schema=SCHEMA, source=f"{doc.get('source') or 'found'}, then recorded")
        doc.pop("note", None)
    doc.setdefault("tree", bool(config.get("workspace_root")))
    doc["candidate"] = _candidate(config, session_dir)
    cap = {"window_s": [float(window[0]), float(window[1])], "running": float(running), "recorded_ts": time.time()}
    if steady_running is not None and float(steady_running) > 0:
        cap["steady_running"] = float(steady_running)
    if str(steady_reason or "").strip():
        cap["steady_reason"] = str(steady_reason).strip()[:300]
    if mode:
        cap["mode"] = str(mode)[:60]
    if birdeye:
        cap["window_from"] = f"birdeye ({birdeye.get('from')})"
        for key in ("steps", "steps_in_window"):
            if birdeye.get(key) is not None:
                cap[key] = birdeye[key]
    doc["capture"] = cap
    (p / STAMP).write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def unrecorded(stamp: dict, config: dict) -> str | None:
    """What a stamp does not record that the gate will ask for, where the config says it could have been read: the
    image of a campaign that serves from a container. None when nothing is missing."""
    from arbor.execute.workspace import HOST

    container = config.get("docker_container", "")
    if container and container != HOST and (stamp.get("scope") or {}).get("image") is None:
        return (
            f"its stamp does not record the image it measured (docker could not read container {container}), "
            "so a gate that reads it will not count this profile: record where docker reaches the container"
        )
    return None


def _host_profile(campaign, doc: dict, session_dir) -> bool:
    """The host's profile stands for the root's: the first map, while the kept point has no KEEP after it."""
    from arbor import component

    if not component.is_component(campaign) or not component.block(campaign).get("profile"):
        return False
    if int(doc.get("map_round") or 0) > 0:
        return False
    from arbor.execute import kept

    point = kept.load(session_dir) or {}
    return point.get("verdict") in (None, "start") or not point.get("iteration")


def _judge(session_dir, now: dict) -> tuple[str | None, list[str]]:
    """The first profile that is of what is served now and whose content passes, and why each other one that might
    be of this config does not count: its content does not pass, or its stamp does not record what would tell."""
    problems: list[str] = []
    for p in profiles(session_dir):
        stamp = _stamp(p)
        if stamp is None:
            continue
        diff = difference(stamp, now)
        if diff is not None:
            if diff[0] == _UNKNOWN:
                problems.append(
                    f"profile `{p.name}` cannot be told to be of this config: its stamp does not record "
                    f"{diff[1]} (capture again where the campaign's container and session are "
                    "reachable)"
                )
            continue
        why = content_problem(stamp, now.get("tree"))
        if why is None:
            return p.name, problems
        problems.append(f"profile `{p.name}` is of this config, but {why}")
    return None, problems


def hold(campaign, state, root, doc: dict) -> str | None:
    """Why the set map in ``doc`` must wait, or None when it may start. Stamps new profiles first; records the
    hold (or its end) in ``doc`` for the program and the journal, with how many passes it has held (``passes``,
    which ``directions.advance`` stops the campaign on). Never raises: a gate that cannot check holds nothing and
    says so."""
    if not ENFORCE:
        return None
    try:
        if not required(campaign):
            doc["profile_gate"] = {"waived": _setting(campaign)[1]}
            return None
        stamp_new(campaign, state, root)
        now = served(campaign, state, root)
        name, problems = _judge(root, now)
        if name:
            cap = (_stamp(Path(root) / PROFILES / name) or {}).get("capture") or {}
            doc["profile_gate"] = {"profile": name}
            steady = cap.get("steady_running")
            if not (_num(steady) and steady > 0):
                doc["profile_gate"]["steady"] = "stated, not checked: " + str(cap.get("steady_reason") or "")
            return None
        if _host_profile(campaign, doc, root):
            doc["profile_gate"] = {"profile": "the host's (component.profile)", "content": "the host's, not checked"}
            return None
        reason = "the set map waits for a profile of what is served now: " + describe(now) + ". "
        if problems:
            reason += (
                "; ".join(problems) + f". Record its capture (`{RECORD_SYNTAX}`), or capture again inside "
                "the measured phase; the map starts at the next pass that finds it"
            )
        else:
            reason += (
                f"Profile it with the profiler skill (its report goes to <session>/{PROFILES}/<name>/{REPORT}) "
                f"and record the capture (`{RECORD_SYNTAX}`); the map starts at the next pass that finds both"
            )
        before = doc.get("profile_gate") or {}
        doc["profile_gate"] = {
            "held": reason,
            "since": before.get("since") or _iteration(state),
            "passes": int(before.get("passes") or 0) + 1,
        }
        return reason
    except Exception as exc:  # the map must never stop an iteration by accident
        log.debug("the profile gate could not check", exc_info=True)
        doc["profile_gate"] = {"unchecked": str(exc)[:200]}
        return None


def waiting(campaign, state, root, doc: dict) -> bool:
    """Whether the set map in ``doc`` would wait at the next pass's start, writing nothing (``roles.role_of``: a map
    that waits stays the master's, which profiles; it is not a worker's to start). Never raises: False when it cannot
    tell."""
    if not ENFORCE:
        return False
    try:
        if not required(campaign):
            return False
        if _judge(root, served(campaign, state, root))[0]:
            return False
        return not _host_profile(campaign, doc, root)
    except Exception:  # the side of a pass is never decided by a gate that cannot check
        log.debug("whether the map waits for a profile could not be told", exc_info=True)
        return False


def started_without_profile(doc: dict) -> bool:
    """Whether the map that starts now starts without a profile (the opt-out, or a gate that could not check): its
    directions are then all ranked without measured evidence."""
    gate = doc.get("profile_gate") or {}
    return ENFORCE and ("waived" in gate or "unchecked" in gate)


def arrived(campaign, state, root, doc: dict) -> str | None:
    """A profile of what is served now, its content passing, that came after the active round's start and is not the
    one the map started on: the profile unmeasured directions are ranked again on. Writes nothing; never raises."""
    if not ENFORCE:
        return None
    try:
        now = served(campaign, state, root)
        since = float(doc.get("round_started_ts") or 0)
        on = (doc.get("profile_gate") or {}).get("profile")
        for p in profiles(root):
            stamp = _stamp(p)
            if (
                stamp is None
                or p.name == on
                or not matches(stamp, now)
                or content_problem(stamp, now.get("tree")) is not None
            ):
                continue
            when = max(float(stamp.get("ts") or 0), float((stamp.get("capture") or {}).get("recorded_ts") or 0))
            if when >= since:
                return p.name
    except Exception:  # a re-rank is asked for only on a profile that could be read
        log.debug("the profiles that arrived could not be read", exc_info=True)
    return None


def describe(now: dict) -> str:
    sc = now.get("scope") or {}
    from arbor.measure.scope import describe as scope_describe

    heads = now.get("heads") or {}
    head = (heads.get("workspace") or "")[:9]
    return (
        (scope_describe(sc) or "the configured operating point")
        + (f", tree {head}" if head else "")
        + f", launch {now.get('launch')}"
    )


def _not_of(stamp: dict, now: dict) -> str | None:
    """For the command's lines: why a stamp is not of what is served now, or None when it is."""
    diff = difference(stamp, now)
    if diff is None:
        return None
    if diff[0] == _UNKNOWN:
        return f"its stamp does not record {diff[1]}, so it cannot be told to be of what is served now"
    return f"it is of another config ({diff[1]}): {describe(stamp)}; served now: {describe(now)}"


def status(campaign) -> dict:
    """For ``version --json`` and the docs: the gate and its opt-out keys."""
    asked, reason = _setting(campaign) if campaign is not None else (None, "")
    return {"on": asked is not False, "opt_out": {"key": KEY, "reason_key": REASON}, "reason": reason or None}


# ── the command: record a capture, show a session's profiles ──────────────────


def _session_config(args) -> tuple[Path, dict, int]:
    """The session, the campaign's config as a run loads it, and the session's iteration; SystemExit with the reason
    when either cannot be found."""
    session = args.session or os.environ.get("ARBOR_SESSION_DIR")
    config_path = args.config or os.environ.get("ARBOR_KNOWLEDGE_CONFIG")
    if not session:
        raise SystemExit("no session: give --session, or run inside a campaign's pass (ARBOR_SESSION_DIR)")
    if not config_path:
        raise SystemExit("no config: give --config, the campaign's config file")
    from arbor.pack import load_campaign

    campaign = load_campaign(str(config_path), str(Path(__file__).resolve().parent.parent))
    try:
        iteration = int(json.loads((Path(session) / "session.json").read_text()).get("iteration") or 0)
    except (OSError, ValueError):
        iteration = 0
    return Path(session), campaign.config, iteration


def _window(text: str) -> tuple[float, float]:
    try:
        lo, hi = (float(x) for x in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError("START:END, in seconds on the client's phase clock") from None
    if not hi > lo >= 0:
        raise argparse.ArgumentTypeError("START:END with END after START, both from the phase's start")
    return lo, hi


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m arbor.profile_gate", description="A profile's capture record, which a direction map waits for."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (
        (_RECORD_CMD, "record a profile's capture: its window and the requests in flight inside it"),
        ("show", "the session's profiles, and whether each counts for what is served now"),
    ):
        sp = sub.add_parser(name, help=text, description=text)
        sp.add_argument("--session", help="the session directory (default: $ARBOR_SESSION_DIR)")
        sp.add_argument("--config", help="the campaign's config (default: the running pass's)")
        if name == _RECORD_CMD:
            sp.add_argument("name", help=f"the profile's directory under <session>/{PROFILES}/")
            sp.add_argument(
                "--window", type=_window, help="the capture's window, START:END in seconds on the client's phase clock"
            )
            sp.add_argument(
                "--birdeye",
                metavar="DIR",
                help="take the window from a birdeye report cut with --window: its directory, or a file "
                f"holding what the command printed (default: <session>/{PROFILES}/<name>/birdeye, "
                "when --window is not given)",
            )
            sp.add_argument(
                "--running", required=True, type=float, help="the mean number of requests in flight inside the window"
            )
            sp.add_argument("--steady-running", type=float, help="the same in the measured phase of an untraced run")
            sp.add_argument(
                "--steady-reason", default="", help="why the window is steady, where no steady count can be had"
            )
            sp.add_argument("--mode", default="", help="how it was captured (the profiler's route)")
    return ap


def _cmd_record(args, session: Path, config: dict, iteration: int, now: dict) -> int:
    """``record``: write a profile's capture record, and say whether it counts for a map of what is served now."""
    if args.steady_running is None and not args.steady_reason.strip():
        print(
            "give --steady-running (the requests in flight in an untraced run's measured phase), or "
            "--steady-reason saying why the window is steady",
            file=sys.stderr,
        )
        return 2
    if args.steady_running is not None and not args.steady_running > 0:
        print(
            "--steady-running is a count of requests in flight, above 0; where no steady count can be had, "
            "leave it out and give --steady-reason",
            file=sys.stderr,
        )
        return 2
    seen = None
    if args.window is None:
        try:
            seen = birdeye_window(args.birdeye or session / PROFILES / args.name / "birdeye")
        except ValueError as exc:
            print(
                str(exc)
                if args.birdeye
                else "give --window START:END, or --birdeye DIR (a birdeye report cut with --window)",
                file=sys.stderr,
            )
            return 2
    elif args.birdeye:
        print("give --window or --birdeye, not both", file=sys.stderr)
        return 2
    capture = Capture(args.window, args.running, args.steady_running, args.steady_reason, args.mode, birdeye=seen)
    doc = record(session, config, args.name, capture, iteration)
    if seen:
        print(
            f"window {seen['window_s'][0]:g} to {seen['window_s'][1]:g} s after the first engine step, "
            f"{seen.get('steps_in_window')} steps, from {seen['from']}"
        )
    path = session / PROFILES / args.name
    print(f"recorded {path / STAMP}")
    if not (path / REPORT).is_file():
        print(f"note: {path / REPORT} is not written yet; a map starts only from a profile with its report")
    why = content_problem(doc, now.get("tree")) or unrecorded(doc, config) or _not_of(doc, now)
    print("it counts for a map of what is served now" if why is None else f"it does not count for a map: {why}")
    return 0 if why is None else 1


def _cmd_show(session: Path, now: dict) -> int:
    """``show``: the session's profiles, and whether each counts for what is served now."""
    print("served now: " + describe(now))
    listed = profiles(session)
    for p in listed:
        stamp = _stamp(p)
        why = (
            "it has no stamp yet (Arbor stamps it at the next pass)"
            if stamp is None
            else _not_of(stamp, now) or content_problem(stamp, now.get("tree"))
        )
        print(f"  {p.name}: " + ("counts" if why is None else f"does not count: {why}"))
    if not listed:
        print(f"  no profile (a directory under {session / PROFILES} with a {REPORT})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    session, config, iteration = _session_config(args)
    now = served(SimpleNamespace(config=config), SimpleNamespace(iteration=iteration), session)
    if args.cmd == _RECORD_CMD:
        return _cmd_record(args, session, config, iteration, now)
    return _cmd_show(session, now)


if __name__ == "__main__":
    sys.exit(main())
