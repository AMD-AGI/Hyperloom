# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: the campaign's clock and target: what was spent, the target's gain and whether it is reached, an aborted run's words, the bound.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from arbor import component
from arbor.measure.rebaseline import current as rebase_scale
from arbor.state import CampaignState

from arbor.master.layout import CLOCK_FILE, _ABORTED_FILE, _DEADLINE_ATTR, _MAXIMIZE, _MINIMIZE


def _spent(session_dir: Path) -> float:
    """Seconds of Arbor time the session spent before this launch, from :data:`CLOCK_FILE`; 0 without one."""
    try:
        return max(0.0, float(json.loads((Path(session_dir) / CLOCK_FILE).read_text()).get("spent_s", 0.0)))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0


def _now(s) -> float:
    """The session's clock (``Session.clock``); the wall clock for a stand-in that has none."""
    return getattr(s, "clock", time.time)()


def _record_spent(session_dir: Path, seconds: float) -> None:
    """Write the session's spent Arbor time. Bookkeeping: a write that fails is said, never raised."""
    try:
        part = Path(session_dir) / f".{CLOCK_FILE}.tmp"
        part.write_text(json.dumps({"spent_s": round(seconds, 1), "ts": time.time()}) + "\n")
        os.replace(part, Path(session_dir) / CLOCK_FILE)
    except OSError as exc:
        print(f"[arbor] could not write {CLOCK_FILE}: {exc}", file=sys.stderr, flush=True)


#: In a config's ``target`` dict: the target as a gain over the session's baseline, in percent.
TARGET_GAIN = "gain_pct"


def _target_gain(target) -> float | None:
    """The gain a config's ``target`` asks for over the baseline, in percent, or None when it asks for none."""
    gain = target.get(TARGET_GAIN) if isinstance(target, dict) else None
    return float(gain) if isinstance(gain, (int, float)) and not isinstance(gain, bool) and gain > 0 else None


def _resolve_target(target, metric: str, baseline=None, direction: str = _MAXIMIZE):
    """Resolve a campaign `target` to a number, or None if it carries none.

    A config may express `target` either as a bare number or as a dict of
    documented reference points (``{"_source": ..., "<metric>": <number>}``).
    Comparing `best_metric >= <dict>` raises TypeError, so the dict is resolved
    to the metric's number first.

    A dict may give the target as a gain over the session's baseline instead (``{"gain_pct": 20}``): the
    baseline raised by that share, or lowered for a metric that is minimized. It has a number only once
    ``baseline`` is measured, and a number for the metric in the same dict comes first.
    """
    if target is None or isinstance(target, bool):
        return None
    if isinstance(target, (int, float)):
        return float(target)
    if isinstance(target, dict):
        for key in (metric, f"{metric}_per_chip", "output_tok_per_chip", "value"):
            v = target.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        gain = _target_gain(target)
        if gain is not None and isinstance(baseline, (int, float)) and not isinstance(baseline, bool) and baseline > 0:
            share = gain / 100.0
            return float(baseline) * ((1.0 - share) if direction == _MINIMIZE else (1.0 + share))
    return None


def _target_reached(state: CampaignState, target, direction: str) -> bool:
    if target is None or state.best_metric is None:
        return False
    if not isinstance(target, (int, float)) or isinstance(target, bool):
        return False
    # The target was set on the first node's bar; after a rebase best_metric is
    # this node's, so compare on the first node's scale (arbor/measure/rebaseline.py).
    best = state.best_metric * rebase_scale(state.lessons)[0]
    if direction == _MINIMIZE:
        return best <= target
    return best >= target


def _aborted_detail(session_dir: Path) -> str:
    """ABORTED.md's message (the streak and the last not-measured reason), for the exit record.

    A host has to tell a broken harness from a finished run: an abort recorded as `done`
    would read as a normal end under a host.
    """
    try:
        text = (session_dir / _ABORTED_FILE).read_text()
    except OSError:
        return ""
    body = " ".join(l.strip() for l in text.splitlines()
                    if l.strip() and not l.startswith(("#", "Cause: ", "Node: ")))
    return body[:500]


def _aborted_exit(session_dir: Path) -> tuple[str, str]:
    """The exit reason and detail for an ABORTED.md: `unreachable` when the model could not
    be reached (exit 3, the host resumes the run), else `aborted` (exit 0)."""
    reason = "unreachable" if component.unreachable(session_dir) else "aborted"
    return reason, _aborted_detail(session_dir)


def _best_text(state: CampaignState, unit: str) -> str:
    """best=, on the campaign's first-node scale once a rolling chunk has rebased the bar."""
    scale = rebase_scale(state.lessons)[0]
    if state.best_metric is None or abs(scale - 1.0) < 1e-9:
        return f"best={state.best_metric} {unit}"
    return (f"best={state.best_metric * scale:.5f} {unit} on the first node's scale "
            f"({state.best_metric} on this node, x{scale:.4f})")


def _bound(comp, session_dir) -> tuple[float | None, str | None]:
    """The host's time bound that binds a wait or a budget now, and its name: the earlier of the run's deadline
    (which a message may have moved) and this job's hand-off time (``component.earlier``). What plans the campaign's
    last iterations reads the deadline alone."""
    handoff = component.handoff_of(session_dir) if session_dir is not None else None
    return component.earlier(getattr(comp, _DEADLINE_ATTR, None), handoff)
