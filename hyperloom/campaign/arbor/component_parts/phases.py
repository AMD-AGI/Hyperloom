# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: a phase's cap and an agent turn's.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import os

from arbor.component_parts.names import (
    AGENT_TURN_MIN_MINUTES,
    DEADLINE,
    DECLARED_MARGIN_MIN,
    PHASE_MINUTES,
    SERVER_BOOT_S,
    STANDALONE_TURN_MINUTES,
    _CONFIG_ATTR,
    _HALF_HOUR_MIN,
    _MINUTE_S,
    _MINUTE_S_FLOAT,
    _NO_END,
)
from arbor.component_parts.config import block, host_gates, is_component


# ── phase timeouts ─────────────────────────────────────────────────────────────

class PhaseTimeout(Exception):
    """A phase ran past its cap or a host's time bound: infrastructure, so NOT MEASURED. ``by_deadline``: a host's
    time bound, not the phase's own cap, is what cut it (``deadline_bound``), which says nothing about the next
    iteration. ``bound`` names it: ``deadline``, or ``handoff`` for the host's hand-off time (``bound_name``); None
    when the phase's own cap cut it."""

    def __init__(self, phase_name: str, seconds: float, why: str = "", by_deadline: bool = False,
                 bound: str | None = None):
        self.phase = phase_name
        self.seconds = seconds
        self.by_deadline = by_deadline or bound is not None
        self.bound = bound or (DEADLINE if by_deadline else None)
        super().__init__(why or f"{phase_name} phase timed out after {seconds:.0f} s "
                                f"(component mode: its cap, or the deadline)")


def _capped_minutes(given: dict, phase_name: str, default, floor_minutes) -> float | None:
    """A phase's minutes: the host's or config's own value wins; else the default, never under a pack's declared length
    (``floor_minutes``) plus DECLARED_MARGIN_MIN. None for no cap: a negative value (-1), given or declared."""
    if phase_name in given:
        minutes = float(given[phase_name])
    else:
        if default is None:
            return None
        minutes = float(default)
        try:
            floor = None if isinstance(floor_minutes, bool) else float(floor_minutes)
        except (TypeError, ValueError):     # none declared, or not a number: the default stands
            floor = None
        if floor is not None:
            minutes = -1.0 if floor < 0 else max(minutes, floor + DECLARED_MARGIN_MIN)
    return None if minutes < 0 else minutes


def server_boot_s(config) -> int:
    """Standalone's wait for a server Arbor starts itself: the config's ``server_boot_s``, else SERVER_BOOT_S."""
    return int(config.get("server_boot_s") or SERVER_BOOT_S)


def default_minutes(config, phase_name: str) -> float:
    """A phase's default cap under a host, in minutes, before a pack's declared length raises it: the host's
    (``PHASE_MINUTES``) where the host gates every KEEP. Where the campaign owns its KEEPs the run is a person's
    own campaign with a launcher driving it, so the turns a standalone run caps have its defaults
    (``STANDALONE_TURN_MINUTES``), the bench's never under the config's ``bench_timeout`` plus 30 minutes; the
    phases a standalone run does not name keep the host's. A value the host gives still wins (``_capped_minutes``)."""
    if host_gates(config) or phase_name not in STANDALONE_TURN_MINUTES:
        return PHASE_MINUTES[phase_name]
    minutes = float(STANDALONE_TURN_MINUTES[phase_name])
    if phase_name == "bench":
        bt = (getattr(config, _CONFIG_ATTR, config) or {}).get("bench_timeout")
        if isinstance(bt, (int, float)) and not isinstance(bt, bool) and bt > 0:
            minutes = max(minutes, bt / _MINUTE_S + _HALF_HOUR_MIN)
    return minutes


def uncapped_phases(config) -> list[str]:
    """The phases a host's block gives no cap (``phase_minutes`` -1): bounded by the deadline alone, so by
    nothing in a run that has none (``no_deadline``)."""
    given = block(config).get("phase_minutes")
    return [name for name in PHASE_MINUTES
            if isinstance(given, dict) and isinstance(given.get(name), (int, float))
            and not isinstance(given.get(name), bool) and given[name] < 0]


def phase_cap_s(config, phase_name: str, floor_minutes: float | None = None) -> float | None:
    """A component phase's own cap in seconds, as ``_phase_bounds`` takes it: the host's or the config's
    ``phase_minutes``, else the default. None for no cap, and standalone, where a phase has none of this kind.
    It is the same in every job of a campaign, unlike a host's time bound."""
    if not is_component(config):
        return None
    given = block(config).get("phase_minutes") or {}
    minutes = _capped_minutes(given if isinstance(given, dict) else {}, phase_name,
                              default_minutes(config, phase_name), floor_minutes)
    return None if minutes is None else minutes * _MINUTE_S_FLOAT


#: The values of ``ARBOR_AGENT_BACKEND`` that run an agent turn on the other backend (arbor/policy/openai_backend.py,
#: claude_loop ``_run_claude_once``), not on the agent SDK's.
OTHER_AGENT_BACKENDS = frozenset({"openai", "gpt", "openai-compatible"})


def other_agent_backend(env=None) -> str | None:
    """``ARBOR_AGENT_BACKEND``'s value when it names the other agent backend; None for the default one."""
    name = str((os.environ if env is None else env).get("ARBOR_AGENT_BACKEND", "claude")).lower()
    return name if name in OTHER_AGENT_BACKENDS else None


def _agent_turn_minutes(config) -> float | None:
    """The config's ``agent_turn_minutes`` as a number; None without the key, or with a value ``config_errors``
    refuses."""
    turn = (getattr(config, _CONFIG_ATTR, config) or {}).get("agent_turn_minutes")
    if (isinstance(turn, bool) or not isinstance(turn, (int, float))
            or not AGENT_TURN_MIN_MINUTES <= turn < _NO_END):
        return None
    return float(turn)


def agent_turn_seconds(config, env=None) -> float | None:
    """How long one turn of the proposing agent runs before the harness ends it and starts the next turn of the
    same iteration: the config's ``agent_turn_minutes``, in seconds, in either mode. None without the key: a turn
    then runs to its own end or its cap, as it always did. A value ``config_errors`` refuses is none.

    None too on the other agent backend (``other_agent_backend``): its turn runs in a thread, which cannot be
    ended (it would go on editing the tree beside the next turn), and it gives no message from a model for the
    bound to count from. Its turns run as without the key, their prompt says nothing of a bound, and the start
    says so (``agent_turn_warnings``)."""
    minutes = _agent_turn_minutes(config)
    if minutes is None or other_agent_backend(env):
        return None
    return minutes * _MINUTE_S


def bench_wait_seconds(config, floor_minutes: float | None = None) -> float:
    """How long, from the bench turn's start, the harness waits for a detached bench that outlived a turn with no
    cap (``turn_seconds`` is None: ``bench: 0`` standalone, -1 from a host or a pack): the config's ``bench_timeout``
    plus 30 min, as the standalone cap's floor is, and never under a pack's declared length (``floor_minutes``) plus
    its margin. A turn with no cap ends when its agent does; a bench hung behind it has no one left to end the
    wait. A turn with a cap needs none of this: the cap bounds the wait."""
    bt = (config or {}).get("bench_timeout")
    seconds = (float(bt) if isinstance(bt, (int, float)) and not isinstance(bt, bool) and bt > 0 else 600.0) + 1800
    if isinstance(floor_minutes, (int, float)) and not isinstance(floor_minutes, bool) and floor_minutes > 0:
        seconds = max(seconds, (floor_minutes + DECLARED_MARGIN_MIN) * _MINUTE_S)
    return seconds
