# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The op shares of a graded wave: the kernel shares of a trace's decode steps and of its prefill steps, weighted by the
share of the wave's time each phase takes.

A trace's steps by time are not a graded wave's: a few prefill steps among many decode steps can be half of the trace by
time while a graded wave spends only a small fraction of its time in prefill, so a decode-bound kernel such as paged
attention reads far less of the whole trace than it has of its decode steps. The brief turns the shares into Amdahl
ceilings of the graded metric, so they are the graded wave's: the kernel shares of the trace's decode steps and of its
steps that run prompt tokens (prefill and mixed, :mod:`~.steps`), each as :mod:`~.kernel_shares` and
:mod:`~.kernel_launchers` make them (the profiler's misreported events left out, a kernel name that several modules
launch split by module), and

    op share = decode share x f_decode + prefill share x f_prefill

where ``f_*`` are the time fractions of a wave of ``conc`` requests (the point's ``CONC``, ``ISL`` and ``OSL``) that start
together, taken from the trace's own measured step times:

    prefill time = (conc x ISL / prefill tokens per step) x prefill step time
    decode time  = OSL x decode step time
    f_prefill = prefill time / (prefill time + decode time),  f_decode = 1 - f_prefill

A step's time is the window's kernel time over its steps, its prefill tokens per step the prompt tokens its step
annotations name over its steps. A range ratio below 1 shortens ISL and OSL alike, so it cancels. A
decode step is taken to give one token per request (no speculative decoding), and the decode window is one stretch of the
wave, so the step time is that stretch's.

A window with no steps, whose kernels fail the checks of :mod:`~.kernel_shares`, or (prefill) whose steps name no prompt
tokens gives no shares. The other window then stands for the wave alone only if its phase is the larger
part of a graded wave (``f > 0.5``) by the same fractions, taken with the step time of the window that gives no shares (a
window whose kernels were refused has only its GPU span to say what a step takes, its kernel time being what is left of
it); a phase that is the smaller part cannot stand for the wave, so the shares are degraded and the reason says what the
missing window is of a wave. Where the fractions cannot be taken (no ``CONC``, ``ISL`` and ``OSL``, or the missing window
has no step time) the other window stands alone and the result says so. With neither window the shares are degraded, and
so they are when both are there but the request names no ``CONC``, ``ISL`` and ``OSL`` to weight them by: a mix is never
guessed.

A point that names no ``ISL`` and ``OSL`` (an AgentX replay of a conversation corpus) is weighted by the lengths the
session's baseline measured, which the request carries with what they are (``hyperloom_multibranch.toolbox.tools.baseline_lengths``); the result's note
then says which. They are measured, never assumed: a request that carries neither is degraded as above.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .kernel_shares import GpuEvent, KernelWindow, kernel_window
from .steps import DECODE, MIXED, PREFILL, StepWindows

#: The result keys of the kernel shares a digest gives: the table, why there is none, the events left out of it and the time
#: they claim, and the note on a window that stands for the wave alone.
KERNEL_SHARES_KEY = "kernel_shares_path"
OWN_DEGRADED_KEY = "window_degraded_reason"
EXCLUDED_EVENTS_KEY, EXCLUDED_CLAIMED_KEY = "excluded_events", "excluded_claimed_ms"
PHASE_NOTE_KEY = "phase_note"
#: The kernel shares table's name and share columns.
NAME_COLUMN, SHARE_COLUMN = "name", "Percentage (%)"
#: The two phases of a graded wave; the prefill one holds the trace's prefill and mixed steps.
WAVE_PHASES = (PREFILL, DECODE)
#: The request keys of the point's workload the fractions are made of.
CONC_KEY, ISL_KEY, OSL_KEY = "split_conc", "split_isl", "split_osl"
#: The request keys of the lengths measured on the session's baseline, for a point that names no ``ISL`` and ``OSL``, and
#: of what they are.
MEASURED_ISL_KEY, MEASURED_OSL_KEY, MEASURED_SOURCE_KEY = "measured_isl", "measured_osl", "measured_lengths_source"
MEASURED_LENGTH_KEYS = (MEASURED_ISL_KEY, MEASURED_OSL_KEY, MEASURED_SOURCE_KEY)
#: The result's weight of each phase, and its windows with their facts.
PHASE_FRACTIONS_KEY, PHASE_WINDOWS_KEY = "phase_fractions", "phase_windows"
#: The columns of the mix table after the name and the weighted share: each phase's own share.
_PHASE_COLUMNS = {DECODE: "decode_percent", PREFILL: "prefill_percent"}
_ENCODING = "utf-8"
_FRACTION_DIGITS = 4
_TIME_DIGITS = 3


@dataclass(frozen=True)
class Workload:
    """The graded point's shape: concurrent requests, prompt tokens and output tokens of one, and, for lengths measured on
    the session's baseline rather than named by the point, what they are (empty for the point's own)."""

    conc: float
    isl: float
    osl: float
    source: str = ""

    @classmethod
    def from_hints(cls, hints: Mapping[str, str]) -> Workload | None:
        """The workload the request's hints name: the point's ``CONC``, ``ISL`` and ``OSL``, or, for a point that names no
        ``ISL`` and ``OSL``, its ``CONC`` and the measured lengths with their source; ``None`` when one is missing."""
        named = ISL_KEY in hints and OSL_KEY in hints
        isl_key, osl_key = (ISL_KEY, OSL_KEY) if named else (MEASURED_ISL_KEY, MEASURED_OSL_KEY)
        source = "" if named else str(hints.get(MEASURED_SOURCE_KEY) or "").strip()
        try:
            conc, isl, osl = (float(hints[key]) for key in (CONC_KEY, isl_key, osl_key))
        except (KeyError, ValueError):
            return None
        if not (named or source) or not all(math.isfinite(v) and v > 0 for v in (conc, isl, osl)):
            return None
        return cls(conc, isl, osl, source)


@dataclass(frozen=True)
class PhaseWindow:
    """One phase's steps: their kernels, how many, their prompt tokens, and why they give no shares (empty when they do)."""

    phase: str
    kernels: KernelWindow | None
    steps: int
    tokens: int
    reason: str

    @property
    def usable(self) -> bool:
        return not self.reason

    @property
    def step_ms(self) -> float:
        """What a step of the window takes: its kernel time over its steps; its GPU span over them when its kernels were refused,
        the kernel time being then what is left of the step."""
        if not (self.kernels and self.steps):
            return 0.0
        return (self.kernels.kernel_ms if self.usable else self.kernels.span_ms) / self.steps

    @property
    def timed(self) -> bool:
        """Whether the window says what a wave spends in its phase: it has a step time, and a prefill window its prompt tokens."""
        return self.step_ms > 0 and (self.phase != PREFILL or self.tokens > 0)

    def facts(self) -> dict[str, Any]:
        """What the result says of the window."""
        kernels = self.kernels
        return {
            "used": self.usable,
            "steps": self.steps,
            "tokens": self.tokens,
            "step_ms": round(self.step_ms, _TIME_DIGITS),
            "window_kernel_ms": round(kernels.kernel_ms, _TIME_DIGITS) if kernels else 0.0,
            "window_gpu_busy_percent": round(kernels.busy_percent, 2) if kernels else 0.0,
            "excluded_events": kernels.excluded_events if kernels else 0,
            "excluded_claimed_ms": round(kernels.excluded_claimed_ms, 2) if kernels else 0.0,
            "excluded_estimated_ms": round(kernels.excluded_estimated_ms, _TIME_DIGITS) if kernels else 0.0,
            "degraded_reason": self.reason,
        }


@dataclass(frozen=True)
class MixRow:
    """One kernel of the mix: its weighted share and the share it has in each phase's window."""

    name: str
    percent: float
    by_phase: Mapping[str, float]


@dataclass(frozen=True)
class GradedMix:
    """The shares of a graded wave: the weight of each phase (empty when degraded), the rows, why there are none, and a note
    when one window stands for the wave alone, or when measured lengths weight the two."""

    fractions: Mapping[str, float]
    rows: tuple[MixRow, ...]
    degraded_reason: str
    note: str


def phase_window(phase: str, windows: StepWindows, reference: Callable[[], Iterable[GpuEvent]]) -> PhaseWindow:
    """``phase``'s window of a graded wave from the trace's ``windows``: decode steps, or prefill and mixed steps."""
    members = (PREFILL, MIXED) if phase == PREFILL else (DECODE,)
    events = [event for member in members for event in windows.events[member]]
    steps = sum(windows.steps[member] for member in members)
    tokens = sum(windows.tokens[member] for member in members)
    if not steps:
        return PhaseWindow(phase, None, 0, 0, f"the trace annotates no {phase} step")
    kernels = kernel_window(events, reference, span_us=sum(windows.spans_us[member] for member in members))
    reason = kernels.degraded_reason
    if not reason and phase == PREFILL and not tokens:
        reason = "the trace's prefill step annotations name no prompt tokens"
    return PhaseWindow(phase, kernels, steps, tokens, reason)


def wave_ms(window: PhaseWindow, workload: Workload) -> float:
    """The time the phase takes in a wave of ``workload``, in ms, from the window's step time (see the module docstring)."""
    if window.phase == PREFILL:
        per_step = window.tokens / window.steps
        return workload.conc * workload.isl / per_step * window.step_ms
    return workload.osl * window.step_ms


def _time_fractions(timed: Sequence[PhaseWindow], workload: Workload) -> dict[str, float]:
    """The share of a wave's time each of the ``timed`` windows' phases takes; empty when the times are not finite."""
    times = {w.phase: wave_ms(w, workload) for w in timed}
    total = math.fsum(times.values())
    return {phase: ms / total for phase, ms in times.items()} if math.isfinite(total) and total > 0 else {}


def _rows(usable: Sequence[PhaseWindow], weights: Mapping[str, float]) -> tuple[MixRow, ...]:
    shares = {w.phase: w.kernels.shares for w in usable if w.kernels}
    names = {name for phase_shares in shares.values() for name in phase_shares}
    rows = []
    for name in names:
        by_phase = {phase: shares[phase].get(name, 0.0) for phase in weights}
        rows.append(MixRow(name, math.fsum(weights[phase] * share for phase, share in by_phase.items()), by_phase))
    return tuple(sorted(rows, key=lambda row: (-row.percent, row.name)))


def _stand_alone(alone: PhaseWindow, left: PhaseWindow, workload: Workload | None) -> tuple[str, str]:
    """Whether ``alone`` may stand for the wave of ``workload`` while ``left`` gives no shares: ``(degraded reason, note)``,
    the reason empty when it may. It may when its phase is more than half a wave by the two windows' step times, or when
    those cannot be taken (no workload, or a window with no step time)."""
    gone = f"the {left.phase} window gives none ({left.reason})"
    fractions = _time_fractions([alone, left], workload) if workload and alone.timed and left.timed else {}
    if not fractions:
        return "", f"the {alone.phase} window stands for the whole wave: {gone}"
    kept, lost = fractions[alone.phase], fractions[left.phase]
    if kept > 0.5:
        return "", f"the {alone.phase} window stands for the whole wave: {gone}, it is {lost:.1%} of a graded wave"
    # The window's own reason comes last: the pointer's summary is cut at 400 characters, and a window's reason can run to
    # a large part of them.
    reason = (
        f"the {left.phase} window is missing or degraded, it is {lost:.1%} of a graded wave, so the {alone.phase} "
        f"window's shares ({kept:.1%} of it) cannot stand for the wave (the {left.phase} window: {left.reason})"
    )
    return reason, ""


def graded_mix(windows: Sequence[PhaseWindow], workload: Workload | None) -> GradedMix:
    """The graded wave's shares from the phase ``windows`` that give any; degraded when none, when the two cannot be
    weighted, or when the one that gives shares is the smaller part of a wave."""
    usable = [w for w in windows if w.usable]
    if not usable:
        return GradedMix({}, (), "; ".join(f"the {w.phase} window: {w.reason}" for w in windows), "")
    note = ""
    if len(usable) == 1:
        reason, note = _stand_alone(usable[0], next(w for w in windows if not w.usable), workload)
        if reason:
            return GradedMix({}, (), reason, "")
        weights = {usable[0].phase: 1.0}
    elif workload is None:
        reason = f"the request names no {CONC_KEY}, {ISL_KEY} and {OSL_KEY} to weight the prefill and decode windows by"
        return GradedMix({}, (), reason, "")
    else:
        weights = _time_fractions(usable, workload)
        if not weights:
            return GradedMix(
                {}, (), "the time of a wave of this workload is not a finite number from the windows' step times", ""
            )
        note = f"the prefill and decode windows are weighted by {workload.source}" if workload.source else ""
    return GradedMix({phase: weights.get(phase, 0.0) for phase in WAVE_PHASES}, _rows(usable, weights), "", note)


def write_mix_table(mix: GradedMix, path: Path) -> None:
    """The mix's kernels with their weighted shares, and each phase's own, the table the op shares are read from."""
    with path.open("w", encoding=_ENCODING, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((NAME_COLUMN, SHARE_COLUMN, *_PHASE_COLUMNS.values()))
        for row in mix.rows:
            writer.writerow(
                (row.name, f"{row.percent:.6f}", *(f"{row.by_phase.get(phase, 0.0):.6f}" for phase in _PHASE_COLUMNS))
            )


def mix_fields(windows: Sequence[PhaseWindow], mix: GradedMix, table: Path) -> dict[str, Any]:
    """What a result says of its op shares: where the table is (empty when degraded), the weight of each phase, the windows
    with their facts, the events left out of the shares, why there are none, and the note on a window that stands alone."""
    used = [w.kernels for w in windows if w.usable and w.kernels]
    return {
        KERNEL_SHARES_KEY: "" if mix.degraded_reason else str(table),
        PHASE_FRACTIONS_KEY: {phase: round(fraction, _FRACTION_DIGITS) for phase, fraction in mix.fractions.items()},
        PHASE_WINDOWS_KEY: {w.phase: w.facts() for w in windows},
        EXCLUDED_EVENTS_KEY: sum(k.excluded_events for k in used),
        EXCLUDED_CLAIMED_KEY: round(math.fsum(k.excluded_claimed_ms for k in used), 2),
        OWN_DEGRADED_KEY: mix.degraded_reason,
        PHASE_NOTE_KEY: mix.note,
    }


__all__ = [
    "DECODE",
    "EXCLUDED_CLAIMED_KEY",
    "EXCLUDED_EVENTS_KEY",
    "KERNEL_SHARES_KEY",
    "MEASURED_ISL_KEY",
    "MEASURED_LENGTH_KEYS",
    "MEASURED_OSL_KEY",
    "MEASURED_SOURCE_KEY",
    "NAME_COLUMN",
    "OWN_DEGRADED_KEY",
    "PHASE_NOTE_KEY",
    "PREFILL",
    "SHARE_COLUMN",
    "WAVE_PHASES",
    "GradedMix",
    "MixRow",
    "PhaseWindow",
    "Workload",
    "graded_mix",
    "mix_fields",
    "phase_window",
    "wave_ms",
    "write_mix_table",
]
