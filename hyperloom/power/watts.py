# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The watts of a measured round: whether the round's recorder runs, and what ``bench.json`` carries of it.

A round of ``inference_suite`` can record the power of the server's cards over its measured window: its config's
``telemetry.gpu`` turns the recorder on, and its report then holds a summary of the window's energy (``power``).
The front door turns the recorder on for every measured round, a campaign's, a reading's and a sweep point's,
unless no round on this host can be sampled, by Hyperloom 1.x's own rule (``unavailable``). Then it copies the
summary's figures into ``bench.json`` as plain numbers, so that a report can show them beside the throughput and a
limit can be held to them.

The figures, and which of the suite's each is:

- ``gpu_power_total_w``: the mean power of the server's cards over the measured window, summed over the cards
  (the suite's ``avg_total_gpu_power_w``: the window's energy over its length). What a budget for the whole
  server is held to.
- ``gpu_power_avg_w``: the same for one card on average, the total over the number of cards (the suite's
  ``avg_power_w``; Hyperloom 1.x's name for it).
- ``gpu_power_by_gpu_w``: each card's own mean power, by its ``amd-smi`` index (the suite's
  ``per_gpu_avg_power_w``; 1.x's name). ``gpu_power_gpu<N>_w`` is the same figure as a number of its own, one
  for each card, for a reader that takes numbers by name.
- ``gpu_energy_j``: the window's energy (``total_gpu_energy_j``).
- ``joules_per_output_token``, and its inverse ``output_tokens_per_joule``: the energy for each token the
  window served, and the tokens for each joule, which is the throughput for each watt.
- ``power_throttle_fraction_max``: the largest share of the window a card spent throttled by its power limit.
- ``power_valid``: 1 when the figures above are measured, 0 when they are not. With 0 none of them is written,
  and ``power_unmeasured`` says why. A round's power that could not be measured takes nothing from the round:
  its throughput stands.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hyperloom.power.gpu_power_settings import gpu_power_sampling_unavailable

TOTAL_W = "gpu_power_total_w"
AVG_W = "gpu_power_avg_w"
BY_GPU_W = "gpu_power_by_gpu_w"
ENERGY_J = "gpu_energy_j"
JOULES_PER_OUTPUT_TOKEN = "joules_per_output_token"
TOKENS_PER_JOULE = "output_tokens_per_joule"
THROTTLE = "power_throttle_fraction_max"
VALID = "power_valid"
UNMEASURED = "power_unmeasured"

#: bench.json's name -> the suite's, for the figures copied as they are.
_COPIED = {
    TOTAL_W: "avg_total_gpu_power_w",
    AVG_W: "avg_power_w",
    ENERGY_J: "total_gpu_energy_j",
    JOULES_PER_OUTPUT_TOKEN: "joules_per_output_token",
    THROTTLE: "power_throttle_fraction_max",
}
#: The recorder's sampling interval in seconds, when the round's config names none.
INTERVAL_SEC = 1.0


def card_key(card: object) -> str:
    """The name of one card's own mean power in ``bench.json``."""
    return f"gpu_power_gpu{card}_w"


def unavailable() -> str:
    """Why no round on this host can be sampled, or ``""``: Hyperloom 1.x's rule, as its reader carries it. The
    sampler is off when ``HYPERLOOM_GPU_POWER_SAMPLING`` says 0, and when there is no ``amd-smi`` to read."""
    return gpu_power_sampling_unavailable()


def telemetry(section: object, off: str) -> dict[str, Any]:
    """A round config's ``telemetry`` section with the cards' recorder on, or off when ``off`` says why it cannot
    run. What else the section holds stays as it is."""
    held = dict(section) if isinstance(section, Mapping) else {}
    gpu = dict(held.get("gpu")) if isinstance(held.get("gpu"), Mapping) else {}
    gpu.setdefault("interval_sec", INTERVAL_SEC)
    gpu["enabled"] = not off
    held["gpu"] = gpu
    held.setdefault("kv", {"enabled": False})
    return held


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _unmeasured(why: str) -> dict[str, Any]:
    return {VALID: 0, UNMEASURED: why}


def figures(report: Mapping[str, Any] | None, off: str = "") -> dict[str, Any]:
    """What ``bench.json`` says of a round's power, from the round's report. ``off``: why the recorder did not run,
    when it did not. Every figure is the suite's own; none is made up, and a summary that is not valid gives
    ``power_valid`` 0 and the reason alone."""
    if off:
        return _unmeasured(off)
    summary = (report or {}).get("power")
    if not isinstance(summary, Mapping):
        return _unmeasured("the round's report holds no power summary")
    if summary.get("power_valid") != 1:
        reasons = [str(reason) for reason in summary.get("reasons") or [] if reason]
        return _unmeasured("the recorder's energy is not valid" + (f": {', '.join(reasons)}" if reasons else ""))
    total = _number(summary.get(_COPIED[TOTAL_W]))
    if total is None or total <= 0:
        return _unmeasured("the power summary holds no total for the server's cards")
    out: dict[str, Any] = {VALID: 1}
    for name, theirs in _COPIED.items():
        value = _number(summary.get(theirs))
        if value is not None:
            out[name] = value
    by_gpu = summary.get("per_gpu_avg_power_w")
    if isinstance(by_gpu, Mapping):
        cards = {str(card): _number(watts) for card, watts in by_gpu.items()}
        if cards and all(watts is not None for watts in cards.values()):
            out[BY_GPU_W] = cards
            out.update({card_key(card): watts for card, watts in cards.items()})
    each = out.get(JOULES_PER_OUTPUT_TOKEN)
    if each is not None and each > 0:
        out[TOKENS_PER_JOULE] = 1.0 / each
    return out


def of_reading(bench: Mapping[str, Any]) -> dict[str, Any] | None:
    """A measurement's power for a report, from what its ``bench.json`` (or the mean of its rounds') holds: the
    server's cards' watts, a card's, each card's, and the tokens for each joule. ``None`` when no watts were
    measured. ``power_valid`` is 1 only when every round of the measurement was."""
    total = _number(bench.get(TOTAL_W))
    if total is None:
        return None
    by_gpu = bench.get(BY_GPU_W)
    return {
        TOTAL_W: total,
        AVG_W: _number(bench.get(AVG_W)),
        BY_GPU_W: dict(by_gpu) if isinstance(by_gpu, Mapping) else None,
        ENERGY_J: _number(bench.get(ENERGY_J)),
        TOKENS_PER_JOULE: _number(bench.get(TOKENS_PER_JOULE)),
        THROTTLE: _number(bench.get(THROTTLE)),
        VALID: 1 if _number(bench.get(VALID)) == 1.0 else 0,
    }


__all__ = [
    "AVG_W",
    "BY_GPU_W",
    "ENERGY_J",
    "JOULES_PER_OUTPUT_TOKEN",
    "THROTTLE",
    "TOKENS_PER_JOULE",
    "TOTAL_W",
    "UNMEASURED",
    "VALID",
    "card_key",
    "figures",
    "of_reading",
    "telemetry",
    "unavailable",
]
