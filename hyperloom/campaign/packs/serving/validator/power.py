#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Sample the campaign's cards while the bench runs, and summarise the window.

Started in the background by the pack's bench before the MEASURED replay and signalled when it
ends, so the window is the replay and not the warmup: a warmup is cold and drags the mean down.

    power.py --gpu-ids 0,1 --out power.json [--interval 2]

On SIGTERM (or SIGINT) it writes ``--out`` and exits 0. The file is the bench's to merge into
``bench_output.json``; no reader of this script needs the samples themselves.

Two kinds of number come out of it, and they are not equally trustworthy:

- **Sampled** (``avg_power_w``, ``peak_power_w``): instantaneous ``socket_power`` reads, so they
  are lower bounds and their error depends on the sampling rate. Decimating a 2 s series to 10 s
  lowers the sampled peak on a bursty workload and barely moves it on a flat one, so the default
  interval is 2 s and a coarser one understates the peak.
- **Counter-derived** (``ppt_limited_pct``): differences of the firmware's monotonic
  ``ppt_accumulated`` against ``accumulation_counter``, which account for 100% of the window and
  are exact at ANY sampling rate. This is the honest answer to "is the cap binding", and it is
  the number to gate on when the question is whether the part wanted more power than it had.

Absent or unreadable ``amd-smi`` is not an error: the file is simply not written, every field is
missing from the bench result, and Arbor leaves a guard it cannot read unchecked and says so in
the row. A bench that failed to measure power must not fail an iteration that served correctly.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import subprocess
import sys
import time
from typing import NamedTuple

log = logging.getLogger(__name__)

# A card this idle across a whole bench was not running it. Below the threshold the reading is
# reported as measured; at or above it the fields a guard reads are withheld and the reason given.
IDLE_IS_THE_WRONG_CARD_PCT = 99.0

_STOP = False


def _stop(_signum, _frame) -> None:
    global _STOP
    _STOP = True


def _xcd_sum(v):
    """A per-XCD counter summed over its dies, with the count: amd-smi nests them under ``xcp_N``."""
    if isinstance(v, dict) and any(str(k).startswith("xcp") for k in v):
        nums = [n for part in v.values() if isinstance(part, list) for n in (_num(x) for x in part) if n is not None]
        return (sum(nums), len(nums)) if nums else (None, 0)
    n = _num(v)
    return (n, 1) if n is not None else (None, 0)


def _num(v):
    """``v`` as a float, or None: amd-smi reports either a scalar or ``{value, unit}``."""
    if isinstance(v, dict):
        v = v.get("value")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def sample(ids: set[int] | None) -> list[dict]:
    """One reading per card of the campaign, or every card when ``ids`` is None.

    amd-smi lists every card of the node whatever the visibility masks say, so a campaign on one
    card of eight must select its own: averaging in seven idle cards understates its draw roughly
    eightfold, which would make a power guard pass whatever the server did.
    """
    # -p is power, -v the throttle accumulators (-t is TEMPERATURE and carries none of them).
    # -g asks only for the campaign's cards: a whole-node call takes several times longer than a
    # one-card call and can use much of a 2 s interval. Asking for less is what keeps the sampler
    # ahead of its own period.
    cmd = ["amd-smi", "metric", "-p", "-v", "--json"]
    if ids:
        cmd += ["-g", *(str(i) for i in sorted(ids))]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    rows = []
    for g in json.loads(out)["gpu_data"]:
        gpu = g.get("gpu")
        if ids is not None and gpu not in ids:
            continue
        th = g.get("throttle", {})
        low, xcds = _xcd_sum(th.get("low_utilization_accumulated"))
        rows.append(
            {
                "gpu": gpu,
                "power_w": _num(g.get("power", {}).get("socket_power")),
                "acc": _num(th.get("accumulation_counter")),
                "ppt_acc": _num(th.get("ppt_accumulated")),
                "low_acc": low,
                "xcds": xcds,
            }
        )
    return rows


class Window(NamedTuple):
    """What the sampler holds of a window, each by card: the first and the last reading, the peak draw, the sum
    of the draws and how many there were."""

    first: dict[int, dict]
    last: dict[int, dict]
    peak: dict[int, float]
    total: dict[int, float]
    n: dict[int, int]


def _ppt_limited_pct(cards: list[int], window: Window) -> float | None:
    """PPT-limited time: the share of firmware ticks the card wanted more power than its cap allowed.
    Counter-derived, so a coarse sampling interval does not hide a short burst. None when no card's counters say."""
    fracs = []
    for c in cards:
        a, b = window.first.get(c), window.last.get(c)
        if not a or not b:
            continue
        d_acc, d_ppt = (b.get("acc") or 0) - (a.get("acc") or 0), (b.get("ppt_acc") or 0) - (a.get("ppt_acc") or 0)
        if d_acc > 0:
            fracs.append(max(0.0, min(1.0, d_ppt / d_acc)))
    return round(100.0 * sum(fracs) / len(fracs), 2) if fracs else None


def _idle_pct(cards: list[int], window: Window) -> float | None:
    """The share of the window the cards spent in low utilisation; None when no card's counters say.

    Were these the cards that did the work? The same counter block says what share of the window
    each card spent in low utilisation. A card idle for essentially the whole of a bench is not
    the card the bench ran on, and reporting its draw would be worse than reporting nothing: a
    watt cap held against an idle card passes every candidate, silently, forever.

    It happens: with ROCR_VISIBLE_DEVICES=0 set for the server, the work can land on a card
    that amd-smi numbers differently, because ROCr's enumeration inside the container is not amd-smi's.
    A sampler told "card 0" then measures an idle card and reports a plausible idle wattage.
    """
    idles = []
    for c in cards:
        a, b = window.first.get(c), window.last.get(c)
        if not a or not b or not a.get("xcds"):
            continue
        d_acc = (b.get("acc") or 0) - (a.get("acc") or 0)
        d_low = (b.get("low_acc") or 0) - (a.get("low_acc") or 0)
        if d_acc > 0:
            idles.append(max(0.0, min(1.0, d_low / (d_acc * a["xcds"]))))
    return 100.0 * sum(idles) / len(idles) if idles else None


def _the_wrong_cards(cards: list[int], idle_pct: float, result: dict) -> dict:
    """Keep the evidence, drop the verdict: no power metric a guard could read."""
    cards_s = ",".join(str(c) for c in cards)
    return {
        "power_error": (
            f"the sampled card(s) {cards_s} were {idle_pct:.1f}% idle for the whole window, so they are "
            f"not the cards this bench ran on -- check that gpu_ids names the cards amd-smi numbers, not the "
            f"server's own device numbers (ROCR_VISIBLE_DEVICES remaps them)"
        ),
        "gpu_idle_pct": round(idle_pct, 2),
        "power_num_gpus": len(cards),
        "power_window_s": result["power_window_s"],
        "power_samples": result["power_samples"],
    }


def summarise(window: Window, seconds: float) -> dict:
    """The window's power, per GPU and across the campaign's cards."""
    peak, total, n = window.peak, window.total, window.n
    cards = sorted(c for c in n if n[c])
    if not cards:
        return {}
    means = [total[c] / n[c] for c in cards]
    avg_per_gpu = sum(means) / len(means)
    result = {
        "avg_power_w": round(avg_per_gpu, 1),  # per GPU: what --max-power-w caps
        "peak_power_w": round(max(peak[c] for c in cards), 1),  # per GPU, sampled: a lower bound
        "total_power_w": round(sum(means), 1),
        "power_num_gpus": len(cards),
        "power_window_s": round(seconds, 1),
        "power_samples": min(n[c] for c in cards),
        "energy_kwh": round(sum(means) * seconds / 3_600_000.0, 4),
    }
    ppt_limited_pct = _ppt_limited_pct(cards, window)
    if ppt_limited_pct is not None:
        result["ppt_limited_pct"] = ppt_limited_pct
    idle_pct = _idle_pct(cards, window)
    if idle_pct is not None:
        result["gpu_idle_pct"] = round(idle_pct, 2)
        if idle_pct >= IDLE_IS_THE_WRONG_CARD_PCT:
            return _the_wrong_cards(cards, idle_pct, result)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-ids", default="", help="the campaign's cards, e.g. 0,1; empty means every card")
    p.add_argument("--out", required=True)
    p.add_argument("--interval", type=float, default=2.0)
    a = p.parse_args(argv)

    ids = {int(x) for x in a.gpu_ids.replace(" ", "").split(",") if x != ""} or None
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    first: dict[int, dict] = {}
    last: dict[int, dict] = {}
    peak: dict[int, float] = {}
    total: dict[int, float] = {}
    n: dict[int, int] = {}
    t0 = time.monotonic()

    while not _STOP:
        due = time.monotonic() + a.interval
        try:
            rows = sample(ids)
        except Exception:  # a transient amd-smi failure must not end the window
            log.debug("amd-smi gave no sample", exc_info=True)
            time.sleep(max(0.0, due - time.monotonic()))
            continue
        for r in rows:
            c, w = r["gpu"], r["power_w"]
            first.setdefault(c, r)
            last[c] = r
            if w is not None:
                peak[c] = max(peak.get(c, 0.0), w)
                total[c] = total.get(c, 0.0) + w
                n[c] = n.get(c, 0) + 1
        # Sleep what is LEFT of the interval. Sleeping a full one after a ~1 s call made the real
        # period 3 s for a requested 2 s, and a coarser period understates the peak.
        time.sleep(max(0.0, due - time.monotonic()))

    out = summarise(Window(first, last, peak, total, n), time.monotonic() - t0)
    if out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
