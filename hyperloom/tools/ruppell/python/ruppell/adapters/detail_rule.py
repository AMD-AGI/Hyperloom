# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Detail sampling's rule for the serving adapters (vLLM, SGLang): which engine steps get kernel detail.

RUPPELL_DETAIL=K/N gives K of every N engine steps kernel detail. Each window of N step ids owes K detail steps,
paid by its first steps whose kind is not skipped. RUPPELL_DETAIL_SKIP lists those kinds, by default prefill,
mixed and empty:
- **prefill and mixed:** they carry first tokens. A detail step costs the host the profiler SDK's dispatch tracing
  (about +9 ms on a 1,024-token Qwen3-8B prefill step on MI350X), and in a burst every request queued behind such a
  step waits that much longer. On vLLM, the mean C32 TTFT rose 11-14 ms where a window fell in the first C32 burst,
  and not at all in the next burst, which it missed.
- **empty:** it has no kernels to trace.

So with the default, the K detail steps are decode steps, which a detail step slows by about 0.85 ms. With
RUPPELL_DETAIL_SKIP empty ("" or "none"), the windows are by step id alone, `id mod N < K`, as before 0.12.3.
RUPPELL_DETAIL_KINDS still adds steps of a kind at a rate of their own, prefill and mixed included: asking for them
is asking for their cost.

Every rank receives the same scheduler output, so the same sequence of step kinds, and picks the same steps.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

#: The adapter state's key for the engine steps a server's profile window has recorded: None outside the window, absent
#: where no such window decides (ruppell.adapters.torch_profiler).
RECORDING = "recording"
KINDS = ("decode", "prefill", "mixed", "empty")
SKIP_DEFAULT = ("prefill", "mixed", "empty")


def skip_kinds(environ=None) -> Tuple[str, ...]:
    """RUPPELL_DETAIL_SKIP: the step kinds a detail window never lands on. Unset: SKIP_DEFAULT; "" or "none": none
    (windows by step id alone); else a comma list of KINDS."""
    env = os.environ if environ is None else environ
    v = env.get("RUPPELL_DETAIL_SKIP")
    if v is None:
        return SKIP_DEFAULT
    v = v.strip()
    if v in ("", "none"):
        return ()
    out = tuple(x.strip() for x in v.split(",") if x.strip())
    bad = [k for k in out if k not in KINDS]
    if bad:
        raise ValueError(f"RUPPELL_DETAIL_SKIP={v}: unknown kind {bad[0]!r} (want some of {', '.join(KINDS)}, or none)")
    return out


def applied(kn: Optional[Tuple[int, int]], kinds: Dict[str, Tuple[int, int]], skip: Tuple[str, ...]) -> dict:
    """The rule a serving adapter applied, for the process's context (key ``detail_rule``): what RUPPELL_DETAIL
    (``kn``), RUPPELL_DETAIL_KINDS (``kinds``) and RUPPELL_DETAIL_SKIP (``skip``) came to, defaults included, so a
    reader need not know which switch wins.

    - ``detail``: "all" (every engine step has kernel detail), or [K, N] (K of every N engine steps).
    - ``covers``: the step kinds those K steps are taken from. With "all", every kind.
    - ``kinds``: the kinds with a rate of their own, each [K, N] counted within the kind, added to what ``detail``
      gives them.
    - ``skip``: the kinds with no kernel detail at all: not covered, and no rate of their own.

    Every kind of KINDS stands in ``covers``, in ``kinds`` or in ``skip``, and only the first two can share one.
    With "all" the other two switches have no effect, and the record says so: no rates, nothing skipped."""
    if kn is None:
        return {"detail": "all", "covers": list(KINDS), "kinds": {}, "skip": []}
    return {
        "detail": [int(kn[0]), int(kn[1])],
        "covers": [k for k in KINDS if k not in skip],
        "kinds": {k: [int(kinds[k][0]), int(kinds[k][1])] for k in KINDS if k in kinds},
        "skip": [k for k in KINDS if k in skip and k not in kinds],
    }


def applied_steps(window: Optional[Tuple[int, int]]) -> dict:
    """The same record from an adapter whose detail is a window of its own steps (training): "all", or the
    training steps A..B, both included, counted from 1."""
    if window is None:
        return {"detail": "all"}
    return {"detail": "steps", "steps": [int(window[0]), int(window[1])]}


def window_detail(state: dict, sid: int, kind: Optional[str], kn: Tuple[int, int], skip: Tuple[str, ...]) -> bool:
    """Whether engine step ``sid`` of ``kind`` gets detail under RUPPELL_DETAIL=K/N (``kn``). Without ``skip``, the
    window's first K step ids. With it, each window (sid // N) owes K detail steps, paid by its first steps whose kind
    is not skipped. A debt left at the window's end lapses, and the next window owes K afresh. ``state`` keeps the
    window and the debt between calls."""
    k, n = kn
    if not skip:
        return (sid % n) < k
    w = sid // n
    if state.get("detail_window") != w:
        state["detail_window"] = w
        state["detail_owed"] = k
    if state.get("detail_owed", 0) > 0 and kind not in skip:
        state["detail_owed"] -= 1
        return True
    return False


def closed(state: dict) -> bool:
    """Whether the next engine step is outside the server's profile window: nothing of it is recorded."""
    import ruppell

    if state.get(RECORDING, ()) is not None:
        return False
    if state.get("detail", True):  # the start-up has ended
        ruppell.detail(False)
        state["detail"] = False
    return True


def sample(state: dict, sid: int, kind: Optional[str] = None) -> Optional[bool]:
    """RUPPELL_DETAIL and RUPPELL_DETAIL_KINDS for engine step ``sid`` of ``kind``, in a serving adapter whose
    state is ``state``: the tool's kernel detail is switched where the step's differs from the one in force.
    Returns whether the step is a sampled detail step (None: full detail, every step traced)."""
    import ruppell

    kn, window = state.get("sampling"), state.get(RECORDING)
    if kn is None and window is None:
        return None
    # the kind comes from the scheduler output every rank receives, so ranks agree
    on = kn is None or window_detail(state, sid, kind, kn, state.get("detail_skip", ()))
    rate = state.get("detail_kinds", {}).get(kind)
    if rate is not None:
        counts = state.setdefault("kind_count", {})
        i = counts.get(kind, 0)
        counts[kind] = i + 1
        on = on or (i % rate[1]) < rate[0]
    if on and window is not None:
        window.append(sid)
    if on != state.get("detail", True):
        ruppell.detail(on)
        state["detail"] = on
    return on
