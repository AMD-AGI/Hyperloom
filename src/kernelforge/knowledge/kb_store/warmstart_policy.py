# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How wide, how cheap and how long a KB warm start is allowed to search.

Two independent warm starts read these: the forge loop's and the FlyDSL rewrite path's. They address different
identities, so their records never mix, but the search is the same shape and two copies of these numbers would drift.
"""

from __future__ import annotations

#: How many best-ranked prior solutions a warm start reads. More than one, so a champion that fails to apply still
#: leaves something to fall back to, and so a claim that does not survive measurement can lose to one that does. Every
#: candidate read may be measured, so this also bounds the trials; :data:`BUDGET_SEC` bounds their wall time.
TOP_K = 10

#: The lowest claimed speedup worth spending a trial on. A trial's cost scales with how slow the candidate is, since
#: the correctness suite and the benchmark both run the kernel, so a port orders of magnitude off the pace can spend
#: the whole search budget on itself. The claim is not comparable across tasks -- it was computed over whatever cases
#: the producing task scored -- so it can only screen for that catastrophe; measurement ranks the survivors.
MIN_CLAIMED_SPEEDUP = 0.3

#: Wall-clock ceiling on the whole candidate search, in seconds. One candidate is a compile plus a correctness suite
#: plus a benchmark, around 15 minutes on the heaviest kernel measured here, so an unbounded search over a
#: well-populated identity spends hours before the agent's first edit. On expiry the best already measured is adopted.
BUDGET_SEC = 1800


def below_floor(claimed_speedup: float | None) -> bool:
    """Whether a candidate's claim puts it under the floor.

    An unrecorded claim is not under it: nothing was claimed, so nothing is contradicted.
    """
    if claimed_speedup is None:
        return False
    return float(claimed_speedup) < MIN_CLAIMED_SPEEDUP
