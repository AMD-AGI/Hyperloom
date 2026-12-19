# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The run's own untraced steps: what a traced step's kernels take with the tracer off.

On a run recorded with detail sampling (``RUPPELL_DETAIL=K/N``) the steps outside the sample run with dispatch
tracing off, and the run has every step's period on the host. For one step kind, with ``S_t`` and ``S_u`` the
traced and the untraced period, ``K_t`` the recorded kernel time of a traced step and ``n`` its kernels:

- **high** is ``min(K_t, S_u)``: kernels on one queue cannot take longer than the step they run in;
- **low** is ``K_t - (S_t - S_u)``, never under 0: tracing made the step ``S_t - S_u`` longer, and at most all of
  that is inside the kernels' records;
- **the cost a kernel** is from ``(K_t - high) / n`` to ``(K_t - low) / n``.

The split over the kernels is a model. Every launch gives up the same cost, and never more than ``SHARE_CAP`` of
its own recorded time, since a kernel shorter than the cost cannot have been lengthened by all of it; the cost is
solved so that the kernels add up to the bound. It is firm for the long kernels, which carry the time, and least
certain for the shortest.

``from_period`` is the same arithmetic for any untraced period, which ``ruppell.untraced.reference`` uses too.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from ruppell.untraced import Estimate, Inputs, KernelEstimate, Span, refuse, register

NAME = "steps"
#: Steps of each sort, traced and untraced, a kind needs at one number of requests before its medians are used.
MIN_STEPS = 3
#: The most of its own recorded time a launch gives up.
SHARE_CAP = 0.5
_BISECTIONS = 60

NO_UNTRACED = "the run has no untraced step of this kind: record it with detail sampling (RUPPELL_DETAIL=K/N)"
FEW_STEPS = f"fewer than {MIN_STEPS} traced or {MIN_STEPS} untraced steps of this kind at one number of requests"
NO_KERNELS = "no kernel is recorded in a traced step of this kind"
PAST_PERIOD = (
    "a traced step's kernels take longer than the step's period on the host: the step does not wait for its "
    "kernels, so its period bounds nothing"
)
RESTS_ON = (
    "the run's own untraced steps: a step's kernels fit in the untraced step, and tracing put into their records "
    "no more than it lengthened the step by"
)


def bounds(recorded_us: float, traced_period_us: float, untraced_period_us: float) -> Span:
    """The kernel time a step without the tracer, low and high, from the recorded kernel time of a traced step and
    the two periods."""
    longer = max(0.0, traced_period_us - untraced_period_us)
    high = min(recorded_us, untraced_period_us)
    return Span(low=min(high, max(0.0, recorded_us - longer)), high=high)


def cost_per_launch(launches: Sequence[Tuple[float, float]], excess_us: float) -> float:
    """The cost ``c`` with ``sum(n * min(c, SHARE_CAP * t)) == excess_us`` over ``launches``, each a kernel's
    recorded time a call ``t`` and its calls ``n``. When every launch at its cap gives less than the excess, the
    largest cap is returned: the launches cannot account for all of it."""
    caps = [SHARE_CAP * t for t, _ in launches]
    if not caps or excess_us <= 0:
        return 0.0
    low, high = 0.0, max(caps)
    if sum(n * cap for cap, (_, n) in zip(caps, launches)) <= excess_us:
        return high
    for _ in range(_BISECTIONS):
        mid = (low + high) / 2
        if sum(n * min(mid, cap) for cap, (_, n) in zip(caps, launches)) < excess_us:
            low = mid
        else:
            high = mid
    return high


def split(inputs: Inputs, untraced_us: Span) -> Tuple[KernelEstimate, ...]:
    """Each named kernel's time a call without the tracer, low and high: the kind's bounds spread over its
    launches by ``cost_per_launch``."""
    named = [k for k in inputs.kernels if k.calls_per_step > 0]
    launches = [(k.us_per_step / k.calls_per_step, k.calls_per_step) for k in named]
    total = sum(k.us_per_step for k in named)
    if not named or inputs.kernel_us_per_step <= 0:
        return ()
    # the named kernels' part of what the bounds take off the kind
    share = total / inputs.kernel_us_per_step
    least = cost_per_launch(launches, (inputs.kernel_us_per_step - untraced_us.high) * share)
    most = cost_per_launch(launches, (inputs.kernel_us_per_step - untraced_us.low) * share)
    out: List[KernelEstimate] = []
    for k, (t, _) in zip(named, launches):
        cap = SHARE_CAP * t
        out.append(
            KernelEstimate(
                name=k.name,
                calls_per_step=k.calls_per_step,
                recorded_us_per_call=t,
                untraced_us_per_call=Span(low=t - min(most, cap), high=t - min(least, cap)),
            )
        )
    return tuple(out)


def from_period(name: str, inputs: Inputs, untraced_period_us: float, rests_on: str) -> Estimate:
    """The estimate for a step kind whose untraced period is ``untraced_period_us``, under the estimator's
    ``name``; a refusal when the traced step bounds nothing."""
    recorded = inputs.kernel_us_per_step
    if recorded <= 0 or inputs.kernels_per_step <= 0:
        return refuse(name, inputs, NO_KERNELS)
    if recorded > inputs.traced_period_us:
        return refuse(name, inputs, PAST_PERIOD)
    untraced = bounds(recorded, inputs.traced_period_us, untraced_period_us)
    n = inputs.kernels_per_step
    return Estimate(
        estimator=name,
        kind=inputs.kind,
        recorded_us=recorded,
        untraced_us=untraced,
        cost_us_per_kernel=Span(low=(recorded - untraced.high) / n, high=(recorded - untraced.low) / n),
        kernels=split(inputs, untraced),
        rests_on=rests_on,
    )


@register(NAME)
def steps(inputs: Inputs) -> Estimate:
    """The estimate from the run's own untraced steps of the kind."""
    if inputs.untraced_period_us is None:
        return refuse(NAME, inputs, NO_UNTRACED)
    if min(inputs.steps_traced, inputs.steps_untraced) < MIN_STEPS:
        return refuse(NAME, inputs, FEW_STEPS)
    return from_period(NAME, inputs, inputs.untraced_period_us, RESTS_ON)
