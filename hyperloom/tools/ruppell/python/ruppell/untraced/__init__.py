# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A kernel's time without the tracer.

With dispatch tracing on, a kernel launch occupies the device longer than it does untraced, and the kernel's record
holds that time. A traced step's kernel time can then add up to more than the whole step takes when nothing traces
it. The records are what the device did under tracing; they are not what the program does without it.

An **estimator** answers one question for one rank and step kind: what do these kernels take with the tracer off,
and what does the answer rest on. Estimators are registered by name, and a report uses every one whose inputs the
run has:

- ``steps``: the run's own untraced steps, on a run recorded with detail sampling (``ruppell.untraced.steps``);
- ``reference``: an untraced step period given from outside, measured on the same program with no tracer
  (``ruppell.untraced.reference``);
- ``replay``: kernels of one family timed alone on the device (``ruppell.untraced.replay``).

    from ruppell import untraced
    found = untraced.estimate(untraced.Inputs(kind="decode", traced_period_us=1000.0, untraced_period_us=900.0,
                                              kernels_per_step=100.0, kernel_us_per_step=950.0,
                                              steps_traced=5, steps_untraced=5))
    best = untraced.answer(found)          # the estimate a report prints, or None

An estimator never changes a record: the corrected figures stand beside the recorded ones. To add one, write a
function from ``Inputs`` to ``Estimate`` and register it: ``@untraced.register("name")``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

#: The estimators that ship with ruppell, in the order a report asks them.
_SHIPPED = ("steps", "reference", "replay")

__all__ = [
    "Estimate",
    "Inputs",
    "Kernel",
    "KernelEstimate",
    "Span",
    "answer",
    "estimate",
    "estimators",
    "refuse",
    "register",
]


@dataclass(frozen=True)
class Kernel:
    """One kernel of a step kind, by name: its calls and its recorded time in a traced step, on average."""

    name: str
    calls_per_step: float
    us_per_step: float


@dataclass(frozen=True)
class Inputs:
    """What an estimator is given for one rank and step kind. Times are microseconds; a period is a step's begin
    to its end on the host, the median over the kind's steps at one number of requests."""

    kind: str
    traced_period_us: float
    kernels_per_step: float
    kernel_us_per_step: float
    untraced_period_us: Optional[float] = None
    steps_traced: int = 0
    steps_untraced: int = 0
    kernels: Tuple[Kernel, ...] = ()
    reference_period_us: Optional[float] = None
    replayed_us_per_call: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Span:
    """A pair of bounds, low and high."""

    low: float
    high: float


@dataclass(frozen=True)
class KernelEstimate:
    """One kernel's time a call: as recorded, and without the tracer."""

    name: str
    calls_per_step: float
    recorded_us_per_call: float
    untraced_us_per_call: Span


@dataclass(frozen=True)
class Estimate:
    """An estimator's answer for a step kind, or why it has none (``refused``).

    ``untraced_us`` is the kind's kernel time a step without the tracer and ``cost_us_per_kernel`` what tracing
    added to a kernel's record, each a pair of bounds; an estimator that measures single kernels only leaves both
    empty and fills ``kernels``. ``rests_on`` is the sentence a report prints with the figures."""

    estimator: str
    kind: str
    recorded_us: float
    untraced_us: Optional[Span] = None
    cost_us_per_kernel: Optional[Span] = None
    kernels: Tuple[KernelEstimate, ...] = ()
    rests_on: str = ""
    refused: Optional[str] = None


Estimator = Callable[[Inputs], Estimate]

_ESTIMATORS: Dict[str, Estimator] = {}


def register(name: str) -> Callable[[Estimator], Estimator]:
    """Register an estimator under ``name``. A name is registered once."""

    def add(fn: Estimator) -> Estimator:
        if name in _ESTIMATORS:
            raise ValueError(f"an estimator named {name!r} is registered already")
        _ESTIMATORS[name] = fn
        return fn

    return add


def estimators() -> Tuple[str, ...]:
    """The registered estimators' names, in the order they were registered."""
    _load()
    return tuple(_ESTIMATORS)


def refuse(name: str, inputs: Inputs, why: str) -> Estimate:
    """An estimator's answer when it has none."""
    return Estimate(estimator=name, kind=inputs.kind, recorded_us=inputs.kernel_us_per_step, refused=why)


def estimate(inputs: Inputs, names: Optional[Sequence[str]] = None) -> List[Estimate]:
    """Every registered estimator's answer for ``inputs`` (or those of ``names``), the refusals among them."""
    _load()
    unknown = [n for n in names or () if n not in _ESTIMATORS]
    if unknown:
        raise KeyError(f"no estimator named {', '.join(unknown)}; registered: {', '.join(_ESTIMATORS)}")
    return [_ESTIMATORS[n](inputs) for n in (names or _ESTIMATORS)]


def answer(found: Sequence[Estimate]) -> Optional[Estimate]:
    """The estimate a report prints: the first that bounds the kind's kernel time, in the order given, with the
    single kernels another estimator measured put in place of its own figures for them. None when nothing
    bounds the kind."""
    whole = next((e for e in found if e.refused is None and e.untraced_us is not None), None)
    if whole is None:
        return None
    measured = {k.name: k for e in found if e.refused is None and e.untraced_us is None for k in e.kernels}
    if not measured:
        return whole
    kernels = tuple(measured.get(k.name, k) for k in whole.kernels)
    names = sorted({e.estimator for e in found if e.refused is None and e.untraced_us is None})
    rests = f"{whole.rests_on}; {len(measured)} kernels are as measured alone ({', '.join(names)})"
    return Estimate(
        estimator=whole.estimator,
        kind=whole.kind,
        recorded_us=whole.recorded_us,
        untraced_us=whole.untraced_us,
        cost_us_per_kernel=whole.cost_us_per_kernel,
        kernels=kernels,
        rests_on=rests,
    )


def _load() -> None:
    """Import the estimators that ship with ruppell: each registers itself when it is first imported."""
    for module in _SHIPPED:
        importlib.import_module(f"{__name__}.{module}")
