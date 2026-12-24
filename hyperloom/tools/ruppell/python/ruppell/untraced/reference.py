# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An untraced step period given from outside: the same program, run with no tracer.

A run traced in full has no untraced step of its own, and a trace read from another profiler has none either. When
the same program was also run with no tracer, a step's period in that run stands in for the untraced period:
``Inputs.reference_period_us``. The arithmetic is ``ruppell.untraced.steps``'s; the report says the period was
given, not measured in the run.

The two runs must be the same program on the same device at the same load: the estimate is only as good as that.
"""

from __future__ import annotations

from ruppell.untraced import Estimate, Inputs, refuse, register
from ruppell.untraced.steps import from_period

NAME = "reference"
NOT_GIVEN = "no untraced step period was given for this kind"
RESTS_ON = (
    "an untraced step period given from outside (the same program with no tracer): a step's kernels fit in that "
    "step, and tracing put into their records no more than it lengthened the step by"
)


@register(NAME)
def reference(inputs: Inputs) -> Estimate:
    """The estimate from a period measured on the same program with no tracer."""
    if inputs.reference_period_us is None:
        return refuse(NAME, inputs, NOT_GIVEN)
    return from_period(NAME, inputs, inputs.reference_period_us, RESTS_ON)
