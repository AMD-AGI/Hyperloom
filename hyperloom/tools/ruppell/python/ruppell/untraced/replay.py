# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Kernels of one family timed alone on the device, with no tracer loaded.

A **family** is a sort of kernel that can be made again from what a run recorded of it: a GEMM from its operands'
shapes and types, say. Its replay makes each distinct call again, many times back to back, and takes the wall
clock over the calls with the device synchronized at both ends. It writes what it measured into the run:

    RUN/untraced/FAMILY.json
    {"family": "gemm", "method": "calls back to back, the wall clock over them",
     "kernels": [{"name": "...", "us_per_call": 12.5}, ...]}

This module reads those files (``load``) and gives each kernel a replay measured its time (the estimator
``replay``). It bounds no step kind: the other kernels keep another estimator's answer (``ruppell.untraced.answer``
puts the two together).

What a replay is, and is not: the kernel hot and alone. In the program the same kernel runs between others, on
data that is cold in places, so the two differ where the caches do. A report prints both and calls neither the
truth.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict

from ruppell.untraced import Estimate, Inputs, KernelEstimate, Span, refuse, register

log = logging.getLogger(__name__)

NAME = "replay"
#: The folder of a run that holds a file a family.
FOLDER = "untraced"
NOT_REPLAYED = "no kernel of this kind was timed alone"
RESTS_ON = (
    "kernels timed alone on the device with no tracer, calls back to back: hot and alone, which is not how the "
    "program runs them"
)


def load(run_dir: str) -> Dict[str, float]:
    """``{kernel name: microseconds a call}`` from every family's file under ``run_dir``'s ``untraced`` folder;
    empty when there is none. A file that cannot be read is left out, and said at debug level."""
    folder = os.path.join(run_dir, FOLDER)
    out: Dict[str, float] = {}
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                rows = json.load(f)["kernels"]
            out.update({str(r["name"]): float(r["us_per_call"]) for r in rows})
        except (OSError, ValueError, KeyError, TypeError):
            log.debug("the replay file %s could not be read", name, exc_info=True)
    return out


@register(NAME)
def replay(inputs: Inputs) -> Estimate:
    """The kernels of the kind that a replay timed, each at its measured time."""
    kernels = tuple(
        KernelEstimate(
            name=k.name,
            calls_per_step=k.calls_per_step,
            recorded_us_per_call=k.us_per_step / k.calls_per_step,
            untraced_us_per_call=Span(
                low=inputs.replayed_us_per_call[k.name], high=inputs.replayed_us_per_call[k.name]
            ),
        )
        for k in inputs.kernels
        if k.name in inputs.replayed_us_per_call and k.calls_per_step > 0
    )
    if not kernels:
        return refuse(NAME, inputs, NOT_REPLAYED)
    return Estimate(
        estimator=NAME, kind=inputs.kind, recorded_us=inputs.kernel_us_per_step, kernels=kernels, rests_on=RESTS_ON
    )
