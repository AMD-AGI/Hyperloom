# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Primus's performance projection, read: what a recipe's step costs at its target scale, and what a gain measured on
a proxy is worth there.

``primus-cli direct -- projection performance --config <recipe> --target-nodes N`` (``--profiling-mode simulate``
needs no GPU; ``both`` also times the layers on the node it runs on) prints its result as text. :func:`read_projection`
reads the figures this module needs from that text: the step at the target and what it is made of, and the time of one
MoE layer, which :func:`simulation_error` compares between a simulated and a benchmarked run.

A proxy measures the per-GPU compute of the target's step (:mod:`.proxy`): a gain there speeds up only that share of
the target's step, which :meth:`Projection.target_gain` applies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from hyperloom_multibranch.training.proxy import gain_at_target

_ITERATION = re.compile(
    r"Iteration Time: (?P<total>[\d.]+) ms \((?P<mb>\d+) microbatches × (?P<per_mb>[\d.]+) ms"
    r" \+ (?P<grad>[\d.]+) ms grad AR \+ (?P<opt>[\d.]+) ms optimizer\)"
)
_TOKENS = re.compile(r"Tokens/s/GPU: (?P<tps>[\d,]+)")
_LAYERS = re.compile(r"(?P<kind>Dense|MoE) Layers: .*\n\s*Avg per layer: (?P<ms>[\d.]+) ms")
_TARGET_NODES = re.compile(r"Target Nodes: (?P<nodes>\d+)")


@dataclass(frozen=True)
class Projection:
    """A projected step at the target: its time, its micro-batches and their time, the exposed gradient sync and the
    optimizer step, its tokens/s/GPU, and the time of one MoE layer (simulated, or measured when the run benchmarked)."""

    target_nodes: int
    iteration_ms: float
    microbatches: int
    microbatch_ms: float
    grad_sync_ms: float
    optimizer_ms: float
    tokens_per_gpu: float
    moe_layer_ms: float | None = None

    @property
    def compute_share(self) -> float:
        """The share of the step the micro-batches' compute takes: what a per-GPU gain speeds up."""
        return self.microbatches * self.microbatch_ms / self.iteration_ms

    def target_gain(self, proxy_gain_pct: float) -> float:
        """What a per-GPU gain measured on the proxy is worth at the target, in percent."""
        return gain_at_target(proxy_gain_pct, self.compute_share)


def read_projection(text: str) -> Projection:
    """The projection a ``projection performance`` run printed. Raises ``ValueError`` when it printed no target step."""

    iteration = _ITERATION.search(text)
    tokens = _TOKENS.search(text)
    nodes = _TARGET_NODES.search(text)
    if not (iteration and tokens and nodes):
        raise ValueError("the projection printed no target configuration (its run failed or its format changed)")
    layers = {m["kind"]: float(m["ms"]) for m in _LAYERS.finditer(text)}
    return Projection(
        target_nodes=int(nodes["nodes"]),
        iteration_ms=float(iteration["total"]),
        microbatches=int(iteration["mb"]),
        microbatch_ms=float(iteration["per_mb"]),
        grad_sync_ms=float(iteration["grad"]),
        optimizer_ms=float(iteration["opt"]),
        tokens_per_gpu=float(tokens["tps"].replace(",", "")),
        moe_layer_ms=layers.get("MoE"),
    )


def simulation_error(simulated: Projection, measured: Projection) -> float:
    """How much slower a benchmarked MoE layer ran than the simulated one (1.0: as simulated): the factor by which a
    simulate-mode projection of this recipe is optimistic. Raises ``ValueError`` when either reports no MoE layer."""

    if not (simulated.moe_layer_ms and measured.moe_layer_ms):
        raise ValueError("both projections must report an MoE layer time")
    return measured.moe_layer_ms / simulated.moe_layer_ms


__all__ = ["Projection", "read_projection", "simulation_error"]
