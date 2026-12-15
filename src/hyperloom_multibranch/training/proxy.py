# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A shape-faithful proxy of a multi-node training layout: the same work on every GPU, on fewer nodes.

A recipe trained at ``target_nodes`` is optimized on ``proxy_nodes`` by cutting what does not change what one GPU
computes, and nothing else:

- **kept:** every per-GPU shape (hidden size, heads, experts, sequence length, micro batch, precision), the tensor,
  expert and context parallel sizes (their groups stay inside a node), and the micro-batches each rank runs per step,
  so gradient accumulation is the same;
- **cut:** the data-parallel width, to what ``proxy_nodes`` hold, and so the global batch with it; the depth, to the
  layers that fit, when the full model does not fit on ``proxy_nodes``.

What the proxy does not show is recorded in its :class:`Proxy`: the cross-node traffic of the data-parallel gradient
sync and of any group the target spans across nodes, the per-GPU optimizer memory (the distributed optimizer shards it
over the data-parallel width, so the proxy holds more of it than the target), and, for a pipelined target, its bubble.
Those come from projection and from multi-node windows, not from the proxy.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

#: Settings a proxy never overrides: what each GPU computes.
SHAPE_KEYS = frozenset(
    {
        "hidden_size",
        "ffn_hidden_size",
        "moe_ffn_hidden_size",
        "num_attention_heads",
        "num_query_groups",
        "kv_channels",
        "num_experts",
        "moe_router_topk",
        "seq_length",
        "micro_batch_size",
        "tensor_model_parallel_size",
        "expert_model_parallel_size",
        "context_parallel_size",
        "fp8",
        "bf16",
    }
)


_REPEAT_GROUP = re.compile(r"\(([^()]*)\)\*(\d+)")
_REPEAT_ONE = re.compile(r"([A-Za-z])\*(\d+)")
_PATTERN = re.compile(r"\[([01])\](?:\*(\d+))?")


def pipeline_stages(pipeline_layout: str) -> tuple[int, int]:
    """The pipeline stages and the transformer layers of a Megatron pipeline layout (``"Et*3|t*3|...|t*5,L"``)."""

    expanded = pipeline_layout.replace(" ", "")
    while _REPEAT_GROUP.search(expanded):
        expanded = _REPEAT_GROUP.sub(lambda m: m[1] * int(m[2]), expanded)
    expanded = _REPEAT_ONE.sub(lambda m: m[1] * int(m[2]), expanded)
    return len(expanded.split("|")), expanded.count("t")


def moe_layers(pattern: str, num_layers: int) -> str:
    """A model's per-layer MoE pattern (``"([0]*2+[1]*64)"``: 0 dense, 1 MoE) cut to ``num_layers`` layers, in the
    same form: its last layers (a model's dense layers come first, so a shallower proxy keeps the layers of its fullest
    stages), the first of them given over to one layer of each kind the cut would leave out. A proxy's loss and
    gradient checks cover only the layers it runs: Inkling Large's 6-layer proxy of its last layers ran no dense
    layer, and a change to the dense layers' gradients went unseen until 16 nodes."""

    terms = [_PATTERN.fullmatch(term) for term in pattern.replace(" ", "").strip("()").split("+")]
    if not all(terms):
        raise ValueError(f"not a per-layer MoE pattern of the form ([0]*a+[1]*b): {pattern}")
    kinds = [term[1] for term in terms if term for _ in range(int(term[2] or 1))]
    if num_layers > len(kinds):
        raise ValueError(f"{num_layers} layers from a pattern of {len(kinds)}")
    cut = kinds[len(kinds) - num_layers :]
    missing = [kind for kind in dict.fromkeys(kinds) if kind not in cut]
    if len(missing) >= num_layers:
        raise ValueError(f"{num_layers} layers cannot hold one of each of the pattern's kinds")
    cut = [*missing, *cut[len(missing) :]]
    runs: list[list] = []
    for kind in cut:
        if runs and runs[-1][0] == kind:
            runs[-1][1] += 1
        else:
            runs.append([kind, 1])
    return "(" + "+".join(f"[{kind}]*{count}" for kind, count in runs) + ")"


@dataclass(frozen=True)
class Layout:
    """A training layout: its nodes and GPUs, its parallel sizes, its batch and its depth, and the virtual pipeline
    stages each pipeline rank holds (1: no interleaving).

    Two facts of the recipe's model ride with the depth: ``pipeline_layout``, an explicit split of the layers into
    stages (Megatron's ``pipeline_model_parallel_layout``; empty: an even split), which holds only for its own
    stages and depth, and ``moe_pattern``, the model's per-layer MoE pattern, which a shallower layout cuts to its
    depth (:func:`moe_layers`)."""

    nodes: int
    gpus_per_node: int
    tp: int
    pp: int
    ep: int
    cp: int
    micro_batch: int
    global_batch: int
    num_layers: int
    vpp: int = 1
    pipeline_layout: str = ""
    moe_pattern: str = ""

    @property
    def gpus(self) -> int:
        return self.nodes * self.gpus_per_node

    @property
    def dp(self) -> int:
        """The data-parallel width of the dense parameters."""
        return self.gpus // (self.tp * self.pp * self.cp)

    @property
    def stage_ranks(self) -> tuple[int, ...]:
        """The first rank of each pipeline stage: Megatron's rank order puts the pipeline outermost."""
        return tuple(stage * (self.gpus // self.pp) for stage in range(self.pp))

    @property
    def microbatches(self) -> int:
        """The micro-batches each data-parallel rank runs per step."""
        return self.global_batch // (self.micro_batch * self.dp)

    def check(self) -> None:
        if self.gpus % (self.tp * self.pp * self.cp):
            raise ValueError(f"{self.gpus} GPUs do not divide into TP {self.tp} x PP {self.pp} x CP {self.cp}")
        if self.tp * self.cp > self.gpus_per_node:
            raise ValueError("a tensor or context group larger than a node")
        if (self.gpus // self.pp) % self.ep:
            raise ValueError(
                f"an expert group of {self.ep} does not divide a pipeline stage's {self.gpus // self.pp} GPUs"
            )
        if self.num_layers < self.pp:
            raise ValueError(f"{self.num_layers} layers cannot fill {self.pp} pipeline stages")
        if self.vpp > 1 and (self.pp == 1 or self.num_layers % (self.pp * self.vpp) or self.microbatches % self.pp):
            raise ValueError(
                f"{self.vpp} virtual stages need a pipeline whose stages split {self.num_layers} layers evenly and "
                f"micro-batches ({self.microbatches}) a multiple of its {self.pp} stages"
            )
        if self.global_batch % (self.micro_batch * self.dp):
            raise ValueError(
                f"global batch {self.global_batch} is not a multiple of micro batch {self.micro_batch} x DP {self.dp}"
            )
        if self.pipeline_layout and pipeline_stages(self.pipeline_layout) != (self.pp, self.num_layers):
            raise ValueError(
                f"the pipeline layout {self.pipeline_layout} is not {self.pp} stages of {self.num_layers} layers"
            )

    def reshaped(self, **changes: int) -> Layout:
        """This layout with ``changes`` to its sizes; an explicit pipeline layout that no longer holds is dropped."""

        changed = replace(self, **changes)
        if (changed.pp, changed.num_layers) != (self.pp, self.num_layers):
            changed = replace(changed, pipeline_layout="")
        return changed


def stage_layers(num_layers: int, pp: int) -> tuple[int, int] | None:
    """The layers of the first and last pipeline stages when ``num_layers`` do not divide evenly into ``pp`` stages,
    the stages between them taking one more each; None when they divide evenly. Raises ``ValueError`` when no such split
    exists."""

    if num_layers % pp == 0:
        return None
    if pp == 2:
        raise ValueError(f"{num_layers} layers do not split into 2 pipeline stages")
    for ends in range(num_layers // pp, 0, -1):
        middle, rest = divmod(num_layers - 2 * ends, pp - 2)
        if rest == 0 and middle >= ends:
            return ends, ends
    raise ValueError(f"{num_layers} layers do not split into {pp} pipeline stages")


def layout_args(layout: Layout) -> str:
    """The overrides that make a recipe train in ``layout``: its parallel sizes (the experts' tensor-parallel size 1),
    its micro-batch, its global batch and depth, its pipeline's split (the explicit one, or an uneven pipeline's first
    and last stages), and its depth's MoE pattern."""

    args = [
        f"--tensor_model_parallel_size {layout.tp}",
        f"--pipeline_model_parallel_size {layout.pp}",
        f"--virtual_pipeline_model_parallel_size {layout.vpp if layout.vpp > 1 else None}",
        f"--expert_model_parallel_size {layout.ep}",
        # Experts are never tensor-parallel here: Primus-Turbo's grouped GEMM runs them whole.
        "--expert_tensor_parallel_size 1",
        f"--context_parallel_size {layout.cp}",
        f"--micro_batch_size {layout.micro_batch}",
        f"--global_batch_size {layout.global_batch}",
        f"--num_layers {layout.num_layers}",
    ]
    args.append(f"--pipeline_model_parallel_layout {layout.pipeline_layout or None}")
    ends = None if layout.pipeline_layout else stage_layers(layout.num_layers, layout.pp)
    if ends is not None:
        args += [f"--decoder_first_pipeline_num_layers {ends[0]}", f"--decoder_last_pipeline_num_layers {ends[1]}"]
    if layout.moe_pattern:
        args.append(f"--moe_layer_freq {moe_layers(layout.moe_pattern, layout.num_layers)}")
    return " ".join(args)


@dataclass(frozen=True)
class Proxy:
    """The proxy of ``target``: its layout, the overrides that make the recipe run it, and what it does not show."""

    target: Layout
    proxy: Layout
    overrides: dict[str, int]
    deviations: tuple[str, ...]

    def to_document(self) -> dict[str, object]:
        return {
            "target": asdict(self.target),
            "proxy": asdict(self.proxy),
            "overrides": self.overrides,
            "deviations": list(self.deviations),
        }


def layers_that_fit(fixed_gb: float, per_layer_gb: float, budget_gb: float, *, multiple: int = 1) -> int:
    """The most layers whose memory, ``fixed_gb`` (embedding, output, buffers) plus ``per_layer_gb`` a layer, stays
    under ``budget_gb``, in steps of ``multiple`` (a pipeline's stages); raises ``ValueError`` when not even one fits."""

    layers = int((budget_gb - fixed_gb) // per_layer_gb) // multiple * multiple
    if layers < multiple:
        raise ValueError(f"no layer fits: {fixed_gb:.1f} GB fixed and {per_layer_gb:.2f} GB a layer in {budget_gb} GB")
    return layers


def build_proxy(
    target: Layout, proxy_nodes: int, *, num_layers: int | None = None, microbatches: int | None = None
) -> Proxy:
    """The proxy of ``target`` on ``proxy_nodes``: every per-GPU setting, the data-parallel width ``proxy_nodes``
    hold, ``num_layers`` (default: the target's) and ``microbatches`` per rank (default: the target's; fewer make a
    cheaper step of the same per-micro-batch work). Raises ``ValueError`` for a proxy whose parallel groups do not fit
    on ``proxy_nodes``."""

    target.check()
    if proxy_nodes > target.nodes:
        raise ValueError(f"a proxy of {proxy_nodes} nodes is no smaller than its target's {target.nodes}")
    layers = target.num_layers if num_layers is None else num_layers
    per_rank = target.microbatches if microbatches is None else microbatches
    proxy_gpus = proxy_nodes * target.gpus_per_node
    # A pipeline the proxy's GPUs cannot hold with the target's expert group in every stage runs as one stage: the
    # same per-GPU work, without the pipeline.
    holds = proxy_gpus % target.pp == 0 and (proxy_gpus // target.pp) % target.ep == 0
    pp = target.pp if holds and layers >= target.pp else 1
    proxy_dp = proxy_gpus // (target.tp * pp * target.cp)
    vpp = target.vpp if pp == target.pp and layers % (pp * target.vpp) == 0 else 1
    proxy = target.reshaped(
        nodes=proxy_nodes, pp=pp, global_batch=target.micro_batch * per_rank * proxy_dp, num_layers=layers, vpp=vpp
    )
    proxy.check()
    deviations = []
    if proxy.dp != target.dp:
        deviations.append(
            f"data-parallel width {proxy.dp} for {target.dp}: the gradient sync crosses no node, and the distributed "
            f"optimizer holds {target.dp / proxy.dp:g}x the target's optimizer state per GPU"
        )
    if target.ep > target.gpus_per_node:
        deviations.append(f"the expert group ({target.ep}) spans nodes at the target: its all-to-all crosses nodes")
    if layers != target.num_layers:
        deviations.append(
            f"{layers} of {target.num_layers} layers: the embedding and output layer weigh "
            f"{target.num_layers / layers:.1f}x more in a step"
        )
    if target.pp > 1 and pp == 1:
        deviations.append(
            f"one stage of the target's {target.pp}-stage pipeline: no pipeline bubble and no sends between stages"
        )
    elif target.pp > 1 and target.nodes * target.gpus_per_node // target.pp > proxy_gpus // pp:
        deviations.append("pipeline stages span nodes at the target: their sends cross nodes")
    if target.pipeline_layout and not proxy.pipeline_layout:
        deviations.append(f"an even split of the layers, not the target's pipeline layout {target.pipeline_layout}")
    if per_rank != target.microbatches:
        deviations.append(
            f"{per_rank} of the target's {target.microbatches} micro-batches per rank: the optimizer step and the "
            f"gradient sync weigh {target.microbatches / per_rank:g}x more in a step"
        )
    overrides = {"num_layers": layers, "global_batch_size": proxy.global_batch}
    return Proxy(target, proxy, overrides, tuple(deviations))


def gain_at_target(proxy_gain_pct: float, compute_share: float) -> float:
    """What a gain measured on the proxy's step is worth at the target, when it speeds up the per-GPU compute only and
    that compute is ``compute_share`` of the target's step (the rest, exposed cross-node communication and the
    optimizer, unchanged): Amdahl's law."""

    if not 0 < compute_share <= 1:
        raise ValueError(f"a compute share is in (0, 1], got {compute_share}")
    faster = 1 + proxy_gain_pct / 100
    return 100 * (1 / (1 - compute_share + compute_share / faster) - 1)


__all__ = [
    "SHAPE_KEYS",
    "Layout",
    "Proxy",
    "build_proxy",
    "gain_at_target",
    "layers_that_fit",
    "layout_args",
    "moe_layers",
    "pipeline_stages",
    "stage_layers",
]
