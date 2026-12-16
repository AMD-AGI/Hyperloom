#!/usr/bin/env python3
"""Primus's training entry point (``primus/cli/main.py``) with a probe of the gradients of iteration 1, for the loss mode
of ``bench.sh`` (``primus-cli direct --script``). It changes nothing the run computes.

When Megatron's ``finalize_model_grads`` first returns, the gradients of iteration 1 are reduced over the data-parallel
group: whole in each rank's gradient buckets, or with the distributed optimizer one shard per rank, which the probe
gathers. Each parameter's squared norm is summed into a key that does not depend on how the model is laid out:

- a transformer layer's parameter is ``L<global layer number>/<name inside the layer>``, with any expert index taken out
  of the name, so all experts of a layer are one key;
- any other parameter keeps its name;
- tensor-parallel shards and the experts of every expert-parallel rank sum into their key, and a data-parallel replica
  counts once.

The last rank writes ``{key: norm}`` to ``$HL_GRAD_NORMS``, and the keys whose group is a single element (a scale such
as Inkling's ``mlp.global_scale``) to ``scalars.json`` beside it: it runs on the last node, the one ``bench.sh`` reads a
multi-node run's result on. A model whose gradients are not in Megatron DDP buckets fails the
run, rather than leave the loss check without its fingerprint.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import json
import math
import os
import re
import runpy
import sys
from pathlib import Path

TARGET = "megatron.core.distributed.finalize_model_grads"
_LAYER_MODULE = re.compile(r"(?:^|\.)layers\.\d+$")
_EXPERT_INDEX = (re.compile(r"\.local_experts\.\d+\."), re.compile(r"(\.experts\..*weight)\d+$"))


def role(name: str) -> str:
    """``name`` inside a layer with the expert index taken out: ``mlp.experts.local_experts.3.linear_fc1.weight``
    becomes ``mlp.experts.local_experts.linear_fc1.weight`` and a grouped expert weight ``mlp.experts.linear_fc1.weight3``
    ``mlp.experts.linear_fc1.weight`` (the gate compares the two forms as one group)."""
    name = _EXPERT_INDEX[0].sub(".local_experts.", name)
    return _EXPERT_INDEX[1].sub(r"\1", name)


def plain(name: str) -> str:
    while name.startswith("module."):
        name = name[len("module.") :]
    return name


def keys_of(chunk) -> dict:
    """Each parameter of a model chunk with its key."""
    keys = {param: plain(name) for name, param in chunk.named_parameters()}
    for module_name, module in chunk.named_modules():
        number = getattr(module, "layer_number", None)
        if isinstance(number, int) and _LAYER_MODULE.search(module_name):
            for name, param in module.named_parameters():
                keys[param] = f"L{number}/{role(name)}"
    return keys


def squared_norms(chunk) -> tuple[dict[str, float], dict[str, int]]:
    """This rank's share of each key's squared gradient norm and of its elements, from the chunk's reduced gradient
    buckets."""
    import torch
    import torch.distributed as dist
    from megatron.core.distributed.param_and_grad_buffer import shard_buffer

    groups = [*getattr(chunk, "bucket_groups", ()), *getattr(chunk, "expert_parallel_bucket_groups", ())]
    if not groups:
        raise RuntimeError(f"gradient probe: {type(chunk).__name__} keeps no Megatron DDP gradient buckets")
    keys = keys_of(chunk)
    sums: dict[str, float] = {}
    elements: dict[str, int] = {}
    for group in groups:
        sharded = group.ddp_config.use_distributed_optimizer
        comm = group.intra_distributed_optimizer_instance_group if sharded else group.data_parallel_group
        size, rank = comm.size(), comm.rank()
        for bucket in group.buckets:
            grads = bucket.grad_data
            if sharded and size > 1:
                grads = torch.empty_like(bucket.grad_data)
                dist.all_gather_into_tensor(grads, shard_buffer(bucket.grad_data, size)[rank], group=comm)
            if rank != 0:
                continue
            for param in bucket.params_list:
                start, end = bucket.param_to_index[param]
                value = float(grads[start:end].float().pow(2).sum())
                key = keys[param]
                sums[key] = sums.get(key, 0.0) + value
                elements[key] = elements.get(key, 0) + end - start
    return sums, elements


def write_norms(model, path: Path) -> None:
    import torch
    import torch.distributed as dist

    sums: dict[str, float] = {}
    elements: dict[str, int] = {}
    for chunk in model:
        chunk_sums, chunk_elements = squared_norms(chunk)
        for key, value in chunk_sums.items():
            sums[key] = sums.get(key, 0.0) + value
            elements[key] = elements.get(key, 0) + chunk_elements[key]
    names = [sorted(sums)]
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, sorted(sums))
        names = gathered
    keys = sorted({key for ranked in names for key in ranked})
    total = torch.tensor([sums.get(key, 0.0) for key in keys], dtype=torch.float64, device="cuda")
    counts = torch.tensor([elements.get(key, 0) for key in keys], dtype=torch.int64, device="cuda")
    if dist.is_initialized():
        dist.all_reduce(total)
        dist.all_reduce(counts)
    if not dist.is_initialized() or dist.get_rank() == dist.get_world_size() - 1:
        path.write_text(json.dumps({key: math.sqrt(value) for key, value in zip(keys, total.tolist())}, indent=1))
        scalars = [key for key, count in zip(keys, counts.tolist()) if count == 1]
        (path.parent / "scalars.json").write_text(json.dumps(scalars))


def probe(module, path: Path) -> None:
    """Wrap the module's ``finalize_model_grads`` so its first call writes the gradient norms to ``path``."""
    original = module.finalize_model_grads
    pending = [True]

    def finalize_model_grads(model, *args, **kwargs):
        reduced = original(model, *args, **kwargs)
        if pending:
            pending.clear()
            write_norms(model if isinstance(model, list) else [model], path)
        return reduced

    module.finalize_model_grads = finalize_model_grads


class ProbeOnImport(importlib.abc.MetaPathFinder):
    """Wraps ``finalize_model_grads`` as its module is first imported, before Megatron binds it to the training
    configuration."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def find_spec(self, name, path=None, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        loader = spec.loader
        run_module = loader.exec_module

        def exec_module(module):
            run_module(module)
            probe(module, self.path)

        loader.exec_module = exec_module
        return spec


def main() -> None:
    entry = Path(__file__).resolve().parent.parent / "primus" / "cli" / "main.py"
    sys.meta_path.insert(0, ProbeOnImport(Path(os.environ["HL_GRAD_NORMS"])))
    sys.argv[0] = str(entry)
    sys.path[0] = str(entry.parent)
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
